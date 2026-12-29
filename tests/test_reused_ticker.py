"""A ticker used before by another security: a run reads the prices of today's one only.

SPCX was "The SPAC and New Issue ETF" at about $22 until April 2026 and is SpaceX since
2026-06-12, at about $150. Joined, the two gave a 200-day average of 106 for SpaceX. The names,
FIGIs and dates here are the ones Massive gives; every request goes to a fake.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from stockai_config import STOCKAI_CONFIG
from stockai_eval import single_call, universe
from tests import test_eval_universe as draws
from tests.test_eval_logger import lab  # noqa: F401 - a fixture
from tests.test_input_checks import (  # noqa: F401 - graph and yahoo are fixtures
    Model,
    frame,
    graph,
    logged,
    yahoo,
)
from tests.test_polygon_vendor import FakeClient, bar
from tests.test_trading_agents_app import (  # noqa: F401 - app and _event_loops_work are fixtures
    _event_loops_work,
    app,
    final_state,
    price_check,
    run_analysis,
    text_of,
    word,
    word_text,
)
from tradingagents.agents.tools import (
    get_indicators,
    get_stock_data,
    get_verified_market_snapshot,
)
from tradingagents.agents.verdict import NOT_TESTED, PASS, TREND, decide, verdict_limits
from tradingagents.dataflows import prices
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.price_check import check_prices, listing_sentence
from tradingagents.dataflows.price_facts import load_price_facts
from tradingagents.dataflows.vendors import polygon

pytestmark = pytest.mark.unit

TODAY = "2026-12-28"
VENDORS = {"core_stock_apis": "polygon,yfinance", "technical_indicators": "polygon,yfinance"}
SPACEX = SimpleNamespace(name="Space Exploration Technologies Corp. Class A Common Stock",
                         composite_figi="BBG000NQF3Z5", list_date="2026-06-12")
ETF = SimpleNamespace(name="The SPAC and New Issue ETF", composite_figi="BBG00YJ8L8T5", list_date="2020-12-15")
NOTE = "Earlier prices under this ticker belong to The SPAC and New Issue ETF and are not used."
LIMITS = verdict_limits(STOCKAI_CONFIG["verdict"], STOCKAI_CONFIG["fact_check"])


def series(first, last, start, end):
    """A bar for every weekday from ``first`` to ``last``, the close going evenly from ``start`` to ``end``."""
    days = pd.bdate_range(first, last)
    return [bar(f"{d:%Y-%m-%d}", start + (end - start) * i / (len(days) - 1)) for i, d in enumerate(days)]


OLD_BARS = series("2021-12-29", "2026-04-06", 28, 22)
OWN_BARS = series("2026-06-12", TODAY, 150, 170)


class Client(FakeClient):
    """FakeClient that also says what the ticker names: ``securities`` by date, "" being today."""

    def __init__(self, securities=None, **kwargs):
        super().__init__(**kwargs)
        self.securities, self.looked_up = securities or {}, []

    def get_ticker_details(self, ticker, date=None):
        self.looked_up.append(date)
        answer = self.securities.get(date or "", TimeoutError("read timed out"))
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def massive(monkeypatch, yahoo, tmp_path):  # noqa: F811
    """Install a Client as the massive package. Yahoo is there as well, with other prices."""
    yahoo.at(f"{TODAY} 18:00")
    monkeypatch.setenv("POLYGON_API_KEY", "k")
    set_config({"data_cache_dir": str(tmp_path / "cache"), "data_vendors": VENDORS})

    def install(**kwargs):
        client = Client(**kwargs)
        monkeypatch.setitem(sys.modules, "massive", SimpleNamespace(RESTClient=client))
        return client
    return install


@pytest.fixture
def spcx(massive):
    return massive(bars=OLD_BARS + OWN_BARS, securities={"": SPACEX, "2026-04-06": ETF})


def trend(facts):
    state = {"original_rating": "Buy", "final_rating": "Buy", "trade_date": TODAY, "levels": {},
             "earnings": {"status": "unknown"}}
    return next(r for r in decide(state, facts, LIMITS)["rules"] if r["rule"] == TREND)


def loaded(symbol="SPCX", day=TODAY):
    """(the run's price record, the facts the checker and the verdict get), read as a run reads them."""
    with prices.price_run(as_of=day):
        return check_prices(symbol, day), load_price_facts(symbol, day)


# --- SPCX -------------------------------------------------------------------------------

def test_the_etfs_bars_are_not_spacexs(spcx):
    check, facts = loaded()

    assert (check["first_bar"], check["bars"], check["new_listing"]) == ("2026-06-12", len(OWN_BARS), True)
    assert check["history_note"] == NOTE
    assert min(facts["closes"]) == min(facts["highs"]) == "2026-06-12"
    assert facts["indicators"]["close_200_sma"] == f"N/A: needs 200 daily bars, only {len(OWN_BARS)} exist"
    assert facts["indicators"]["close_50_sma"] > 150
    assert trend(facts)["result"] == NOT_TESTED
    assert "The 200-day average is not available." in listing_sentence(check)


def test_the_older_security_is_looked_up_on_its_last_day_and_once_for_all(spcx):
    with prices.price_run(as_of=TODAY):
        for _ in range(3):
            check_prices("SPCX", TODAY)
            prices.load_ohlcv("SPCX", "2026-12-01")
    loaded()        # another run of the same day, as for a holding or a repeat
    assert spcx.looked_up == [None, "2026-04-06"]


def test_every_price_tool_reads_the_cut_history_and_says_so(spcx):
    with prices.price_run(as_of=TODAY):
        table = get_stock_data.func("SPCX", "2026-01-02", TODAY, trade_date=TODAY)
        average = get_indicators.func("SPCX", "close_200_sma", TODAY, 5, trade_date=TODAY)
        snapshot = get_verified_market_snapshot.func("SPCX", TODAY, 5, trade_date=TODAY)
    for text in (table, average, snapshot):
        assert NOTE in text
    assert f"Total records: {len(OWN_BARS)}" in table and "five years of history" not in table
    assert f"needs 200 daily bars, only {len(OWN_BARS)} exist" in average


def test_a_run_tells_every_agent_and_keeps_it_in_the_log_and_the_report(spcx, graph, tmp_path):  # noqa: F811
    model = Model()
    g = graph(model, data_vendors={**STOCKAI_CONFIG["data_vendors"], **VENDORS}, verdict=STOCKAI_CONFIG["verdict"],
              fact_check=STOCKAI_CONFIG["fact_check"])
    state, _ = g.propagate("SPCX", TODAY)

    listing = f"Trading history starts 2026-06-12 ({len(OWN_BARS)} bars). The 200-day average is not available."
    assert model.seen
    for step, prompt in model.seen:
        assert f"{NOTE} {listing}\nThe instrument to analyze is `SPCX`" in prompt, step
    entry = logged(tmp_path, TODAY)
    assert entry["price_check"]["history_note"] == entry["price_data"]["SPCX"]["history_note"] == NOTE
    assert {r["rule"]: r["result"] for r in entry["verdict"]["rules"]}[TREND] == NOT_TESTED
    report = g.save_reports(state, "SPCX", tmp_path / "report")
    assert NOTE in report.read_text(encoding="utf-8")
    assert NOTE in (tmp_path / "report" / "complete_report.html").read_text(encoding="utf-8")


def test_a_resumed_run_keeps_the_history_it_began_with(spcx, tmp_path):
    path = tmp_path / "prices.json"
    with prices.price_run(path, TODAY):
        first = check_prices("SPCX", TODAY)
    for kept in (tmp_path / "cache").glob("*security*"):
        kept.unlink()
    spcx.securities = {}
    with prices.price_run(path, TODAY):
        assert check_prices("SPCX", TODAY) == first


def test_a_run_dated_before_the_listing_has_no_prices_and_does_not_ask_yahoo(spcx, yahoo):  # noqa: F811
    """Everything else in that run would be about SpaceX, so the ETF's prices are no use to it."""
    spcx.securities["2026-03-02"] = ETF
    days = pd.bdate_range("2025-01-02", "2026-03-02")
    yahoo.bars = frame(days, [22.0] * len(days))
    check, facts = loaded(day="2026-03-02")
    assert NOTE in check["problem"] and NOTE in facts["problem"]


@pytest.mark.parametrize("note", [NOTE, "Prices before that day may belong to another security."])
def test_the_note_is_a_warning_on_screen_and_stands_in_word(app, note):  # noqa: F811
    at, _ = app((final_state(price_check=price_check(history_note=note)), "Buy"))
    run_analysis(at)
    assert any(note in w.value for w in at.warning)
    document = word(at)
    assert note in [p.text for p in document.paragraphs] and note in word_text(document)


def test_a_run_logged_before_there_was_a_note_still_shows(app):  # noqa: F811
    at, _ = app((final_state(price_check=price_check()), "Buy"))
    run_analysis(at)
    assert "Run date 2026-12-27, price date 2026-12-24." in text_of(at)


# --- the same security: nothing is cut --------------------------------------------------

def test_a_renamed_company_keeps_its_history(massive):
    """Its bars start before its list date, and one FIGI says that they are its own."""
    bars = series("2021-12-29", TODAY, 50, 100)
    client = massive(bars=bars, securities={
        "": SimpleNamespace(name="New Name Inc.", composite_figi="BBG1", list_date="2025-01-21"),
        "2025-01-20": SimpleNamespace(name="Old Name Inc.", composite_figi="BBG1", list_date="2015-11-19")})
    check, facts = loaded("NEWN")

    assert client.looked_up == [None, "2025-01-20"]
    assert (check["bars"], check["history_note"]) == (len(bars), "")
    assert trend(facts)["result"] == PASS


def test_a_normal_old_stock_needs_no_second_lookup_and_no_split_request(massive):
    client = massive(bars=series("2021-12-29", TODAY, 50, 100), securities={
        "": SimpleNamespace(name="Amazon.Com Inc", composite_figi="BBG000BVPV84", list_date="1997-05-15")})
    check, _ = loaded("AMZN")

    assert check["history_note"] == "" and check["bars"] > 1000
    assert client.looked_up == [None] and client.splits_asked == 0


# --- the check cannot be made -----------------------------------------------------------

JUMP = ("The close went from 22.00 to 150.00 on 2026-06-12 with no split on record: "
        "prices before that day may belong to another security.")


@pytest.mark.parametrize("securities", [
    pytest.param({}, id="no_answer"),
    pytest.param({"": SPACEX}, id="no_answer_for_the_older_day"),
    pytest.param({"": SimpleNamespace(name="S", composite_figi=None, list_date="2026-06-12"), "2026-04-06": ETF},
                 id="no_figi_today"),
    pytest.param({"": SPACEX, "2026-04-06": SimpleNamespace(name="S", composite_figi=None, list_date=None)},
                 id="no_figi_then"),
    pytest.param({"": SimpleNamespace(name="S", composite_figi="F", list_date=None)}, id="no_list_date"),
])
def test_without_an_answer_the_bars_stay_and_the_jump_is_a_warning(massive, securities):
    massive(bars=OLD_BARS + OWN_BARS, securities=securities)
    check, _ = loaded()
    assert (check["first_bar"], check["bars"]) == ("2021-12-29", len(OLD_BARS + OWN_BARS))
    assert check["history_note"] == JUMP


def test_a_failed_lookup_without_a_jump_says_nothing(massive):
    client = massive(bars=series("2021-12-29", TODAY, 50, 100))
    check, _ = loaded("AMZN")
    assert check["history_note"] == "" and check["bars"] > 1000 and client.splits_asked == 0


def test_yahoo_prices_are_kept_with_the_warning(massive, yahoo, monkeypatch):  # noqa: F811
    monkeypatch.delenv("POLYGON_API_KEY")
    client = massive()
    days = pd.bdate_range("2025-06-02", TODAY)
    yahoo.bars = frame(days, [22.0 if d < pd.Timestamp("2026-06-12") else 150.0 for d in days])
    yahoo.bars["Stock Splits"] = 0.0
    check, _ = loaded()
    assert (check["bars"], check["history_note"]) == (len(days), JUMP)
    assert client.looked_up == []


def test_a_ticker_taken_over_by_an_older_company_is_a_warning(massive):
    """META was the Roundhill Ball Metaverse ETF to January 2022. Facebook, listed in 2012, took it
    in June, so no bar is older than the list date and only the jump shows the change."""
    bars = series("2021-12-29", "2022-01-28", 15.31, 12.31) + series("2022-06-09", TODAY, 184, 700)
    massive(bars=bars, securities={
        "": SimpleNamespace(name="Meta Platforms", composite_figi="BBG000MM2P62", list_date="2012-05-18")})
    check, _ = loaded("META")
    assert check["bars"] == len(bars)
    assert check["history_note"].startswith("The close went from 12.31 to 184.00 on 2022-06-09 with no split")


@pytest.mark.parametrize("before, after, new, old, warned", [
    pytest.param(100, 10, 10, 1, False, id="a_split_the_bars_do_not_count"),
    pytest.param(1, 20, 1, 20, False, id="a_reverse_split"),
    pytest.param(100, 10, 2, 1, True, id="a_split_too_small_to_explain_it"),
    pytest.param(30, 90, None, None, False, id="exactly_three_times"),
    pytest.param(30, 90.5, None, None, True, id="more_than_three_times"),
    pytest.param(90.5, 30, None, None, True, id="less_than_a_third"),
])
def test_a_jump_is_a_warning_unless_a_split_of_that_day_explains_it(massive, before, after, new, old, warned):
    bars = series("2025-06-02", "2026-06-05", before, before) + series("2026-06-08", TODAY, after, after)
    splits = [SimpleNamespace(execution_date="2026-06-08", split_to=new, split_from=old)] if new else []
    massive(bars=bars, splits=splits)
    check, _ = loaded("ABCD")
    assert ("on 2026-06-08 with no split on record" in check["history_note"]) is warned
    assert check["bars"] == len(bars)


def test_a_jump_is_not_called_unexplained_when_the_splits_are_not_known(massive):
    massive(bars=OLD_BARS + OWN_BARS).splits_error = TimeoutError("down")
    note = loaded()[0]["history_note"]
    assert "no split on record" not in note
    assert "from 22.00 to 150.00 on 2026-06-12" in note and "split history is unavailable" in note


# --- the evaluation ---------------------------------------------------------------------

def test_the_logger_drops_a_stock_without_a_trend_of_its_own_before_any_paid_call(lab, massive):  # noqa: F811
    lab.yahoo.at("2026-12-24 18:00")
    lab.drawn = [{"ticker": "SPCX", "symbol": "SPCX"}]
    own = series("2026-06-12", "2026-12-24", 150, 170)
    client = massive(bars=OLD_BARS + own, securities={"": SPACEX, "2026-04-06": ETF})
    lab.config["data_vendors"].update(VENDORS)
    lab.run()

    assert f"only {len(own)} exist" in lab.records("case")["SPCX/case.json"]["dropped"]
    assert not lab.model.calls and client.looked_up == [None, "2026-04-06"]


def test_the_single_call_is_not_shown_the_lookup():
    answer = {"kind": "security", "type": "json", "request": ["SPCX", "", TODAY], "value": {"name": "SpaceX"}}
    assert single_call.tool_text([answer]) == ""


def test_the_draw_counts_only_the_bars_of_the_security_listed_now(monkeypatch, tmp_path):
    """SPCX has traded for 138 days as SpaceX; the ETF's bars before them made it look old enough."""
    big, listed_on = (50.0, 9_000_000), draws.SESSIONS[300 - 138]
    days = draws.market({
        "SPCX": lambda i: big if 0 < i < 110 or i >= 300 - 138 else None,   # 247 bars, 138 its own
        "RENAMED": lambda i: big, "HOLDCO": lambda i: big, "NOFIGI": lambda i: big})
    figis = {t: f"F-{t}" for bars in days.values() for t in bars} | {"NOFIGI": None}
    then = {**figis, "SPCX": "ETF", "HOLDCO": "OLDCO", "NOFIGI": "X"}
    asked = []

    def security(symbol, day=None):
        asked.append(symbol)
        return {"name": symbol, "figi": figis[symbol],
                "list_date": {"SPCX": listed_on, "HOLDCO": "2011-03-30"}[symbol]}

    monkeypatch.setattr(universe, "last_session", lambda day: max(
        pd.Timestamp(d) for d in draws.SESSIONS if pd.Timestamp(d) <= day))
    monkeypatch.setattr(polygon, "market_day", lambda day: days[day])
    monkeypatch.setattr(polygon, "common_stocks", lambda day: draws.listed(days))
    monkeypatch.setattr(polygon, "figis", lambda day: {draws.DATE: figis, draws.SESSIONS[0]: then}[day])
    monkeypatch.setattr(polygon, "security", security)

    drawn = {row["ticker"] for row in universe.draw(tmp_path / "market", draws.DATE, 200)}

    assert "SPCX" not in drawn and {"RENAMED", "HOLDCO", "NOFIGI"} <= drawn
    assert sorted(asked) == ["HOLDCO", "SPCX"]


def test_the_requests_behind_the_two_lookups(monkeypatch):
    asked = draws.client(monkeypatch, get_ticker_details=SPACEX, list_tickers=[
        SimpleNamespace(ticker="SPCX", composite_figi="F1"), SimpleNamespace(ticker="LIN", composite_figi=None)])
    assert polygon.security("SPCX") == {"name": SPACEX.name, "figi": "BBG000NQF3Z5", "list_date": "2026-06-12"}
    assert polygon.security("BRK-B", "2026-04-06")["figi"] == "BBG000NQF3Z5"
    assert polygon.figis("2025-10-20") == {"SPCX": "F1", "LIN": None}
    assert asked[0][1:] == (("SPCX",), {"date": None}) and asked[1][1:] == (("BRK.B",), {"date": "2026-04-06"})
    assert asked[2][2] == {"market": "stocks", "active": True, "date": "2025-10-20", "limit": 1000}


def test_a_symbol_polygon_does_not_cover_is_not_looked_up(massive):
    client = massive()
    with pytest.raises(NoMarketDataError, match="US stocks"):
        polygon.security("BTC-USD")
    assert client.looked_up == []
