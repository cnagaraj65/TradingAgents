"""A ticker used before by another security: a run reads the prices of today's one only.

SPCX was "The SPAC and New Issue ETF" at about $22 until April 2026 and is SpaceX since
2026-06-12, at about $150. Joined, the two gave a 200-day average of 106 for SpaceX. A company
listed long before can take over a ticker too, as BNY Mellon did, and then only the bars show
where. The names, FIGIs and dates here are the ones Massive gives; every request goes to a fake.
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
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.price_check import check_prices, listing_sentence
from tradingagents.dataflows.price_facts import load_price_facts
from tradingagents.dataflows.vendors import polygon

pytestmark = pytest.mark.unit

TODAY = "2026-12-28"
VENDORS = {"core_stock_apis": "polygon,yfinance", "technical_indicators": "polygon,yfinance"}


def security(name, figi, list_date=None, cik=None):
    return SimpleNamespace(name=name, composite_figi=figi, list_date=list_date, cik=cik)


SPACEX = security("Space Exploration Technologies Corp. Class A Common Stock", "BBG000NQF3Z5", "2026-06-12", "0001181412")
ETF = security("The SPAC and New Issue ETF", "BBG00YJ8L8T5", "2020-12-15")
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
        "": security("New Name Inc.", "BBG1", "2025-01-21"),
        "2025-01-20": security("Old Name Inc.", "BBG1", "2015-11-19")})
    check, facts = loaded("NEWN")

    assert client.looked_up == [None, "2025-01-20"]
    assert (check["bars"], check["history_note"]) == (len(bars), "")
    assert trend(facts)["result"] == PASS


def test_a_normal_old_stock_needs_no_second_lookup_and_no_split_request(massive):
    client = massive(bars=series("2021-12-29", TODAY, 50, 100), securities={
        "": security("Amazon.Com Inc", "BBG000BVPV84", "1997-05-15")})
    check, _ = loaded("AMZN")

    assert check["history_note"] == "" and check["bars"] > 1000
    assert client.looked_up == [None] and client.splits_asked == 0


# --- the check cannot be made -----------------------------------------------------------

JUMP = ("The close went from 22.00 to 150.00 on 2026-06-12 with no split on record: "
        "prices before that day may belong to another security.")


@pytest.mark.parametrize("securities", [
    pytest.param({}, id="no_answer"),
    pytest.param({"": SPACEX}, id="no_answer_for_the_older_day"),
    pytest.param({"": security("S", None, "2026-06-12"), "2026-04-06": ETF},
                 id="no_figi_today"),
    pytest.param({"": SPACEX, "2026-04-06": security("S", None, None)},
                 id="no_figi_then"),
    pytest.param({"": security("S", "F", None)}, id="no_list_date"),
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


# --- the second cut: where the bars change owner ----------------------------------------

BNY_BARS = series("2021-12-29", "2026-02-06", 14, 10.2) + series("2026-05-21", TODAY, 138.98, 141.84)
BNY = {"": security("Bank of New York Mellon Corporation", "BBG000BD8PN9", "1969-12-04", "0001390777"),
       "2026-02-06": security("BlackRock New York Municipal Income Trust", "BBG000BZF6G2", "2001-07-27", "0001137390"),
       "2026-05-21": security("Bank of New York Mellon Corporation", "BBG000BD8PN9")}
OLD_META = series("2021-12-30", "2022-01-28", 15.31, 12.31)[:21]
META = {"": security("Meta Platforms, Inc. Class A Common Stock", "BBG000MM2P62", "2012-05-18", "0001326801"),
        "2022-01-27": security("Roundhill Ball Metaverse ETF", "BBG011J1MN62", "2021-06-30"),
        "2022-06-09": security("Meta Platforms, Inc. Class A Common Stock", "BBG000MM2P62", None, "0001326801")}


def belong_to(name):
    return f"Earlier prices under this ticker belong to {name} and are not used."


def test_bny_mellon_does_not_have_the_funds_prices(massive):
    """A jump and a gap. With the fund's $10 in it, its 200-day average was far too low."""
    client = massive(bars=BNY_BARS, securities=BNY)
    check, facts = loaded("BNY")

    own = len(series("2026-05-21", TODAY, 1, 2))
    assert (check["first_bar"], check["bars"], check["new_listing"]) == ("2026-05-21", own, True)
    assert check["history_note"] == belong_to("BlackRock New York Municipal Income Trust")
    assert trend(facts)["result"] == NOT_TESTED and min(facts["closes"].values()) > 138
    assert client.looked_up == [None, "2026-02-06", "2026-05-21"]


def test_the_second_cut_holds_for_the_whole_run_and_is_kept_for_the_day(massive):
    client = massive(bars=BNY_BARS, securities=BNY)
    with prices.price_run(as_of=TODAY):
        check_prices("BNY", TODAY)
        with pytest.raises(NoMarketDataError, match="start on 2026-05-21"):
            prices.load_ohlcv("BNY", "2026-02-02")
        table = get_stock_data.func("BNY", "2026-01-02", TODAY, trade_date=TODAY)
    assert belong_to("BlackRock New York Municipal Income Trust") in table and "2026-02-06" not in table
    loaded("BNY")
    assert client.looked_up == [None, "2026-02-06", "2026-05-21"] and client.splits_asked == 1


def test_meta_loses_the_21_bars_of_the_old_etf_and_nothing_else(massive):
    own = series("2022-06-09", TODAY, 184, 722)
    assert len(OLD_META) == 21
    massive(bars=OLD_META + own, securities=META)
    check, facts = loaded("META")
    assert (check["first_bar"], check["bars"], check["new_listing"]) == ("2022-06-09", len(own), False)
    assert check["history_note"] == belong_to("Roundhill Ball Metaverse ETF")
    assert trend(facts)["result"] == PASS


def test_a_ticker_reused_at_a_similar_price_shows_by_its_gap(massive):
    own = series("2026-05-21", TODAY, 10.5, 12)
    client = massive(bars=series("2021-12-29", "2026-02-06", 14, 10.2) + own, securities=BNY)
    check, _ = loaded("BNY")
    assert (check["bars"], check["history_note"]) == (len(own), belong_to("BlackRock New York Municipal Income Trust"))
    assert client.splits_asked == 0


@pytest.mark.parametrize("bars", [
    pytest.param(series("2021-12-29", "2026-02-06", 40, 50) + series("2026-05-21", TODAY, 49, 60), id="a_long_halt"),
    pytest.param(series("2021-12-29", "2026-02-06", 40, 50) + series("2026-02-09", TODAY, 9, 5), id="a_collapse"),
    pytest.param(series("2021-12-29", "2026-02-06", 40, 50) + series("2026-05-21", TODAY, 9, 5), id="both"),
])
def test_one_company_keeps_its_history_through_a_halt_and_a_collapse(massive, bars):
    one = security("One Inc.", "BBG1", "2001-01-02", "1")
    client = massive(bars=bars, securities={"": one, "2026-02-06": one, "2026-02-09": one, "2026-05-21": one})
    check, _ = loaded("ONEC")
    assert (check["bars"], check["history_note"]) == (len(bars), "")
    assert len(client.looked_up) == 3


@pytest.mark.parametrize("again, places", [("2026-06-23", 0), ("2026-06-24", 1)])
def test_only_more_than_ten_missing_sessions_are_a_gap(massive, again, places):
    """June 19 is a holiday: from the 8th to the 22nd there are ten sessions, to the 23rd eleven."""
    client = massive(bars=series("2021-12-29", "2026-06-05", 50, 60) + series(again, TODAY, 60, 70),
                     securities={"": security("One Inc.", "BBG1", "2001-01-02")})
    note = loaded("ONEC")[0]["history_note"]
    assert len(client.looked_up) == 1 + places and bool(note) is bool(places)


FUND, TRUST = BNY["2026-02-06"], BNY["2026-05-21"]


@pytest.mark.parametrize("answers", [
    pytest.param({}, id="no_answer"),
    pytest.param({"2026-02-06": FUND}, id="none_after"),
    pytest.param({"2026-05-21": TRUST}, id="none_before"),
    pytest.param({"2026-02-06": security("F", None), "2026-05-21": TRUST}, id="no_figi_before"),
    pytest.param({"2026-02-06": FUND, "2026-05-21": security("B", None)}, id="no_figi_after"),
])
@pytest.mark.parametrize("bars, warning", [
    pytest.param(BNY_BARS, "The close went from 10.20 to 138.98 on 2026-05-21 with no split on record: "
                           "prices before that day may belong to another security.", id="jump"),
    pytest.param(series("2021-12-29", "2026-02-06", 14, 10.2) + series("2026-05-21", TODAY, 10.5, 12),
                 "There are no prices between 2026-02-06 and 2026-05-21: "
                 "prices before that gap may belong to another security.", id="gap"),
])
def test_without_both_figis_the_bars_stay_with_a_warning(massive, bars, warning, answers):
    massive(bars=bars, securities={"": BNY[""], **answers})
    check, _ = loaded("BNY")
    assert (check["bars"], check["history_note"]) == (len(bars), warning)


def test_a_gap_in_yahoos_prices_is_a_warning(massive, yahoo, monkeypatch):  # noqa: F811
    monkeypatch.delenv("POLYGON_API_KEY")
    client = massive()
    days = pd.bdate_range("2025-06-02", "2026-02-06").union(pd.bdate_range("2026-05-21", TODAY))
    yahoo.bars = frame(days, [22.0] * len(days))
    check, _ = loaded("BNY")
    assert check["bars"] == len(days) and "between 2026-02-06 and 2026-05-21" in check["history_note"]
    assert client.looked_up == []


THREE = (series("2021-12-29", "2023-03-03", 10, 10) + series("2023-06-05", "2026-02-06", 50, 50)
         + series("2026-05-21", TODAY, 200, 200))
A, B = security("Old Fund", "A"), security("One Inc.", "B", "1999-01-04")


@pytest.mark.parametrize("newer, warned", [
    pytest.param({"2026-02-06": B, "2026-05-21": B}, False, id="the_newer_place_is_one_company"),
    pytest.param({}, True, id="the_newer_place_is_not_known"),
])
def test_an_older_place_is_looked_at_when_the_newer_one_cuts_nothing(massive, newer, warned):
    massive(bars=THREE, securities={"": B, "2023-03-03": A, "2023-06-05": B, **newer})
    check, _ = loaded("ONEC")
    assert check["first_bar"] == "2023-06-05" and check["history_note"].startswith(belong_to("Old Fund"))
    assert ("from 50.00 to 200.00 on 2026-05-21" in check["history_note"]) is warned


def test_the_newest_change_of_owner_ends_the_search(massive):
    client = massive(bars=THREE, securities={"": B, "2026-02-06": A, "2026-05-21": B})
    assert loaded("ONEC")[0]["first_bar"] == "2026-05-21"
    assert "2023-03-03" not in client.looked_up


def test_places_are_looked_for_after_a_list_date_that_cuts_nothing(massive):
    """The company moved its listing in 2025, long after it took the ticker from a fund."""
    massive(bars=THREE, securities={
        "": security("One Inc.", "B", "2025-01-21"), "2025-01-20": B, "2026-02-06": B, "2026-05-21": B,
        "2023-03-03": A, "2023-06-05": B})
    assert loaded("ONEC")[0]["first_bar"] == "2023-06-05"


# --- one company under a new FIGI -------------------------------------------------------

@pytest.mark.parametrize("last, first, before, after, then, now, same", [
    pytest.param("2026-05-26", "2026-05-27", 19.8, 20.06, security("Enviri Corporation", "F1", "1956-05-01", "45876"),
                 security("Enviri Corporation", "F2", "2026-05-27", "2104052"), True, id="NVRI_same_name"),
    pytest.param("2026-12-01", "2026-12-02", 27.78, 30.49, security("Permian Basin Royalty Trust", "F1", "1980-10-24", "319654"),
                 security("PBT Land and Minerals, Inc.", "F2", "2026-12-02", "2142855"), True, id="PBT_traded_on"),
    pytest.param("2026-01-30", "2026-03-31", 0.5863, 8.2, security("Nine Energy Service, Inc.", "F1", "2018-01-19", "1532286"),
                 security("Nine Energy", "F2", "2026-03-31", "1532286"), True, id="NINE_same_filer"),
    pytest.param("2026-01-30", "2026-03-31", 5, 8, security("Same Group plc Ordinary Shares", "F1"),
                 security("SAME GROUP, INC. Class A Common Stock", "F2", "2026-03-31"), True, id="same_name_other_form"),
    pytest.param("2026-02-25", "2026-02-27", 72.8, 14.75, security("Avidity Biosciences, Inc.", "F1", "2020-06-12", "1599901"),
                 security("Atrium Therapeutics, Inc.", "F2", "2026-02-27", "2093101"), False, id="RNA_another_company"),
    pytest.param("2026-02-26", "2026-02-27", 72.8, 14.75, security("Avidity Biosciences, Inc.", "F1"),
                 security("Atrium Therapeutics, Inc.", "F2", "2026-02-27"), False, id="next_day_with_a_jump"),
    pytest.param("2026-02-25", "2026-02-27", 15, 14.75, security("Avidity Biosciences, Inc.", "F1"),
                 security("Atrium Therapeutics, Inc.", "F2", "2026-02-27"), False, id="a_missed_session"),
])
def test_a_restructured_company_is_not_called_another_one(massive, last, first, before, after, then, now, same):
    own = series(first, TODAY, after, after)
    massive(bars=series("2021-12-29", last, before, before) + own, securities={"": now, last: then})
    check, _ = loaded("ABCD")
    assert (check["first_bar"], check["bars"]) == (first, len(own))
    assert check["history_note"] == (
        f"Massive lists ABCD as a new security since {first}, and earlier prices are not used." if same
        else belong_to(then.name))


def test_the_second_cut_does_not_call_one_company_another_either(massive):
    massive(bars=BNY_BARS, securities={**BNY, "2026-02-06": security("Bank of New York Mellon Corp", "F1")})
    assert loaded("BNY")[0]["history_note"] == (
        "Massive lists BNY as a new security since 2026-05-21, and earlier prices are not used.")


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
    big, sessions, own = (50.0, 9_000_000), draws.SESSIONS, 300 - 138
    days = draws.market({
        "SPCX": lambda i: big if 0 < i < 110 or i >= own else None,         # 247 bars, 138 its own
        "BNY": lambda i: (10.0, 9_000_000) if i < 110 else big if i >= own else None,
        "GAP": lambda i: big if i < 130 or i >= own else None,              # a similar price
        "HALT": lambda i: big if i < 130 or i >= own else None,             # the same company
        "FELL": lambda i: (500.0, 9_000_000) if i < own else big,
        "UNKNOWN": lambda i: big if i < 130 or i >= own else None,
        "SMALL": lambda i: (0.1 if i < own else 9.0, 10),                   # too small to be drawn
        "RENAMED": lambda i: big, "HOLDCO": lambda i: big, "NOFIGI": lambda i: big})
    figis = {t: f"F-{t}" for bars in days.values() for t in bars} | {"NOFIGI": None}
    then = {**figis, "SPCX": "ETF", "BNY": "FUND", "GAP": "FUND", "HOLDCO": "OLDCO", "NOFIGI": "X"}
    asked = []

    def look_up(symbol, day=None):
        asked.append(symbol)
        if symbol == "UNKNOWN":
            raise VendorUnavailableError("down")
        listed_on = {"SPCX": sessions[own]}.get(symbol, "2011-03-30")
        return {"name": symbol if not day or day >= sessions[own] else f"Before {symbol}", "cik": None,
                "figi": (figis if not day or day >= sessions[own] else then)[symbol], "list_date": listed_on}

    monkeypatch.setattr(universe, "last_session", lambda day: max(
        pd.Timestamp(d) for d in sessions if pd.Timestamp(d) <= day))
    monkeypatch.setattr(polygon, "market_day", lambda day: days[day])
    monkeypatch.setattr(polygon, "common_stocks", lambda day: draws.listed(days))
    monkeypatch.setattr(polygon, "figis", lambda day: {draws.DATE: figis, sessions[0]: then}[day])
    monkeypatch.setattr(polygon, "security", look_up)
    monkeypatch.setattr(polygon, "load_splits", lambda symbol: [])

    drawn = {row["ticker"] for row in universe.draw(tmp_path / "market", draws.DATE, 200)}

    assert not drawn & {"SPCX", "BNY", "GAP"}
    assert {"HALT", "FELL", "UNKNOWN", "RENAMED", "HOLDCO", "NOFIGI"} <= drawn and len(drawn) == 200
    assert set(asked) == {"SPCX", "BNY", "GAP", "HALT", "FELL", "UNKNOWN", "HOLDCO"}


def test_the_requests_behind_the_two_lookups(monkeypatch):
    asked = draws.client(monkeypatch, get_ticker_details=SPACEX, list_tickers=[
        SimpleNamespace(ticker="SPCX", composite_figi="F1"), SimpleNamespace(ticker="LIN", composite_figi=None)])
    assert polygon.security("SPCX") == {"name": SPACEX.name, "figi": "BBG000NQF3Z5", "list_date": "2026-06-12",
                                        "cik": "0001181412"}
    assert polygon.security("BRK-B", "2026-04-06")["figi"] == "BBG000NQF3Z5"
    assert polygon.figis("2025-10-20") == {"SPCX": "F1", "LIN": None}
    assert asked[0][1:] == (("SPCX",), {"date": None}) and asked[1][1:] == (("BRK.B",), {"date": "2026-04-06"})
    assert asked[2][2] == {"market": "stocks", "active": True, "date": "2025-10-20", "limit": 1000}


def test_a_symbol_polygon_does_not_cover_is_not_looked_up(massive):
    client = massive()
    with pytest.raises(NoMarketDataError, match="US stocks"):
        polygon.security("BTC-USD")
    assert client.looked_up == []
