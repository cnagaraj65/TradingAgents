"""What Python checks before and around the agents: enough bars for an indicator, a
new listing, the price date of a run, invented tool calls, and no prices at all."""

from __future__ import annotations

import io
import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from tests import test_graph_end_to_end as scripted
from tests.test_graph_end_to_end import ScriptedModel, _graph
from tests.test_polygon_vendor import ny, set_clock
from tradingagents.agents import schemas, tools
from tradingagents.agents.analysts import sentiment_analyst
from tradingagents.dataflows import date_window, router
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.vendors import stocktwits
from tradingagents.dataflows.vendors.yahoo import common, market as yahoo_market
from tradingagents.graph import trading_graph

pytestmark = pytest.mark.unit

# A stock that listed on 2026-11-19; Thanksgiving is the one weekday without a bar.
CLOSES = [97.17, 88.91, 87.64, 81.905, 82.79, 91.88, 106.45, 110.76, 111.78, 121.04, 126, 115.68,
          116.8, 118.47, 116.2, 121.64, 123.21, 129.22, 131.4, 137.5, 155.07, 148.5, 137.85, 152.91,
          157.05]
LISTED = pd.bdate_range("2026-11-19", "2026-12-24").drop(pd.Timestamp("2026-11-26"))
CLOSED = [pd.Timestamp(d) for d in (
    "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25")]
NEW_LISTING = ("Trading history starts 2026-11-19 (25 bars). "
               "The 50-day and 200-day averages are not available.")
MARKUP = '<tool_call>{"name": "get_stock_data"}</tool_call> <tool_response>999.99</tool_response>'
TOOLLESS = ("Sentiment Analyst", "Bull Researcher", "Bear Researcher", "Research Manager", "Trader",
            "Aggressive Analyst", "Conservative Analyst", "Neutral Analyst", "Portfolio Manager")


def frame(days, closes) -> pd.DataFrame:
    """Yahoo's answer. Only closes are known, so each bar opens and trades at its close."""
    closes = [float(c) for c in closes]
    return pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes,
                         "Volume": 1_000_000}, index=pd.DatetimeIndex([ny(f"{d:%Y-%m-%d}") for d in days],
                                                                      name="Date"))


def long_history(last="2026-12-24") -> pd.DataFrame:
    days = pd.bdate_range("2025-06-02", last).difference(CLOSED)
    return frame(days, [100 + i * 0.1 for i in range(len(days))])


@pytest.fixture
def yahoo(monkeypatch, tmp_path):
    """Yahoo with the given bars and profile, at a given New York time."""
    served = SimpleNamespace(bars=frame(LISTED, CLOSES), error=None)

    class Ticker:
        info = {"longName": "Newly Listed Inc", "sector": "Technology", "marketCap": 5_000_000_000}

        def __init__(self, symbol):
            pass

        def history(self, **kwargs):
            if served.error:
                raise served.error
            return served.bars.copy()

    def at(moment: str):
        set_clock(monkeypatch, ny(moment))
        for module in (date_window, trading_graph):
            monkeypatch.setattr(module, "get_current_date", lambda: moment[:10])

    monkeypatch.setattr(yahoo_market.yf, "Ticker", Ticker)
    monkeypatch.setattr(common, "vendor_reachable", lambda url: True)
    monkeypatch.setattr(common.time, "sleep", lambda seconds: None)
    set_config({"data_cache_dir": str(tmp_path / "cache")})
    served.at = at
    at("2026-12-27 12:00")
    return served


class Model(ScriptedModel):
    """Answers like ScriptedModel, but the ``inventing`` step writes tool markup ``times`` times."""

    inventing: str = ""
    times: int = 0
    seen: list = Field(default_factory=list)       # (graph step, prompt), shared across bound copies

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        step = run_manager.metadata.get("langgraph_checkpoint_ns", "").split(":")[0]
        self.seen.append((step, "\n".join(str(m.content) for m in messages)))
        if step == self.inventing and self.steps.count(step) <= self.times:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"**Rating**: Buy\n{MARKUP}"))])
        return super()._generate(messages, stop, run_manager, **kwargs)

    @property
    def steps(self):
        return [step for step, _ in self.seen]


@pytest.fixture
def graph(tmp_path, monkeypatch, yahoo):
    """The real graph on Yahoo's bars; the vendors other than prices are not asked."""
    for method, vendors in router.VENDOR_METHODS.items():
        if method not in ("get_stock_data", "get_indicators", "get_fundamentals"):
            for vendor in vendors:
                monkeypatch.setitem(vendors, vendor, lambda *a, _m=method, **k: f"{_m} data")
    monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "no posts")
    monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "no posts")
    trading_graph.resolve_instrument_identity.__globals__["_identity"].cache_clear()

    def build(model=None, **config):
        return _graph(tmp_path, monkeypatch, model or Model(), **config)
    return build


def logged(tmp_path, day):
    return json.loads(next(tmp_path.rglob(f"full_states_log_{day}.json")).read_text(encoding="utf-8"))


def indicator(name, day="2026-12-24", back=40):
    text = tools.get_indicators.func("NEWCO", name, day, back, trade_date=day)
    return dict(re.findall(r"^(\d{4}-\d{2}-\d{2}): (.*)$", text, re.M))


def snapshot(day="2026-12-24"):
    text = tools.get_verified_market_snapshot.func("NEWCO", day, 5, trade_date=day)
    return dict(re.findall(r"^\| (\w+) \| (.+) \|$", text, re.M))


# --- 1. minimum history -------------------------------------------------------

@pytest.mark.parametrize("name, needs", [("close_50_sma", 50), ("close_200_sma", 200)])
def test_a_long_average_of_25_bars_is_not_available(yahoo, name, needs):
    said = f"N/A: needs {needs} daily bars, only 25 exist"
    assert indicator(name)["2026-12-24"] == said
    assert snapshot()[name] == said


def test_the_overview_of_25_bars_gives_no_average_and_no_52_week_level(yahoo, monkeypatch):
    """Yahoo fills these four in for any stock, and from another source than the run's prices."""
    monkeypatch.setattr(yahoo_market.yf.Ticker, "info", {
        **yahoo_market.yf.Ticker.info, "fiftyTwoWeekHigh": 31.0, "fiftyTwoWeekLow": 21.0,
        "fiftyDayAverage": 26.5, "twoHundredDayAverage": 26.5})
    text = tools.get_fundamentals.func("NEWCO", "2026-12-27", trade_date="2026-12-27")
    assert "Market Cap: 5000000000" in text
    assert not re.search(r"Day Average|52 Week|26\.5|31\.0|21\.0", text)


def test_bollinger_still_works_on_the_last_bar(yahoo):
    middle = sum(CLOSES[-20:]) / 20
    assert float(indicator("boll")["2026-12-24"]) == pytest.approx(middle)
    assert float(snapshot()["boll"]) == pytest.approx(middle, abs=0.01)
    for band in ("boll_ub", "boll_lb"):
        assert float(indicator(band)["2026-12-24"]) and float(snapshot()[band])


@pytest.mark.parametrize("name, needs", [
    ("close_10_ema", 10), ("boll", 20), ("boll_ub", 20), ("boll_lb", 20), ("rsi", 15), ("atr", 15),
    ("macd", 26), ("macds", 34), ("macdh", 34), ("vwma", 14), ("mfi", 14), ("close_50_sma", 50),
    ("close_200_sma", 200)])
def test_each_date_is_judged_on_the_bars_it_had(yahoo, name, needs):
    days = long_history().index[-(needs + 5):]
    yahoo.bars = frame(days, [100 + i % 7 for i in range(len(days))])
    before, first = f"{days[needs - 2]:%Y-%m-%d}", f"{days[needs - 1]:%Y-%m-%d}"

    values = indicator(name, back=400)

    assert values[before] == f"N/A: needs {needs} daily bars, only {needs - 1} exist"
    float(values[first])
    if name in snapshot():
        assert snapshot(before)[name] == f"N/A: needs {needs} daily bars, only {needs - 1} exist"
        float(snapshot(first)[name])


def test_the_per_day_fallback_applies_the_same_minimum(yahoo, monkeypatch):
    def broken(*args):
        raise RuntimeError("bulk failed")

    monkeypatch.setattr(yahoo_market, "_get_stock_stats_bulk", broken)
    assert indicator("close_50_sma", back=2)["2026-12-24"] == "N/A: needs 50 daily bars, only 25 exist"
    float(indicator("boll", back=2)["2026-12-24"])


def test_history_cut_at_five_years_is_not_called_all_that_exists(yahoo):
    """Five years are read: a run dated near their start has bars nobody read."""
    days = pd.bdate_range("2021-12-28", "2026-12-24")
    yahoo.bars = frame(days, range(100, 100 + len(days)))
    said = indicator("close_50_sma", "2022-01-31")["2022-01-31"]
    assert said.startswith("N/A: needs 50 daily bars, only 25 ") and "exist" not in said


# --- 2. new listings ----------------------------------------------------------

def test_every_agent_reads_first_that_the_history_is_short(graph):
    model = Model()
    g = graph(model)
    g.propagate("NEWCO", "2026-12-24")

    assert set(model.steps) == {*TOOLLESS, "Market Analyst", "News Analyst", "Fundamentals Analyst"}
    for step, prompt in model.seen:
        assert f"{NEW_LISTING}\nThe instrument to analyze is `NEWCO`" in prompt, step


@pytest.mark.parametrize("bars, missing", [
    (49, " The 50-day and 200-day averages are not available."),
    (50, " The 200-day average is not available."),
    (199, " The 200-day average is not available."),
    (200, ""),
    (251, ""),
    (252, None),        # a year of bars: not a new listing
])
def test_the_listing_sentence_agrees_with_the_indicator_tool(graph, yahoo, bars, missing):
    days = long_history().index[-bars:]
    yahoo.bars = frame(days, [100 + i % 7 for i in range(bars)])
    model = Model()
    graph(model).propagate("NEWCO", "2026-12-24")

    for step, prompt in model.seen:
        if missing is None:
            assert "Trading history starts" not in prompt, step
        else:
            said = f"Trading history starts {days[0]:%Y-%m-%d} ({bars} bars).{missing}"
            assert f"{said}\nThe instrument to analyze is `NEWCO`" in prompt, step
    for name, average in (("close_50_sma", "50-day"), ("close_200_sma", "200-day")):
        for value in (indicator(name)["2026-12-24"], snapshot()[name]):
            assert value.startswith("N/A") is (average in (missing or "")), (name, value)


def test_history_cut_at_five_years_is_not_a_new_listing(graph, yahoo):
    days = pd.bdate_range("2021-12-28", "2026-12-24")
    yahoo.bars = frame(days, range(100, 100 + len(days)))
    model = Model()
    graph(model).propagate("NEWCO", "2022-01-31")
    assert not any("Trading history starts" in prompt for _, prompt in model.seen)


# --- 3. run date and price date -----------------------------------------------

@pytest.mark.parametrize("run_date, price_date", [
    ("2026-05-09", "2026-05-08"),       # Saturday
    ("2026-12-25", "2026-12-24"),       # Friday, Christmas
    ("2026-04-03", "2026-04-02"),       # Good Friday
    ("2026-12-24", "2026-12-24"),
])
def test_the_log_and_the_report_show_both_dates(graph, yahoo, tmp_path, run_date, price_date):
    yahoo.bars = long_history()
    g = graph()
    state, rating = g.propagate("OLDCO", run_date)

    assert rating == "Overweight"
    assert state["trade_date"] == run_date          # the run date is not moved
    entry = logged(tmp_path, run_date)
    assert entry["trade_date"] == entry["price_check"]["run_date"] == run_date
    assert entry["price_check"]["price_date"] == price_date
    line = f"Run date {run_date}, price date {price_date}."
    report = g.save_reports(state, "OLDCO", tmp_path / "report")
    page = (tmp_path / "report" / "complete_report.html").read_text(encoding="utf-8")
    for text in (report.read_text(encoding="utf-8"), page):
        assert line in text
        assert (f"{run_date} is not a trading day" in text) is (run_date != price_date)


@pytest.mark.parametrize("now, last_bar, says", [
    ("2026-12-28 08:00", "2026-12-24", "The 2026-12-28 session has not opened yet."),
    ("2026-12-28 11:00", "2026-12-28", "The 2026-12-28 session is still open."),
    ("2026-12-28 11:00", "2026-12-24", "The 2026-12-28 session is still open."),
    ("2026-12-28 16:10", "2026-12-28", "The 2026-12-28 close is not in yet."),
    ("2026-12-28 18:00", "2026-12-24", "The 2026-12-28 close is not in yet."),
])
def test_a_session_without_its_close_is_said_and_does_not_set_the_price_date(
        graph, yahoo, tmp_path, now, last_bar, says):
    yahoo.at(now)
    yahoo.bars = long_history(last_bar)
    g = graph()
    state, _ = g.propagate("OLDCO", "2026-12-28")

    assert state["price_check"]["price_date"] == "2026-12-24"
    assert state["price_check"]["close_pending"]
    report = g.save_reports(state, "OLDCO", tmp_path / "report").read_text(encoding="utf-8")
    assert says in report and "Run date 2026-12-28, price date 2026-12-24." in report


def test_once_the_close_is_in_the_run_and_price_dates_agree(graph, yahoo):
    yahoo.at("2026-12-28 17:00")
    yahoo.bars = long_history("2026-12-28")
    check = graph().propagate("OLDCO", "2026-12-28")[0]["price_check"]
    assert (check["price_date"], check["note"], check["close_pending"]) == ("2026-12-28", "", False)


def test_a_half_day_closes_at_one(graph, yahoo):
    yahoo.at("2026-12-24 14:00")
    yahoo.bars = long_history("2026-12-24")
    note = graph().propagate("OLDCO", "2026-12-24")[0]["price_check"]["note"]
    assert "close is not in yet" in note and "still open" not in note


def test_a_market_whose_hours_are_not_known_is_not_judged_by_new_yorks(graph, yahoo):
    """Christmas is a New York holiday; a coin trades through it."""
    yahoo.at("2026-12-26 12:00")
    days = pd.date_range("2025-06-02", "2026-12-25")
    yahoo.bars = frame(days, [100.0] * len(days))
    check = graph().propagate("BTC-USD", "2026-12-25", "crypto")[0]["price_check"]
    assert (check["price_date"], check["note"]) == ("2026-12-25", "")


def test_the_us_sessions_follow_the_exchange_calendar():
    from tradingagents.dataflows.sessions import last_session

    closed = {f"{d:%Y-%m-%d}" for d in pd.bdate_range("2025-01-01", "2028-01-31")
              if last_session(d) != d}
    assert closed == {
        "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19",
        "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
        "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
        "2026-09-07", "2026-11-26", "2026-12-25",
        "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
        "2027-09-06", "2027-11-25", "2027-12-24",
        "2028-01-17",       # New Year's Day 2028 is a Saturday, for which the exchange does not close
    }


def test_a_weekend_run_dated_today_still_gets_the_company_overview(graph, yahoo, monkeypatch):
    monkeypatch.setitem(scripted.ARGS, "curr_date", "2026-05-09")   # the date the prompt gives as today
    yahoo.at("2026-05-09 12:00")
    yahoo.bars = long_history("2026-05-08")
    model = Model()
    state, _ = graph(model).propagate("OLDCO", "2026-05-09")

    assert state["price_check"]["price_date"] == "2026-05-08"
    overview = tools.get_fundamentals.func("OLDCO", "2026-05-09", trade_date=state["trade_date"])
    assert "Market Cap: 5000000000" in overview and "withheld" not in overview
    read = [prompt for step, prompt in model.seen if step == "Fundamentals Analyst"]
    assert any("Market Cap: 5000000000" in prompt for prompt in read)


# --- 4. invented tools --------------------------------------------------------

@pytest.mark.parametrize("agent", TOOLLESS)
def test_an_agent_that_invents_a_tool_call_is_asked_once_more(graph, yahoo, agent):
    yahoo.bars = long_history()
    model = Model(inventing=agent, times=1)
    state, rating = graph(model).propagate("OLDCO", "2026-12-24")

    assert model.steps.count(agent) == 2
    assert rating == "Overweight" and not state.get("review_reason")
    assert "tool_call" not in json.dumps({k: v for k, v in state.items() if k != "messages"}, default=str)


@pytest.mark.parametrize("agent", TOOLLESS)
def test_inventing_tools_twice_ends_in_review_with_the_reason(graph, yahoo, tmp_path, agent):
    yahoo.bars = long_history()
    model = Model(inventing=agent, times=99)
    g = graph(model)
    state, rating = g.propagate("OLDCO", "2026-12-24")

    assert model.steps.count(agent) == 2            # one retry, no more
    assert set(TOOLLESS) <= set(model.steps)        # the run was finished
    assert rating == state["final_rating"] == "REVIEW"
    assert agent in state["review_reason"]
    entry = logged(tmp_path, "2026-12-24")
    assert (entry["final_rating"], entry["review_reason"]) == ("REVIEW", state["review_reason"])
    report = g.save_reports(state, "OLDCO", tmp_path / "report").read_text(encoding="utf-8")
    assert "- Rating: REVIEW" in report and state["review_reason"] in report
    assert [e["rating"] for e in g.memory_log.load_entries()] == ["REVIEW"]


def test_markup_in_a_structured_answer_counts_too(graph, yahoo, monkeypatch):
    yahoo.bars = long_history()
    monkeypatch.setitem(scripted.STRUCTURED, schemas.TraderProposal, schemas.TraderProposal(
        action=schemas.TraderAction.BUY, reasoning=MARKUP))
    state, rating = graph(Model(structured=True)).propagate("OLDCO", "2026-12-24")
    assert rating == "REVIEW" and "Trader" in state["review_reason"]


# --- 5. no usable prices ------------------------------------------------------

@pytest.mark.parametrize("bars, error, why", [
    (pd.DataFrame(), None, "no price rows"),
    (None, TimeoutError("down"), "Yahoo Finance"),
    (long_history("2026-10-30"), None, "stale"),
    (frame(LISTED, [float("nan")] * 25), None, "no bar in range has a closing price"),
], ids=["empty", "outage", "stale", "no-close"])
def test_without_usable_prices_there_is_no_debate_and_no_rating(graph, yahoo, tmp_path, bars, error, why):
    yahoo.bars, yahoo.error = bars, error
    model = Model()
    g = graph(model)
    state, rating = g.propagate("NEWCO", "2026-12-24")

    assert model.seen == []                         # no model was called
    assert rating == "REVIEW"
    assert why in state["review_reason"]
    assert logged(tmp_path, "2026-12-24")["review_reason"] == state["review_reason"]
    report = g.save_reports(state, "NEWCO", tmp_path / "report").read_text(encoding="utf-8")
    assert "- Rating: REVIEW" in report and state["review_reason"] in report
    # No decision was made, so a later run on this date can still record one.
    assert g.memory_log.load_entries() == []


def test_the_first_trading_day_has_no_close_to_rate(graph, yahoo):
    yahoo.at("2026-11-19 11:00")
    yahoo.bars = frame(LISTED[:1], CLOSES[:1])
    model = Model()
    state, rating = graph(model).propagate("NEWCO", "2026-11-19")
    assert rating == "REVIEW" and model.seen == [] and state["price_check"]["price_date"] is None


def test_a_streamed_run_without_prices_ends_in_review_too(graph, yahoo):
    yahoo.bars = pd.DataFrame()
    g, merged = graph(), {}
    for _, state in g.stream_run(g.create_run_state("NEWCO", "2026-12-24"), **g.propagator.get_graph_args()):
        merged.update(state or {})
    assert merged["final_rating"] == "REVIEW"
    g.record_decision("NEWCO", "2026-12-24", merged)


# --- StockTwits ---------------------------------------------------------------

def test_stocktwits_posts_reach_the_sentiment_analyst_in_a_run(graph, yahoo, monkeypatch):
    """The whole way from StockTwits' answer to the prompt: this fails if a step drops the source."""
    post = {"created_at": "2026-12-23T15:00:00Z", "body": "NEWCO lockup ends in March",
            "user": {"username": "trader1"}, "entities": {"sentiment": {"basic": "Bearish"}}}
    asked = []

    def answer(request, **kwargs):
        asked.append(request.full_url)
        return io.BytesIO(json.dumps({"messages": [post]}).encode())
    monkeypatch.setattr(stocktwits, "urlopen", answer)
    monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", stocktwits.fetch_stocktwits_messages)
    model = Model()

    graph(model).propagate("NEWCO", "2026-12-27")

    assert asked == ["https://api.stocktwits.com/api/2/streams/symbol/NEWCO.json"]
    prompt = next(text for step, text in model.seen if step == "Sentiment Analyst")
    block = prompt.split("<start_of_stocktwits>")[1].split("<end_of_stocktwits>")[0]
    assert "NEWCO lockup ends in March" in block and "Bearish" in block
