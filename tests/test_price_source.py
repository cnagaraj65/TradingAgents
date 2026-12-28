"""One price source per run: prices, indicators and the snapshot cannot disagree.

The first vendor in the ``core_stock_apis`` order to serve a symbol is kept for
that run, named in every output, and recorded with the run. The next run chooses
again.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from types import SimpleNamespace

import pandas as pd
import pytest
import yfinance as yf

from tests.test_polygon_vendor import TODAY, FakeClient, article, bar, ny, set_clock
from tradingagents.agents.tools import (
    get_indicators,
    get_news,
    get_stock_data,
    get_verified_market_snapshot,
)
from tradingagents.dataflows import prices, router
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import polygon
from tradingagents.dataflows.vendors.yahoo import common, ohlcv

DAYS = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2026-09-01", "2026-12-24")]
POLYGON_CLOSES = {day: 20 + i * 0.013579 for i, day in enumerate(DAYS)}
YAHOO_CLOSES = {day: 19 + i * 0.024681 for i, day in enumerate(DAYS)}
POLYGON, YAHOO = "Polygon (Massive)", "Yahoo Finance"


def _yahoo_frame(closes):
    index = pd.DatetimeIndex([ny(d) for d in closes], name="Date")
    values = list(closes.values())
    return pd.DataFrame({"Open": values, "High": [v + 1 for v in values], "Low": [v - 1 for v in values],
                         "Close": values, "Volume": 1_000_000}, index=index)


@pytest.fixture
def market(monkeypatch, tmp_path):
    """Both vendors healthy, with closes that differ; each can be taken down."""
    set_config({"data_cache_dir": str(tmp_path / "cache"), "data_vendors": {
        "core_stock_apis": "polygon,yfinance", "technical_indicators": "polygon,yfinance",
        "news_data": "polygon,yfinance"}})
    monkeypatch.setenv("POLYGON_API_KEY", "k")
    monkeypatch.setattr(common.time, "sleep", lambda seconds: None)
    set_clock(monkeypatch, ny(f"{TODAY} 18:00"))
    client = FakeClient(bars=[bar(d, c) for d, c in POLYGON_CLOSES.items()],
                        news=[article("2026-12-23T10:00:00Z", "Polygon story")])
    monkeypatch.setitem(sys.modules, "massive", SimpleNamespace(RESTClient=client))
    yahoo = SimpleNamespace(error=None, calls=0, frame=_yahoo_frame(YAHOO_CLOSES))

    def history(self, **kwargs):
        yahoo.calls += 1
        if yahoo.error:
            raise yahoo.error
        return yahoo.frame.copy()

    story = {"content": {"title": "Yahoo story", "pubDate": "2026-12-23T10:00:00Z"}}
    monkeypatch.setattr(yf.Ticker, "history", history)
    monkeypatch.setattr(yf.Ticker, "get_news", lambda self, count: [story])
    return SimpleNamespace(polygon=client, yahoo=yahoo, cache=tmp_path / "cache", monkeypatch=monkeypatch)


def _expire_cache(market):
    for path in market.cache.glob("*.csv"):
        path.unlink()


def _stock(end=TODAY, start="2026-12-14"):
    return get_stock_data.func("MDU", start, end, trade_date=TODAY)


def _rsi(day=TODAY):
    return get_indicators.func("MDU", "rsi", day, 10, trade_date=TODAY)


def _snapshot(day=TODAY):
    return get_verified_market_snapshot.func("MDU", day, 5, trade_date=TODAY)


def _news():
    return get_news.func("MDU", "2026-12-20", TODAY, trade_date=TODAY)


def _last_close(table: str) -> str:
    return table.strip().splitlines()[-1].split(",")[4]


def _snapshot_close(text: str) -> str:
    return re.search(r"\| Close \| (\S+) \|", text).group(1)


# --- one source, named ---------------------------------------------------------

@pytest.mark.unit
def test_all_three_price_tools_read_polygon_and_say_so(market):
    with prices.price_run():
        outs = [_stock(), _rsi(), _snapshot()]
    for out in outs:
        assert POLYGON in out and YAHOO not in out
        assert "splits" in out and "not dividends" in out
    assert market.yahoo.calls == 0


@pytest.mark.unit
@pytest.mark.parametrize("up", ["polygon", "yahoo"])
def test_the_snapshot_close_equals_the_price_tool_close(market, up):
    if up == "yahoo":
        market.polygon.error = TimeoutError("down")
    with prices.price_run():
        table, snapshot = _stock(), _snapshot()
    expected = (POLYGON_CLOSES if up == "polygon" else YAHOO_CLOSES)["2026-12-24"]
    assert _last_close(table) == _snapshot_close(snapshot) == common.price_text(expected)


@pytest.mark.unit
@pytest.mark.parametrize("error", [TimeoutError("read timed out"), RuntimeError("too many 429 error responses")],
                         ids=["timeout", "429"])
@pytest.mark.parametrize("tool", [_stock, _rsi, _snapshot, _news], ids=["prices", "indicators", "snapshot", "news"])
def test_a_polygon_outage_falls_back_to_yahoo_which_is_named(market, tool, error):
    market.polygon.error = error
    out = tool()
    assert YAHOO in out and POLYGON not in out
    if tool is not _news:
        assert "splits and dividends" in out


@pytest.mark.unit
@pytest.mark.parametrize("tool", [_stock, _rsi, _snapshot, _news], ids=["prices", "indicators", "snapshot", "news"])
def test_no_key_and_an_empty_answer_also_fall_back(market, tool):
    market.polygon.bars = market.polygon.news = ()
    assert YAHOO in tool()
    _expire_cache(market)
    market.monkeypatch.delenv("POLYGON_API_KEY")
    assert YAHOO in tool()


@pytest.mark.unit
def test_indicators_follow_the_price_order_not_their_own(market):
    set_config({"data_vendors": {"core_stock_apis": "yfinance", "technical_indicators": "polygon,yfinance"}})
    out = _rsi()
    assert YAHOO in out and not market.polygon.asked


@pytest.mark.unit
def test_an_outage_of_both_is_unavailable_and_asks_each_once(market):
    market.polygon.error = market.yahoo.error = TimeoutError("down")
    for tool in (_stock, _rsi, _snapshot):
        market.polygon.asked.clear()
        market.yahoo.calls = 0
        out = tool()
        assert out.startswith("DATA_UNAVAILABLE"), out
        assert (len(market.polygon.asked), market.yahoo.calls) == (1, 1)


@pytest.mark.unit
def test_polygon_down_and_yahoo_empty_is_not_a_claim_about_the_symbol(market):
    market.polygon.error = TimeoutError("down")
    market.yahoo.frame = pd.DataFrame()
    market.monkeypatch.setattr(common, "vendor_reachable", lambda url: True)
    assert _stock().startswith("DATA_UNAVAILABLE")


@pytest.mark.unit
def test_no_future_row_reaches_any_tool(market):
    day = "2026-12-21"
    for out in (_stock(end=day), _rsi(day), _snapshot(day)):
        dates = re.findall(r"^\|? ?(\d{4}-\d{2}-\d{2})", out, re.M)
        assert dates and max(dates) == day


# --- one run's choice --------------------------------------------------------

@pytest.mark.unit
def test_a_kept_source_that_fails_later_is_not_swapped(market):
    with prices.price_run():
        assert POLYGON in _stock()
        market.polygon.error = TimeoutError("down")
        _expire_cache(market)
        out = _snapshot()
    assert out.startswith("DATA_UNAVAILABLE") and POLYGON in out
    assert market.yahoo.calls == 0


@pytest.mark.unit
def test_a_fallback_is_kept_when_polygon_comes_back(market):
    market.polygon.error = TimeoutError("down")
    with prices.price_run():
        assert YAHOO in _stock()
        market.polygon.error = None
        _expire_cache(market)
        assert YAHOO in _snapshot() and YAHOO in _rsi()


@pytest.mark.unit
def test_a_fallback_does_not_carry_into_the_next_run(market):
    market.polygon.error = TimeoutError("down")
    with prices.price_run() as first:
        _stock()
    market.polygon.error = None
    with prices.price_run() as second:
        _stock()
    assert first.records["MDU"]["vendor"] == "yfinance"
    assert second.records["MDU"]["vendor"] == "polygon"


@pytest.mark.unit
def test_two_runs_at_the_same_time_do_not_share_a_choice(market):
    """Both runs are open at once: one chose Yahoo during an outage, the other Polygon after it."""
    chose, results = threading.Barrier(2, timeout=20), {}
    first_done = threading.Event()

    def outage_run():
        with prices.price_run():
            market.polygon.error = TimeoutError("down")
            _stock()
            market.polygon.error = None
            first_done.set()
            chose.wait()
            results["outage"] = _snapshot()

    def healthy_run():
        first_done.wait(20)
        with prices.price_run():
            _stock()
            chose.wait()
            results["healthy"] = _snapshot()

    threads = [threading.Thread(target=t) for t in (outage_run, healthy_run)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert YAHOO in results["outage"] and POLYGON in results["healthy"]


@pytest.mark.unit
def test_parallel_tool_calls_in_one_run_make_one_choice(market):
    """Polygon fails only its first request: a second chooser would pick Polygon."""
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    answers = iter([TimeoutError("down")])
    real = market.polygon.list_aggs

    def flaky(**kwargs):
        error = next(answers, None)
        if error:
            raise error
        return real(**kwargs)

    market.polygon.list_aggs = flaky
    with prices.price_run(), ThreadPoolExecutor(8) as threads:
        jobs = [threads.submit(copy_context().run, t) for t in [_stock, _rsi, _snapshot] * 3]
        outs = [j.result() for j in jobs]
    assert all(YAHOO in out and POLYGON not in out for out in outs)


@pytest.mark.unit
def test_a_resumed_run_reads_its_saved_choice(market, tmp_path):
    saved = tmp_path / "run.prices.json"
    market.polygon.error = TimeoutError("down")
    with prices.price_run(saved):
        _stock()
    market.polygon.error = None
    with prices.price_run(saved) as resumed:
        assert resumed.records["MDU"]["vendor"] == "yfinance"   # before any tool is called
        assert YAHOO in _snapshot()


@pytest.mark.unit
def test_the_record_holds_what_was_served(market):
    with prices.price_run() as run:
        _stock(end="2026-12-22")
        _snapshot()
        _stock(end="2026-12-15")        # an earlier read does not move the last bar back
    assert run.records == {"MDU": {
        "vendor": "polygon", "source": POLYGON, "adjustment": polygon.SOURCE["adjustment"],
        "last_bar": "2026-12-24", "last_bar_final": True, "split_basis": TODAY}}
    json.dumps(run.records)


# --- open session, volumes, history limit -----------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("clock, final", [("11:00", False), ("16:05", False), ("16:30", True)])
@pytest.mark.parametrize("vendor", ["polygon", "yahoo"])
def test_the_bar_of_an_open_session_is_labelled_not_final(market, vendor, clock, final):
    set_clock(market.monkeypatch, ny(f"{TODAY} {clock}"))
    market.polygon.bars = [*market.polygon.bars, bar(TODAY, 25.0)]
    market.yahoo.frame = _yahoo_frame({**YAHOO_CLOSES, TODAY: 25.0})
    if vendor == "yahoo":
        market.polygon.error = TimeoutError("down")
    with prices.price_run() as run:
        for out in (_stock(), _snapshot(), _rsi()):
            assert ("NOT FINAL" in out) is not final, out
    assert run.records["MDU"]["last_bar"] == TODAY
    assert run.records["MDU"]["last_bar_final"] is final


@pytest.mark.unit
def test_a_past_analysis_date_is_final_while_today_trades(market):
    set_clock(market.monkeypatch, ny(f"{TODAY} 11:00"))
    market.polygon.bars = [*market.polygon.bars, bar(TODAY, 25.0)]
    assert "NOT FINAL" not in _stock(end="2026-12-24")


@pytest.mark.unit
@pytest.mark.parametrize("bar_date, symbol, downloaded, final", [
    # A bar downloaded during the session stays not final after the bell, until refetched.
    ("2026-12-28 00:00:00-05:00", "MDU", "2026-12-28 20:59+00:00", False),
    ("2026-12-28 00:00:00-05:00", "MDU", "2026-12-28 21:20+00:00", True),
    # A coin's day is the UTC day; a market whose hours are not known here waits for its midnight.
    ("2026-12-28 00:00:00+00:00", "BTC-USD", "2026-12-28 23:59+00:00", False),
    ("2026-12-28 00:00:00+00:00", "BTC-USD", "2026-12-29 00:00+00:00", True),
    ("2026-12-28 00:00:00+09:00", "7203.T", "2026-12-28 05:00+00:00", False),
    ("2026-12-28 00:00:00+09:00", "7203.T", "2026-12-28 15:00+00:00", True),
    # Futures trade past the stock market's close.
    ("2026-12-28 00:00:00-05:00", "GC=F", "2026-12-28 21:30+00:00", False),
])
def test_when_a_session_is_final(bar_date, symbol, downloaded, final):
    assert ohlcv._session_is_final(bar_date, symbol, pd.Timestamp(downloaded)) is final


@pytest.mark.unit
def test_volumes_print_as_whole_numbers(market):
    with prices.price_run():
        table, snapshot = _stock(), _snapshot()
    assert table.strip().splitlines()[-1].split(",")[5] == "1000000"
    assert "| Volume | 1000000 |" in snapshot


@pytest.mark.unit
def test_a_request_from_before_the_history_says_where_it_starts(market):
    out = _stock(start="2015-01-01")
    assert f"start at {DAYS[0]}" in out
    assert "start at" not in _stock()


@pytest.mark.unit
def test_a_window_with_no_rows_is_no_data(market):
    out = get_stock_data.func("MDU", "2026-12-26", "2026-12-27", trade_date=TODAY)
    assert out.startswith("NO_DATA_AVAILABLE"), out


# --- the graph: state log, report, resume, backtest -------------------------------

@pytest.fixture
def graph(market, monkeypatch, tmp_path):
    from tests.test_graph_end_to_end import ScriptedModel, _Client
    from tradingagents.agents import context
    from tradingagents.agents.analysts import sentiment_analyst
    from tradingagents.dataflows.config import get_config
    from tradingagents.graph import trading_graph

    three = {"get_stock_data", "get_indicators", "get_news"}
    for method, vendors in router.VENDOR_METHODS.items():
        for vendor in vendors:
            if method not in three:
                monkeypatch.setitem(vendors, vendor, lambda *a, _m=method, **k: f"{_m} data")
    monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "no posts")
    monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "no posts")
    monkeypatch.setattr(yf.Ticker, "info", property(lambda self: {"longName": "MDU Resources"}))
    context._identity.cache_clear()
    monkeypatch.setattr("tests.test_graph_end_to_end.ARGS", {
        "curr_date": "2026-12-24", "start_date": "2026-12-14", "end_date": "2026-12-24",
        "indicator": "rsi", "topic": "Fed", "freq": "quarterly"})

    def build(model=None, **config):
        model = model or ScriptedModel(structured=True)
        cfg = {**get_config(), "results_dir": str(tmp_path / "results"),
               "memory_log_path": str(tmp_path / "log.md"), **config}
        monkeypatch.setattr(trading_graph, "create_tier_client", lambda c, tier, **k: _Client(model))
        return trading_graph.TradingAgentsGraph(config=cfg, debug=config.get("debug", False))
    return build


def _logged(tmp_path, day):
    return json.loads(next(tmp_path.rglob(f"full_states_log_{day}.json")).read_text(encoding="utf-8"))


@pytest.mark.unit
def test_the_state_log_and_report_name_the_source_that_served(graph, market, tmp_path):
    market.polygon.error = TimeoutError("down")
    g = graph()
    state, _ = g.propagate("MDU", "2026-12-24")

    logged = _logged(tmp_path, "2026-12-24")
    assert logged["run_settings"]["data_vendors"]["core_stock_apis"] == "polygon,yfinance"
    assert logged["price_data"]["MDU"]["source"] == YAHOO
    assert logged["price_data"]["MDU"]["last_bar"] == "2026-12-24"

    report = g.save_reports(state, "MDU", tmp_path / "report")
    page = (tmp_path / "report" / "complete_report.html").read_text(encoding="utf-8")
    line = next(x for x in report.read_text(encoding="utf-8").splitlines() if x.startswith("- Price data:"))
    for text in (line, page):
        assert YAHOO in text and "splits and dividends" in text and "last bar 2026-12-24" in text


@pytest.mark.unit
def test_the_streamed_run_the_cli_uses_records_the_source_too(graph):
    g = graph()
    merged = {}
    for _, state in g.stream_run(g.create_run_state("MDU", "2026-12-24"), **g.propagator.get_graph_args()):
        merged.update(state or {})
    assert merged["price_data"]["MDU"]["vendor"] == "polygon"


@pytest.mark.unit
def test_two_runs_at_once_on_one_graph_keep_their_own_source(graph, market, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import ContextVar

    in_outage: ContextVar[bool] = ContextVar("in_outage")
    both_asking = threading.Barrier(2, timeout=30)
    met = set()
    real = market.polygon.list_aggs

    def list_aggs(**kwargs):
        if in_outage.get() not in met:      # hold each run's first request until the other's
            met.add(in_outage.get())
            both_asking.wait()
        if in_outage.get():
            raise TimeoutError("down")
        return real(**kwargs)

    market.polygon.list_aggs = list_aggs
    g = graph()

    def run(day, outage):
        in_outage.set(outage)
        return g.propagate("MDU", day)[0]

    with ThreadPoolExecutor(2) as threads:
        down = threads.submit(run, "2026-12-23", True)
        up = threads.submit(run, "2026-12-24", False)
        assert down.result()["price_data"]["MDU"]["vendor"] == "yfinance"
        assert up.result()["price_data"]["MDU"]["vendor"] == "polygon"
    assert _logged(tmp_path, "2026-12-23")["price_data"]["MDU"]["vendor"] == "yfinance"
    assert _logged(tmp_path, "2026-12-24")["price_data"]["MDU"]["vendor"] == "polygon"


@pytest.mark.unit
def test_a_reused_graph_chooses_again_for_each_backtest_cell(graph, market, tmp_path, monkeypatch):
    """run_backtest runs every cell on one graph: an outage in the first is not the second's."""
    from tradingagents import backtest
    from tradingagents.dataflows.config import get_config

    monkeypatch.setattr(backtest, "TradingAgentsGraph", lambda analysts, config: graph(**{
        k: config[k] for k in ("results_dir", "memory_log_path")}))

    def progress(index, total, ticker, date):
        market.polygon.error = TimeoutError("down") if index == 1 else None
        _expire_cache(market)

    monkeypatch.setattr("tradingagents.graph.trading_graph.settlement.settle_all_pending",
                        lambda *a, **k: SimpleNamespace(failed=[]))
    monkeypatch.setattr("tradingagents.graph.trading_graph.settlement.settle_pending",
                        lambda *a, **k: SimpleNamespace(failed=[]))
    config = {**get_config(), "results_dir": str(tmp_path / "results")}
    result = backtest.run_backtest(["MDU"], ["2026-12-23", "2026-12-24"], config, progress=progress)

    assert result.cells_run == 2, result.failures
    assert _logged(tmp_path, "2026-12-23")["price_data"]["MDU"]["vendor"] == "yfinance"
    assert _logged(tmp_path, "2026-12-24")["price_data"]["MDU"]["vendor"] == "polygon"


@pytest.mark.unit
def test_a_crashed_run_resumes_on_its_source_and_a_finished_one_leaves_nothing(graph, market, tmp_path):
    from tests.test_graph_end_to_end import ScriptedModel

    model = ScriptedModel(structured=True)
    g = graph(model, checkpoint_enabled=True)
    market.polygon.error = TimeoutError("down")

    def crash(*args):
        raise RuntimeError("crash")

    with pytest.MonkeyPatch.context() as patch, pytest.raises(RuntimeError, match="crash"):
        patch.setattr(g, "record_decision", crash)
        g.propagate("MDU", "2026-12-24")
    saved = list(market.cache.rglob("*.prices.json"))
    assert len(saved) == 1

    market.polygon.error = None
    state, _ = g.propagate("MDU", "2026-12-24")
    assert state["price_data"]["MDU"]["vendor"] == "yfinance"
    assert not list(market.cache.rglob("*.prices.json"))

    fresh, _ = g.propagate("MDU", "2026-12-24")
    assert fresh["price_data"]["MDU"]["vendor"] == "polygon"


@pytest.mark.unit
def test_a_choice_left_without_a_checkpoint_is_not_a_resume(graph, market):
    from tradingagents.graph.checkpointer import prices_path

    g = graph(checkpoint_enabled=True)
    tid = g.begin_checkpoint("MDU", "2026-12-24")
    g.end_checkpoint()
    path = prices_path(g.config["data_cache_dir"], tid)
    path.write_text(json.dumps({"MDU": {"vendor": "yfinance"}}), encoding="utf-8")

    state, _ = g.propagate("MDU", "2026-12-24")

    assert state["price_data"]["MDU"]["vendor"] == "polygon"


@pytest.mark.unit
def test_clearing_all_checkpoints_clears_saved_choices(tmp_path):
    from tradingagents.graph.checkpointer import clear_all_checkpoints, prices_path

    path = prices_path(tmp_path, "abc")
    path.write_text("{}", encoding="utf-8")
    assert clear_all_checkpoints(tmp_path) == 0
    assert not path.exists()


@pytest.mark.unit
def test_a_kept_source_error_is_typed(market):
    with prices.price_run():
        prices.load_ohlcv("MDU", TODAY)
        market.polygon.error = TimeoutError("down")
        _expire_cache(market)
        with pytest.raises(VendorUnavailableError, match="kept"):
            prices.load_ohlcv("MDU", TODAY)
