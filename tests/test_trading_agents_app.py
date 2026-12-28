"""The Streamlit app on a fake graph: what it shows, keeps, refuses, and writes to Word."""

import io
import json
import socket
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
docx = pytest.importorskip("docx")

from streamlit.testing.v1 import AppTest  # noqa: E402

from stockai_app import runner  # noqa: E402
from stockai_config import STOCKAI_CONFIG  # noqa: E402

pytestmark = pytest.mark.unit

APP = str(Path(__file__).resolve().parents[1] / "trading_agents_app.py")
RATINGS = ["Buy", "Overweight", "Hold", "Underweight", "Sell", "REVIEW"]
MODELS = ["Claude Sonnet 5.6 ($2 in / $10 out)", "Claude Opus 5.6 ($4 in / $20 out)",
          "Claude Fable 5.2 ($8 in / $40 out)", "Claude Haiku 5.5 (from $0.10 in / $0.50 out)"]
ANALYSTS = ["market", "social", "news", "fundamentals"]
_connect = socket.socket.connect      # read before conftest refuses connections


@pytest.fixture(autouse=True)
def _event_loops_work(_no_network, monkeypatch):
    """On Windows an asyncio loop, which Streamlit opens, connects to itself. Allow that and nothing else."""
    refuse = socket.socket.connect

    def loopback_only(self, address):
        return (_connect if address[0] in ("127.0.0.1", "::1") else refuse)(self, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)


def test_the_page_tests_still_cannot_reach_the_network():
    with pytest.raises(OSError, match="reach the network"):
        socket.socket().connect(("192.0.2.1", 80))


def final_state(**changes):
    state = {
        "market_report": "Market text.", "sentiment_report": "Sentiment text.",
        "news_report": "News text.", "fundamentals_report": "Fundamentals text.",
        "investment_debate_state": {"bull_history": "Bull text.", "bear_history": "Bear text."},
        "investment_plan": "Research manager text.",
        "trader_investment_plan": "Trader text.",
        "risk_debate_state": {"aggressive_history": "Aggressive text.",
                              "conservative_history": "Conservative text.",
                              "neutral_history": "Neutral text."},
        "final_trade_decision": "Decision text.",
        "price_data": {},
    }
    return {**state, **changes}


class FakeGraph:
    """Reports its agents through the callbacks, then answers, fails or waits as told."""

    def __init__(self, script):
        self.script, self.built, self.calls = script, [], []

    def __call__(self, selected_analysts, config):
        self.selected, self.config = list(selected_analysts), config
        self.built.append((self.selected, config))
        return self

    def run_settings(self):
        return {"version": "0.7.1", "commit": "abc123 with uncommitted changes", "deep_think_llm": self.config["deep_think_llm"],
                "quick_think_llm": self.config["quick_think_llm"], "analysts": self.selected,
                "max_debate_rounds": self.config["max_debate_rounds"], "max_risk_discuss_rounds": 1,
                "data_vendors": self.config["data_vendors"], "tool_vendors": {}}

    def propagate(self, ticker, trade_date, portfolio=None, callbacks=None):
        self.calls.append((ticker, trade_date, portfolio))
        callbacks[0].on_chain_start({}, {}, run_id="1", name="Market Analyst")
        callbacks[0].on_chain_end({}, run_id="1")
        callbacks[0].on_chain_start({}, {}, run_id="2", name="News Analyst")
        step = self.script.pop(0)
        if isinstance(step, threading.Event):
            assert step.wait(30)
            step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def app(monkeypatch):
    """Opens the app on a graph that follows the given script."""
    monkeypatch.setattr(runner, "_active", None)

    def open_app(*script):
        graph = FakeGraph(list(script))
        monkeypatch.setattr(runner, "TradingAgentsGraph", graph)
        at = AppTest.from_file(APP, default_timeout=30).run()
        assert not at.exception
        return at, graph
    return open_app


def press(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception
    return at


def wait(at):
    """Let the active run end, then let the page notice."""
    active = runner.active_run()
    if active:
        active.thread.join(timeout=30)
    at.run()
    assert not at.exception
    return at


def run_analysis(at):
    return wait(press(at, "▶ Run Analysis"))


def text_of(at):
    return "\n".join(str(e.value) for kind in ("markdown", "caption", "info", "warning", "error", "subheader")
                     for e in getattr(at, kind))


def box(at):
    return [m.value for m in at.markdown if 'class="decision-box' in m.value]


def word(at):
    assert [b.label for b in at.download_button] == ["⬇ Download Report (.docx)"]
    return docx.Document(io.BytesIO(at.session_state["page"]["doc"]))


def word_text(document):
    cells = [c.text for t in document.tables for r in t.rows for c in r.cells]
    return "\n".join([p.text for p in document.paragraphs] + cells)


@pytest.mark.parametrize("rating", RATINGS)
def test_the_screen_and_the_word_report_show_the_rating_propagate_returned(app, rating):
    # The text argues for another rating: only the returned value may be shown.
    other = "Sell" if rating != "Sell" else "Buy"
    at, _ = app((final_state(final_trade_decision=f"**Rating**: {other}", final_rating=other), rating))

    run_analysis(at)

    assert box(at) == [f'<div class="decision-box {rating.lower()}">Final Decision: {rating}</div>']
    signal = next(p for p in word(at).paragraphs if "Signal:" in p.text)
    assert signal.runs[-1].text == rating
    assert signal.runs[-1].bold


def test_results_stay_when_other_controls_are_used(app):
    at, graph = app((final_state(), "Buy"))
    run_analysis(at)
    before, doc = box(at), at.session_state["page"]["doc"]

    at.download_button[0].click().run()
    assert box(at) == before
    at.checkbox(key="analyst_news").uncheck().run()
    assert box(at) == before
    at.text_input[0].set_value("AMD").run()

    assert box(at) == before
    assert at.session_state["page"]["doc"] == doc
    # What is shown is still the run that was made, not what the sidebar now says.
    assert any(s.value.startswith("Analysis: NVDA") for s in at.subheader)
    assert "Not run" not in text_of(at)
    assert len(graph.calls) == 1


def test_only_a_new_run_clears_the_results(app):
    gate = threading.Event()
    at, graph = app((final_state(), "Buy"), gate, (final_state(), "Sell"))
    run_analysis(at)

    at.text_input[0].set_value("").run()
    press(at, "▶ Run Analysis")                 # refused: no ticker
    assert "Please enter a ticker symbol." in text_of(at)
    assert "Final Decision: Buy" in box(at)[0]

    at.text_input[0].set_value("AMD").run()
    press(at, "▶ Run Analysis")
    assert box(at) == [] and not at.download_button
    gate.set()
    wait(at)

    assert "Final Decision: Sell" in box(at)[0]
    assert [c[0] for c in graph.calls] == ["NVDA", "AMD"]


def test_all_four_analysts_are_ticked_by_default(app):
    at, graph = app((final_state(), "Buy"))
    assert [at.checkbox(key=f"analyst_{k}").value for k in ANALYSTS] == [True] * 4

    run_analysis(at)

    assert graph.built[0][0] == ANALYSTS
    assert "Not run" not in text_of(at) + word_text(word(at))


def test_an_unticked_analyst_is_shown_as_not_run(app):
    at, graph = app((final_state(news_report=""), "Buy"))
    at.checkbox(key="analyst_news").uncheck().run()

    run_analysis(at)

    assert graph.built[0][0] == ["market", "social", "fundamentals"]
    news = next(e for e in at.expander if e.label == "📰 News Analysis")
    assert [m.value for m in news.markdown] == ["Not run"]
    paragraphs = [p.text for p in word(at).paragraphs]
    assert paragraphs[paragraphs.index("News Analysis") + 1] == "Not run"


def test_a_report_an_analyst_did_not_write_is_reported_missing(app):
    at, _ = app((final_state(news_report=""), "Buy"))

    run_analysis(at)

    news = next(e for e in at.expander if e.label == "📰 News Analysis")
    assert [m.value for m in news.markdown] == ["No report was produced."]
    assert "No report was produced." in word_text(word(at))


def test_progress_is_shown_and_no_second_run_starts_while_one_is_active(app):
    gate = threading.Event()
    at, graph = app(gate, (final_state(), "Hold"))
    try:
        press(at, "▶ Run Analysis")
        for _ in range(500):            # until the worker is at the gate
            if ("News Analyst", runner.RUNNING) in runner.active_run().progress():
                break
            time.sleep(0.01)
        shown = text_of(at.run())
        assert "✅ Market Analyst" in shown
        assert "🔄 News Analyst" in shown
        assert "⬜ Portfolio Manager" in shown
        button = next(b for b in at.button if b.label == "▶ Run Analysis")
        assert button.disabled

        at.checkbox(key="analyst_news").uncheck().run()     # the run is not disturbed
        assert "✅ Market Analyst" in text_of(at)

        reloaded = AppTest.from_file(APP, default_timeout=30).run()
        assert "✅ Market Analyst" in text_of(reloaded)     # a reloaded page finds its run
        assert next(b for b in reloaded.button if b.label == "▶ Run Analysis").disabled
    finally:
        gate.set()
    wait(at)

    assert "Final Decision: Hold" in box(at)[0]
    assert len(graph.calls) == 1


def test_a_failed_run_is_not_retried_and_can_be_resumed(app):
    at, graph = app(ConnectionError("connection reset"), (final_state(), "Underweight"))
    at.checkbox(key="analyst_social").uncheck().run()

    run_analysis(at)

    assert len(graph.calls) == 1                            # no restart by itself
    assert "ConnectionError: connection reset" in text_of(at)
    assert box(at) == [] and not at.download_button

    # Resume continues the failed run, whatever the sidebar says by now.
    at.checkbox(key="analyst_social").check().run()
    at.text_input[0].set_value("AMD").run()
    wait(press(at, "↻ Resume"))

    assert graph.calls[0] == graph.calls[1]
    assert graph.built[0] == graph.built[1]
    assert "Final Decision: Underweight" in box(at)[0]
    assert "Resume" not in " ".join(b.label for b in at.button)


def test_the_portfolio_file_is_optional(app):
    at, graph = app((final_state(), "Buy"))

    run_analysis(at)

    assert graph.calls[0][2] is None
    assert "No portfolio supplied" in text_of(at)
    assert "No portfolio supplied" in word_text(word(at))


def test_a_portfolio_file_reaches_the_run(app):
    at, graph = app((final_state(), "Buy"))
    book = {"cash": 2500, "currency": "USD", "positions": [{"ticker": "NVDA", "quantity": 10}]}
    at.file_uploader[0].set_value(("book.json", json.dumps(book).encode(), "application/json")).run()

    run_analysis(at)

    assert graph.calls[0][2].position_in("NVDA").quantity == 10
    assert "No portfolio supplied" not in text_of(at) + word_text(word(at))
    assert "book.json" in word_text(word(at))


def test_a_portfolio_file_that_cannot_be_read_stops_the_run(app):
    at, graph = app()
    at.file_uploader[0].set_value(("book.json", b"{broken", "application/json")).run()

    press(at, "▶ Run Analysis")

    assert graph.calls == []
    assert "book.json" in text_of(at)
    assert "No portfolio supplied" not in text_of(at)


PAST_DATE_NOTE = ("Past date: company overview, insider trades and prediction markets are not "
                  "available.")


def test_the_analysis_date_is_today_and_carries_no_note(app):
    at, graph = app((final_state(), "Buy"))
    assert at.date_input[0].value == date.today()
    assert PAST_DATE_NOTE not in text_of(at)

    run_analysis(at)

    assert graph.calls[0][1] == date.today().isoformat()


def test_an_earlier_date_says_what_is_not_available(app):
    earlier = date.today() - timedelta(days=1)
    at, graph = app((final_state(), "Buy"))

    at.date_input[0].set_value(earlier).run()

    assert PAST_DATE_NOTE in [c.value for c in at.sidebar.caption]
    run_analysis(at)
    assert graph.calls[0][1] == earlier.isoformat()
    at.date_input[0].set_value(date.today()).run()
    assert PAST_DATE_NOTE not in text_of(at)


def test_the_word_report_records_the_run_settings(app):
    at, graph = app((final_state(), "Buy"))
    run_analysis(at)

    rows = {r.cells[0].text: r.cells[1].text for r in word(at).tables[0].rows}

    assert rows["TradingAgents version"] == "0.7.1"
    assert rows["Git commit"] == "abc123 with uncommitted changes"
    assert "Git commit: abc123 with uncommitted changes" in [t.value for t in at.text]
    assert rows["Deep think model"] == "claude-sonnet-5-6"
    assert rows["Quick think model"] == "claude-haiku-5-5"
    assert rows["Analysts"] == "market, sentiment, news, fundamentals"
    assert "fundamental_data: sec_edgar, yfinance" in rows["Data vendors"]
    assert rows["Analysis date"] == graph.calls[0][1] == date.today().isoformat()
    assert rows["Run time"].startswith(f"{date.today():%Y-%m-%d} ")


def test_only_listed_models_are_offered(app):
    at, graph = app((final_state(), "Buy"))
    deep, quick = at.selectbox
    assert deep.options == quick.options == MODELS
    assert (deep.value, quick.value) == ("claude-sonnet-5-6", "claude-haiku-5-5")
    assert "Prices are per million tokens" in text_of(at)


def test_the_run_and_the_word_report_get_the_exact_model_ids(app):
    at, graph = app((final_state(), "Buy"))
    at.selectbox[0].select("claude-fable-5-2").run()
    at.selectbox[1].select("claude-opus-5-6").run()

    run_analysis(at)

    assert graph.config["deep_think_llm"] == "claude-fable-5-2"
    assert graph.config["quick_think_llm"] == "claude-opus-5-6"
    rows = {r.cells[0].text: r.cells[1].text for r in word(at).tables[0].rows}
    assert rows["Deep think model"] == "claude-fable-5-2"
    assert rows["Quick think model"] == "claude-opus-5-6"
    assert "Claude Fable 5.2" not in word_text(word(at))


def test_the_quick_box_says_that_it_makes_most_of_the_calls(app):
    at, _ = app()
    sidebar = list(at.sidebar.children.values())
    quick = next(i for i, e in enumerate(sidebar) if getattr(e, "label", None) == "Quick Think LLM")
    assert sidebar[quick + 1].type == "caption"
    assert "about 15 of the 17 calls" in sidebar[quick + 1].value


@pytest.mark.parametrize("box, setting, default", [
    (0, "deep_think_llm", "claude-sonnet-5-6"),
    (1, "quick_think_llm", "claude-haiku-5-5"),
])
def test_a_configured_model_the_app_does_not_offer_is_said(app, monkeypatch, box, setting, default):
    monkeypatch.setitem(STOCKAI_CONFIG, setting, "claude-opus-4-5")
    at, _ = app()
    assert at.selectbox[box].value == default
    assert "claude-opus-4-5 (stockai_config.py) is not offered here" in text_of(at)


def test_invented_tool_results_are_flagged_on_screen_and_in_word(app):
    at, _ = app((final_state(trader_investment_plan="<tool_call>get_price</tool_call>"), "Buy"))

    run_analysis(at)

    warning = "An agent invented tool results in this run. Do not rely on it."
    assert warning in [e.value for e in at.error]
    assert warning in word_text(word(at))


def price_check(**changes):
    return {"run_date": "2026-12-27", "price_date": "2026-12-24", "first_bar": "2021-12-28", "bars": 1254,
            "new_listing": False, "close_pending": False, "problem": "",
            "note": "2026-12-27 is not a trading day. The last close is 2026-12-24.", **changes}


def test_the_run_date_and_the_price_date_are_on_screen_and_in_word(app):
    at, _ = app((final_state(price_check=price_check()), "Buy"))
    run_analysis(at)

    dates = ("Run date 2026-12-27, price date 2026-12-24. 2026-12-27 is not a trading day. "
             "The last close is 2026-12-24.")
    assert dates in [i.value for i in at.info]
    document = word(at)
    assert dates in word_text(document)
    assert "Price Date: 2026-12-24" in next(p.text for p in document.paragraphs if "Signal:" in p.text)


def test_a_session_still_open_is_a_warning(app):
    note = "The 2026-12-28 session is still open. The last close is 2026-12-24."
    at, _ = app((final_state(price_check=price_check(note=note, close_pending=True)), "Buy"))
    run_analysis(at)
    assert any(note in w.value for w in at.warning)
    assert note in word_text(word(at))


def test_a_run_without_prices_shows_review_and_why(app):
    reason = "No usable price data, so no rating and no debate: no price rows"
    check = price_check(price_date=None, first_bar=None, bars=0, note="", problem="no price rows")
    at, _ = app(({"price_check": check, "final_rating": "REVIEW", "review_reason": reason,
                  "final_trade_decision": f"**Rating**: REVIEW\n\n{reason}", "price_data": {}}, "REVIEW"))
    run_analysis(at)

    assert "Final Decision: REVIEW" in box(at)[0]
    assert reason in [w.value for w in at.warning]
    assert "Run date 2026-12-27, price date none." in text_of(at)
    assert reason in word_text(word(at)) and "Price Date: none" in word_text(word(at))


def test_the_word_report_keeps_its_formatting_and_survives_control_characters(app):
    text = "## Trend\n- **Up** since\x0b May\n\n| Level | Price |\n|---|---|\n| Support | 100 |"
    at, _ = app((final_state(market_report=text), "Buy"))
    run_analysis(at)

    document = word(at)

    assert any(p.text == "Trend" and p.style.name == "Heading 2" for p in document.paragraphs)
    bullet = next(p for p in document.paragraphs if p.style.name == "List Bullet")
    assert bullet.text == "Up since May" and [r.text for r in bullet.runs if r.bold] == ["Up"]
    assert [c.text for c in document.tables[1].rows[1].cells] == ["Support", "100"]


FACTS = [
    {"check": "current price", "status": "FAIL", "where": "Trader", "claim": "trading at $87.09, not $90 | <b>",
     "actual": "134.60", "source": "Polygon (Massive), 2026-04-15 close"},
    {"check": "indicator", "status": "WARN", "where": "Portfolio Manager", "claim": "RSI at 44.37",
     "actual": "RSI 81.88", "source": "Polygon (Massive), verified snapshot of 2026-04-15"},
    {"check": "indicator", "status": "OK", "where": "Trader", "claim": "ATR of 6.02", "actual": "ATR 6.02",
     "source": "Polygon (Massive), verified snapshot of 2026-04-15"},
]


def test_the_fact_check_is_on_screen_and_in_word(app):
    at, _ = app((final_state(fact_check=FACTS, original_rating="Overweight", final_rating="REVIEW",
                             review_reason='Trader: "trading at $87.09" (actual: $134.60)'), "REVIEW"))
    run_analysis(at)

    assert "Final Decision: REVIEW" in box(at)[0]
    section = next(e for e in at.expander if "Fact Check" in e.label)
    assert "1 FAIL, 1 WARN, 1 OK" in section.label and section.proto.expanded
    shown = section.table[0].value
    assert list(shown.columns) == ["Result", "Check", "Agent", "Claim", "True value", "Source"]
    assert list(shown["Result"]) == ["FAIL", "WARN", "OK"]
    # Two dollar signs would be drawn as a formula.
    assert r"\$87.09, not \$90" in shown["Claim"].iloc[0]
    assert any(r"\$87.09" in w.value for w in at.warning)

    document = word(at)
    table = next(t for t in document.tables if t.rows[0].cells[0].text == "Result")
    assert [c.text for c in table.rows[1].cells] == [
        "FAIL", "current price", "Trader", "trading at $87.09, not $90 | <b>", "134.60",
        "Polygon (Massive), 2026-04-15 close"]
    assert len(table.rows) == 4


def test_no_trade_is_the_headline_and_the_agents_rating_an_opinion(app):
    verdict = {
        "verdict": "No trade", "agents_rating": "Overweight", "start": "Overweight", "reason": "Rule 2 Stop failed: too far.",
        "rules": [{"rule": "2 Stop", "result": "FAIL", "inputs": "entry $370.00; stop $340.00", "limit": "8%",
                   "source": "the Trader's fields", "reason": "too far"}],
        "vetoes": [], "warnings": ["Earnings date unknown: check it yourself before buying."], "info": [], "size": None,
        "sizing": "a third\nnow", "levels": [{"label": "Buy at", "value": 370.0, "agent": "Trader", "text": "Buy at 370.00"}]}
    at, _ = app((final_state(verdict=verdict, final_rating="No trade", original_rating="Overweight"), "No trade"))
    run_analysis(at)

    assert box(at) == ['<div class="decision-box no-trade">Final Decision: No trade</div>']
    assert ".decision-box.no-trade" in text_of(at)
    assert "Agents' rating: **Overweight (opinion)**" in text_of(at)
    section = next(e for e in at.expander if "Verdict" in e.label)
    shown = "\n".join(section.table[0].value["Detail"])
    assert r"entry \$370.00; stop \$340.00" in shown and "Buy at 370.00, from the Trader" in shown

    said = word_text(word(at))
    for part in ("No trade", "Overweight (opinion)", "Rule 2 Stop", "FAIL: too far.", "Earnings date unknown", "a third now"):
        assert part in said, part


OPINION = "The agents' opinion, not the decision. The final decision is {}."


@pytest.mark.parametrize("agents, final", [("Overweight", "No trade"), ("Buy", "REVIEW")])
def test_the_text_below_the_badge_is_labelled_as_opinion_when_python_differs(app, agents, final):
    at, _ = app((final_state(final_trade_decision=f"**Rating**: {agents}", original_rating=agents), final))
    run_analysis(at)

    shown = [m.value for m in at.markdown]
    assert "### Final Decision" not in shown
    heading = shown.index("### Agents' Opinion")
    assert shown[heading + 1] == f"**Rating**: {agents}"
    assert OPINION.format(final) in [w.value for w in at.warning]

    paragraphs = [p.text for p in word(at).paragraphs]
    assert "Final Decision" not in paragraphs
    heading = paragraphs.index("Agents' Opinion")
    assert paragraphs[heading + 1:heading + 3] == [OPINION.format(final), f"Rating: {agents}"]


def test_the_text_keeps_its_heading_when_the_verdict_agrees(app):
    at, _ = app((final_state(final_trade_decision="**Rating**: Buy", original_rating="Buy"), "Buy"))
    run_analysis(at)
    assert "### Final Decision" in [m.value for m in at.markdown]
    assert "Final Decision" in [p.text for p in word(at).paragraphs]
    assert "opinion" not in text_of(at) + word_text(word(at))


@pytest.mark.parametrize("state, says", [
    ({"fact_check": []}, "No claim that can be checked was found."),
    ({}, "No fact check is recorded for this run."),
])
def test_a_run_without_checked_claims_says_so(app, state, says):
    at, _ = app((final_state(**state), "Buy"))
    run_analysis(at)
    assert says in text_of(at) and says in word_text(word(at))
