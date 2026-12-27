"""The fact checker: stated numbers against the run's own prices, with no model asked.

``fixtures/fact_check_logs.json`` holds verbatim lines of real runs with the closes and
indicators of their dates. The full logs are read as well where this machine has them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from stockai_config import STOCKAI_CONFIG
from tests.test_graph_end_to_end import STRUCTURED
from tests.test_input_checks import (  # noqa: F401 - graph and yahoo are fixtures
    Model,
    graph,
    logged,
    long_history,
    yahoo,
)
from tradingagents.agents import schemas
from tradingagents.agents.fact_check import check_facts, failure_reason

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
LOGS = json.loads((Path(__file__).parent / "fixtures" / "fact_check_logs.json").read_text(encoding="utf-8"))
LIMITS = STOCKAI_CONFIG["fact_check"]


def rows_of(name: str, **changes) -> list[dict]:
    case = LOGS[name]
    state = {"trade_date": name.split()[1], "company_of_interest": name.split()[0],
             "trader_investment_plan": case["trader"], "final_trade_decision": case["final"],
             "market_report": case.get("market_report", ""), **changes}
    return check_facts(state, case, LIMITS)


def found(rows, check, status=None):
    return [r for r in rows if r["check"] == check and status in (None, r["status"])]


def worst(rows) -> str:
    return next((s for s in ("FAIL", "WARN") if any(r["status"] == s for r in rows)), "OK")


# --- the regression cases ------------------------------------------------------

@pytest.mark.parametrize("name, check, status, stated, actual", [
    ("MRVL 2026-04-15", "current price", "FAIL", "87.09", "134.6"),
    ("MRVL 2026-04-15", "portfolio", "FAIL", "$10,000", "no portfolio"),
    ("MRVL 2026-04-09", "current price", "FAIL", "87.45", "119.93"),
    ("ANT 2026-12-25", "invented tools", "FAIL", "", "no tools"),
    ("DELL 2026-12-26", "invented tools", "FAIL", "", "no tools"),
    ("DELL 2026-12-26", "current price", "FAIL", "123.67", "369.71"),
    ("LUNR 2026-04-10", "current price", "WARN", "21.97", "23.57"),
    ("MDU 2026-05-07", "current price", "OK", "22.47", "22.47"),
    ("OPLN 2026-05-07", "current price", "OK", "37.67", "37.67"),
    ("NVDA 2026-04-14", "current price", "OK", "196", "196.51"),
    ("DELL 2026-12-27", "direction", "WARN", "376.18", "below"),
    ("NVDA 2026-12-27", "trader levels", "WARN", "124.6", "119.22"),
])
def test_a_past_run_is_judged_as_it_should_have_been(name, check, status, stated, actual):
    hits = [r for r in found(rows_of(name), check, status) if stated in r["claim"]]
    assert hits and actual in hits[0]["actual"]


@pytest.mark.parametrize("name, verdict", [
    ("MRVL 2026-04-15", "FAIL"), ("MRVL 2026-04-09", "FAIL"), ("ANT 2026-12-25", "FAIL"),
    ("DELL 2026-12-26", "FAIL"), ("LUNR 2026-04-10", "WARN"), ("MDU 2026-05-07", "OK"),
    ("OPLN 2026-05-07", "OK"), ("NVDA 2026-04-14", "OK"),
    ("DELL 2026-12-27", "WARN"), ("NVDA 2026-12-27", "WARN"),
])
def test_the_verdict_of_a_past_run(name, verdict):
    assert worst(rows_of(name)) == verdict


def test_the_stock_whose_tools_were_invented_had_its_price_right():
    assert found(rows_of("ANT 2026-12-25"), "current price", "FAIL") == []


def test_a_line_that_corrects_itself_is_no_false_alarm():
    assert worst(rows_of("MKL 2026-05-09")) == "OK"


def test_an_average_given_as_the_price_is_named():
    row = found(rows_of("MRVL 2026-04-09"), "current price", "FAIL")[0]
    assert "50-day average" in row["actual"]


def test_the_two_new_runs_warn_for_nothing_but_the_known_mistakes():
    bad = {name: [(r["check"], r["where"]) for r in rows_of(name) if r["status"] != "OK"]
           for name in ("DELL 2026-12-27", "NVDA 2026-12-27")}
    assert bad == {"DELL 2026-12-27": [("direction", "Market Analyst")],
                   "NVDA 2026-12-27": [("trader levels", "Trader")]}


@pytest.mark.parametrize("name", [n for n in LOGS if not n.startswith("MKL")])
def test_the_full_log_gives_the_same_verdict(name):
    ticker, day = name.split()
    file = f"{ticker}/TradingAgentsStrategy_logs/full_states_log_{day}.json"
    path = ROOT / "results" / file if day == "2026-12-27" else ROOT.parent / "TradingAgents" / "results" / file
    if not path.exists():
        pytest.skip("this machine does not have the log")
    log = json.loads(path.read_text(encoding="utf-8"))
    log.setdefault("trader_investment_plan", log.get("trader_investment_decision"))
    assert worst(check_facts(log, LOGS[name], LIMITS)) == worst(rows_of(name))


# --- the rules, one by one -----------------------------------------------------

FACTS = {
    "source": "Test prices",
    "closes": {"2026-12-01": 90.0, "2026-12-22": 97.0, "2026-12-23": 104.0, "2026-12-24": 100.0},
    "indicators": {"close_10_ema": 98.0, "close_50_sma": 110.0, "close_200_sma": "N/A: needs 200 daily bars, only 60 exist",
                   "rsi": 55.3, "boll": 95.0, "boll_ub": 112.0, "boll_lb": 78.0,
                   "macd": -2.56, "macds": -4.0, "macdh": 1.44, "atr": 5.0},
}


def proposal(action="Buy", reasoning="r", entry=100.0, stop=95.0):
    return schemas.render_trader_proposal(schemas.TraderProposal(
        action=action, reasoning=reasoning, entry_price=entry, stop_loss=stop))


def check(final="", trader=None, facts=FACTS, rating="Hold", **state):
    state = {"trade_date": "2026-12-24", "company_of_interest": "TEST",
             "trader_investment_plan": trader if trader is not None else proposal(action="Hold"),
             "final_trade_decision": f"**Rating**: {rating}\n\n{final}", "final_rating": rating, **state}
    return check_facts(state, facts, LIMITS)


def bad(rows):
    return [(r["check"], r["status"]) for r in rows if r["status"] != "OK"]


@pytest.mark.parametrize("text, status", [
    ("The current price is $101.90.", "OK"),
    ("The current price is $98.10.", "OK"),
    ("**Current Price:** ~$104", "WARN"),                       # the close of the day before
    ("The current price is $97.", "FAIL"),
    ("TEST is currently trading at $80.", "FAIL"),
    ("| **Current Price** | $80.00 | down |", "FAIL"),
    ("The last close was 80.", "FAIL"),
    ("Reduce at current levels (~$80).", "WARN"),               # the levels may be another thing's
    ("AMD is currently trading at $80.", "WARN"),               # a peer, or this company by a name not known
    ("At AMD's current price of $80 it is cheap.", "WARN"),
    ("The stock is currently trading at $80.", "FAIL"),
    ("Testwell is currently trading at $80.", "FAIL"),          # the company, by the run's own context
])
def test_a_stated_price(text, status):
    rows = found(check(text, instrument_context="Company: Testwell Inc."), "current price")
    assert [r["status"] for r in rows] == [status]
    assert rows[0]["where"] == "Portfolio Manager" and rows[0]["claim"]
    assert "100.0" in rows[0]["actual"] and "2026-12-24" in rows[0]["source"] and "Test prices" in rows[0]["source"]


@pytest.mark.parametrize("text", [
    "TEST is currently trading at 21.4x earnings.",
    "The current price is 15% below its peak.",
    "The plan was written when TEST was trading at $80.",
    "If the current price is $80 at the open, do nothing.",
    "Its cash is currently at $80 billion.",
    "The 50-day SMA is now at $110.",
    "Confirm the live price first.",
    "Oil at a current price of $80 per barrel hurts.",
    "A price target of $140 looks fair.",
    "Exposure would be NVDA ($21,750) + TEST ($2,500).",
])
def test_what_is_not_a_statement_of_the_price(text):
    assert found(check(text), "current price") == []


@pytest.mark.parametrize("low, high, bad_price", [(98, 102, False), (120, 130, True)])
def test_a_price_given_as_a_range(low, high, bad_price):
    rows = found(check(f"Reduce at current levels (${low}-${high})."), "current price")
    assert [r["status"] for r in rows] == ["WARN" if bad_price else "OK"]


def test_a_live_price_is_not_taken_for_an_invented_one():
    facts = {**FACTS, "live": {"date": "2026-12-28", "price": 108.0}}
    row, = found(check("The current price is $108.", facts=facts), "current price")
    assert row["status"] == "WARN" and "not a close" in row["actual"]


@pytest.mark.parametrize("text, status", [
    ("RSI at 55.3 is neutral.", "OK"),
    ("RSI is 55.", "OK"),                                       # rounded, not wrong
    ("RSI at 70 is stretched.", "WARN"),
    ("RSI at 70 may fall.", "WARN"),                            # the verb, not the month
    ("MACD is still -2.56.", "OK"),
    ("The MACD histogram at +1.44 is positive.", "OK"),
    ("The MACD histogram at +8.09 is positive.", "WARN"),
    ("Support is the 50-day average (110.40).", "OK"),
    ("The hard stop is $90 (50-day SMA).", "WARN"),
    ("ATR of 9.1 is large.", "WARN"),
    ("The 200-day SMA at $105 is resistance.", "WARN"),         # there is no such average to quote
])
def test_a_quoted_indicator(text, status):
    assert [r["status"] for r in found(check(text), "indicator")] == [status]


@pytest.mark.parametrize("text", [
    "Buy if RSI falls below 40.", "RSI rose from 26 to 55 in seven weeks.", "Set the stop 2x ATR (~$10) lower.",
    "In November RSI was 26.", "The RSI at 26 in November was the low.", "Stocks above RSI 85 fall back.",
    "RSI(14) is neutral.", "The view that RSI at 26 reflected smart money selling does not hold.",
])
def test_an_indicator_that_is_not_quoted_for_today(text):
    assert found(check(text), "indicator") == []


@pytest.mark.parametrize("entry, stop, expected", [
    (100, 95, []),
    (121, 95, ["entry"]), (79, 75, ["entry"]), (119, 95, []),
    (100, 59, ["stop"]), (100, 61, []),
])
def test_a_level_far_from_the_last_close(entry, stop, expected):
    rows = [r for r in found(check(trader=proposal(entry=entry, stop=stop)), "level distance") if r["status"] == "WARN"]
    assert [next(w for w in ("entry", "stop") if w in r["claim"].lower()) for r in rows] == expected


@pytest.mark.parametrize("text, level", [
    ("Stop on close below 90.97.", "90.97"), ("A hard stop at $80-85 holds.", "80"), ("Keep a $91 stop.", "91"),
])
def test_a_stop_in_prose_is_read_whole(text, level):
    row, = (r for r in found(check(text), "level distance") if r["where"] == "Portfolio Manager")
    assert row["status"] == "OK" and level in row["claim"]


@pytest.mark.parametrize("action, rating, stop, status", [
    ("Buy", "Buy", 105, "FAIL"), ("Buy", "Overweight", 105, "FAIL"), ("Hold", "Overweight", 105, "FAIL"),
    ("Buy", "Buy", 95, "OK"), ("Sell", "Sell", 105, None), ("Hold", "Hold", 105, None),
])
def test_a_buy_with_its_stop_above_the_entry(action, rating, stop, status):
    rows = found(check(trader=proposal(action, stop=stop), rating=rating), "stop side")
    assert [r["status"] for r in rows] == ([status] if status else [])


def test_levels_read_from_prose_only_warn():
    rows = found(check("Entry at $100 with a stop at $105.", rating="Buy"), "stop side", "WARN")
    assert len(rows) == 1 and rows[0]["where"] == "Portfolio Manager"


@pytest.mark.parametrize("text, status", [
    ("Current cash balance: **$10,000**, enough for a position.", "FAIL"),
    ("Deploy $2,500 (25% of available cash).", "FAIL"),
    ("The existing portfolio already holds NVDA at a gain.", "FAIL"),
    ("You already hold 50 shares.", "FAIL"),
    ("Your unrealized gain is 45%.", "FAIL"),
    ("Trim your existing position.", "WARN"),
    ("The company used 40% of available cash for buybacks.", "WARN"),
    ("The portfolio already has AI exposure through NVDA.", "FAIL"),
    ("The current portfolio includes Blackwell and Rubin.", None),
    ("The existing portfolio has 4,000 patents.", None),
    ("If you already hold 0.5x, keep it.", None),
    ("Portfolio context was not provided.", None),
    ("Your current holdings and cash are unknown.", None),
    ("The company has $585M cash and a cash balance of $2.1 billion.", None),
    ("Existing holders should trim 40% and lock in gains.", None),
    ("Limit it to 5% of portfolio.", None),
    ("Gross margin gains and cash flow support it.", None),
])
def test_a_claim_about_an_account_nobody_supplied(text, status):
    assert [r["status"] for r in found(check(text), "portfolio")] == ([status] if status else [])
    assert found(check(text, portfolio_context="Portfolio at the analysis date:\n- Cash"), "portfolio") == []


@pytest.mark.parametrize("text, status", [
    ("The 12-24 close is only about 6 dollars above the 12-23 close of 104.", "WARN"),
    ("The 12-24 close is about 3 dollars above the 12-22 close of 97.", "OK"),
    ("The price is above the December 1 close.", "OK"),
    ("Price (100) sits below the 10 EMA (98).", "WARN"),
    ("The stock is well below both the 10-day EMA and the 50-day SMA.", "WARN"),
    ("The stock is well below the 50-day SMA (110).", "OK"),
    ("| 50 SMA | $110 | Bearish | Price 9% below; |", "OK"),
    ("| 50 SMA | $110 | Bullish | Price 9% above; |", "WARN"),
    ("- **10 EMA:** 98 (just below current price)", "OK"),
    ("- **50 SMA:** 110 (just below current price)", "WARN"),
    ("The price is trading above all major moving averages.", "WARN"),
])
def test_above_and_below(text, status):
    for where, key in (("Market Analyst", "market_report"), ("Fundamentals Analyst", "fundamentals_report")):
        rows = found(check(**{key: text}), "direction")
        assert rows and worst(rows) == status and {r["where"] for r in rows} == {where}


@pytest.mark.parametrize("text", [
    "A close above the 50 SMA would confirm it.", "Add once price is above the 50-day average.",
    "The 10 EMA is above the 50 SMA.", "MACD is above its signal line.", "Volume is above average.",
    "Price was above the 50 SMA in October.", "Wait for a break above the 50-day SMA.",
    "The price is above the 200-day SMA.",                      # no such average exists yet
    "The price is above the December 6 close.",                 # a Sunday
    "Forward P/E is above its 10-year average.", "Place the stop below the 10 EMA.",
])
def test_what_claims_no_direction(text):
    assert found(check(market_report=text), "direction") == []


@pytest.mark.parametrize("reasoning, expected", [
    ("Entry is near $100 with the stop at $95.", []),
    ("The stop at the 2x ATR level (~90) limits the loss.", ["stop"]),
    ("An entry around $92 is better.", ["entry"]),
    ("No level is given here.", []),
])
def test_the_traders_reasoning_against_its_own_fields(reasoning, expected):
    rows = found(check(trader=proposal(reasoning=reasoning)), "trader levels", "WARN")
    assert [next(w for w in ("entry", "stop") if w in r["actual"].lower()) for r in rows] == expected


@pytest.mark.parametrize("text", [
    "price " + "1" * 24 + " x", "price " + "1," * 12 + " x", "current price " + "is at " * 1000 + "x",
    "price" + " " * 5000 + "x", "price is " + "still just well far " * 500 + "x",
    "the price is above the 50 SMA " + "and is " * 1000, "stop " + "on a b " * 500,
], ids=["digits", "commas", "gap", "spaces", "words", "and", "stop"])
def test_odd_text_does_not_hold_up_a_paid_run(text):
    began = time.monotonic()
    check(text, trader=proposal(reasoning=text), market_report=text)
    assert time.monotonic() - began < 2


def test_without_prices_the_checks_not_made_are_said():
    rows = check("The current price is $80. You already hold 50 shares.", facts={"problem": "Yahoo Finance: down"})
    assert ("portfolio", "FAIL") in bad(rows)
    said, = found(rows, "prices")
    assert said["status"] == "WARN" and "Yahoo Finance: down" in said["actual"]
    assert not found(rows, "current price")


def test_the_reason_names_every_failed_claim_and_no_warning():
    rows = check("The current price is $80. You already hold 50 shares. RSI at 70.")
    reason = failure_reason(rows)
    assert "$80" in reason and "50 shares" in reason and "RSI" not in reason
    assert failure_reason(check("Fine.")) == ""


def test_several_failures_are_numbered_in_the_reason():
    rows = [{"status": "FAIL", "where": "Trader", "check": "portfolio", "claim": c, "actual": "unknown",
             "source": "the run's inputs"} for c in ("cash A", "cash B")]
    reason = failure_reason(rows)
    assert reason.startswith("The fact check failed on 2 claims. (1) Trader, portfolio: \"cash A\"")
    assert "; (2) Trader, portfolio: \"cash B\"" in reason


# --- in the run ----------------------------------------------------------------

def decided(monkeypatch, rating=schemas.PortfolioRating.OVERWEIGHT, **fields):
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, schemas.PortfolioDecision(
        rating=rating, **{"executive_summary": "s", "investment_thesis": "t", **fields}))


def test_a_failed_check_turns_the_rating_into_review(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch, investment_thesis="The current price is $55.")
    g = graph(Model(structured=True), fact_check=LIMITS)
    state, rating = g.propagate("OLDCO", "2026-12-24")

    assert rating == state["final_rating"] == "REVIEW" and state["original_rating"] == "Overweight"
    assert "$55" in state["review_reason"]
    assert state["final_trade_decision"].startswith("**Rating**: REVIEW")
    entry = logged(tmp_path, "2026-12-24")
    assert (entry["final_rating"], entry["original_rating"]) == ("REVIEW", "Overweight")
    row, = found(entry["fact_check"], "current price")
    close = 100 + (len(yahoo.bars) - 1) * 0.1
    assert row["status"] == "FAIL" and f"{close:.2f}" in row["actual"] and "Yahoo" in row["source"]
    assert [e["rating"] for e in g.memory_log.load_entries()] == ["REVIEW"]
    report = g.save_reports(state, "OLDCO", tmp_path / "report").read_text(encoding="utf-8")
    assert "- Rating: REVIEW" in report and "$55" in report


def test_a_warning_leaves_the_rating(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch, investment_thesis="RSI at 12 is low.")
    state, rating = graph(Model(structured=True), fact_check=LIMITS).propagate("OLDCO", "2026-12-24")
    assert rating == state["original_rating"] == "Overweight" and not state.get("review_reason")
    entry = logged(tmp_path, "2026-12-24")
    assert entry["original_rating"] == entry["final_rating"] == "Overweight"
    assert bad(entry["fact_check"]) == [("indicator", "WARN")]


def test_no_step_of_a_streamed_run_shows_the_rating_that_failed(graph, yahoo, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch, investment_thesis="The current price is $55.")
    g = graph(Model(structured=True), fact_check=LIMITS)
    seen = {state["final_rating"] for _, state in g.stream_run(
        g.create_run_state("OLDCO", "2026-12-24"), **g.propagator.get_graph_args()) if state and state.get("final_rating")}
    assert seen == {"REVIEW"}


def test_the_checker_asks_no_model(graph, yahoo, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    plain, checked = Model(structured=True), Model(structured=True)
    graph(plain).propagate("OLDCO", "2026-12-24")
    graph(checked, fact_check=LIMITS).propagate("OLDCO", "2026-12-24")
    assert len(plain.calls) == len(checked.calls)


def test_an_indicator_without_a_number_is_said_to_be_missing(yahoo):  # noqa: F811
    from tradingagents.dataflows.price_facts import load_price_facts
    facts = load_price_facts("NEWCO", "2026-12-24")             # 25 bars
    assert facts["closes"]["2026-12-24"] == 157.05 and facts["live"] is None
    assert facts["indicators"]["close_50_sma"] == "N/A: needs 50 daily bars, only 25 exist"
    assert all(isinstance(v, str) or v == v for v in facts["indicators"].values())


def test_the_bar_of_an_open_session_is_not_the_last_close(yahoo):  # noqa: F811
    from tradingagents.dataflows.price_facts import load_price_facts
    yahoo.at("2026-12-28 11:00")
    yahoo.bars = long_history("2026-12-28")
    facts = load_price_facts("OLDCO", "2026-12-28")
    assert list(facts["closes"])[-1] == "2026-12-24" and facts["live"]["date"] == "2026-12-28"


def test_the_thresholds_are_stockai_settings():
    assert LIMITS == {"price_pct": 2.0, "indicator_pct": 1.0, "entry_pct": 20.0, "stop_pct": 40.0,
                      "same_level_pct": 1.0}
