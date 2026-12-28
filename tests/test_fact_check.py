"""The fact checker: stated numbers against the run's own prices, with no model asked.

``fixtures/fact_check_logs.json`` holds verbatim lines of real runs with the closes and
indicators of their dates. The full logs are read as well where this machine has them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.runnables import RunnableLambda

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
from tradingagents.agents.account_claims import account_claims
from tradingagents.agents.fact_check import check_facts, failure_reason
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.trader.trader import create_trader
from tradingagents.dataflows import prices
from tradingagents.portfolio import PortfolioContext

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


# The logs that have no lines in the fixture: only their prices are kept, so they are read where this machine has them.
PRICES = json.loads((Path(__file__).parent / "fixtures" / "saved_log_prices.json").read_text(encoding="utf-8"))
SAVED = {"old": ROOT.parent / "TradingAgents", "v071": ROOT, "live": ROOT.parents[1] / "live_check_DELL_2026-12-27"}


@pytest.mark.parametrize("name, verdict", [
    ("old AAOI 2026-04-10", "WARN"), ("old ADTN 2026-04-14", "OK"), ("old AEHR 2026-04-15", "WARN"),
    ("old DELL 2026-05-09", "OK"), ("old MAC 2026-04-14", "WARN"), ("old MRVL 2026-04-14", "OK"),
    ("old MRVL 2026-05-25", "OK"), ("v071 MRVL 2026-12-27", "OK"), ("live DELL 2026-12-27", "OK"),
])
def test_the_other_saved_logs_keep_their_verdict(name, verdict):
    where, ticker, day = name.split()
    path = SAVED[where] / "results" / ticker / "TradingAgentsStrategy_logs" / f"full_states_log_{day}.json"
    if not path.exists():
        pytest.skip("this machine does not have the log")
    log = {"trade_date": day, "company_of_interest": ticker} | json.loads(path.read_text(encoding="utf-8"))
    log.setdefault("trader_investment_plan", log.get("trader_investment_decision"))
    assert worst(check_facts(log, PRICES[name], LIMITS)) == verdict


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


def price_rows(text, **state):
    return found(check(text, instrument_context="Company: Testwell Inc.", **state), "current price")


@pytest.mark.parametrize("text", [
    "TEST trades at {}.", "The stock closed at {}.", "Price: {}", "Spot is {}.",                   # the audit's four
    "**Price:** ~{}", "| **Price** | {} |", "- Stock price: {}", "Closing price: {}", "Close: {}",
    "Testwell closed at {}.", "Testwell Inc. shares trade at {}.", "TEST's stock trades at about {}.",
    "The shares are at {}.", "The stock price is {}.", "The stock is {} today.", "TEST changes hands at {}.",
    "TEST trades at {}, well above its average.", "Buy now, as TEST trades at {}.", "Valuation: TEST trades at {}.",
    "TEST closed at {} on December 24.", "On 2026-12-24, the stock closed at {}.", "The spot price is {}.",
    "Revenue is up 40%. The stock trades at {}.\n\nIts revenue, it says, is up.",
])
def test_a_plain_statement_of_the_price(text):
    assert [r["status"] for r in price_rows(text.format("$450"))] == ["FAIL"]
    assert [r["status"] for r in price_rows(text.format("$101"))] == ["OK"]
    assert [r["status"] for r in price_rows(text.format("$104"))] == ["WARN"]       # the close of the day before


@pytest.mark.parametrize("text", [
    "Shares of TEST closed at {}.", "TEST last traded at {}.", "TEST has closed at {}.", "TEST settled at {}.",
    "TEST finished the session at {}.", "The stock trades for {}.",
    "TEST has just closed at {}.", "TEST shares last traded at {}.", "TEST ended the day at {}.",
    "The stock closed the trading session at {}.", "TEST is trading for {}.", "Shares of Testwell trade for about {}.",
    "TEST closed at {}, a new 52-week high.", "TEST closed at {}, up from $90 in November.",
])
def test_another_plain_statement_of_the_price(text):
    assert [r["status"] for r in price_rows(text.format("$450"))] == ["FAIL"]
    assert [r["status"] for r in price_rows(text.format("$101"))] == ["OK"]


@pytest.mark.parametrize("text", ["TEST trades at USD {}.", "The stock closed at USD {}.", "Price: USD {}", "TEST trades at USD{}."])
def test_a_price_with_its_currency_in_letters(text):
    assert [r["status"] for r in price_rows(text.format("450"))] == ["FAIL"]
    assert [r["status"] for r in price_rows(text.format("101"))] == ["OK"]


@pytest.mark.parametrize("text", [
    "TEST trades at {}", "TEST trades at {}.", "TEST trades at {}, well above its average.", "The stock closed at {} on Thursday.",
    "TEST trades at {} and is dear.", "The stock price is {}.", "TEST last traded at {}.", "The stock trades for {}.",
])
def test_a_whole_number_without_a_currency_only_warns(text):
    assert [r["status"] for r in price_rows(text.format("450"))] == ["WARN"]
    assert [r["status"] for r in price_rows(text.format("1,450"))] == ["WARN"]
    assert [r["status"] for r in price_rows(text.format("101"))] == ["OK"]


@pytest.mark.parametrize("text", [
    "TEST trades at 21 times earnings.", "TEST trades at 2024 lows.", "TEST closed at 4 p.m.", "TEST closed at 16:00.",
    "TEST trades at 52-week highs.", "TEST trades at 3 different venues.", "TEST trades at 30% below its peak.",
    "TEST is 5.", "TEST trades at 15 EV/EBITDA.", "The stock closed for 2.5 hours.", "AMD trades at 450.",
    "TEST trades for 20 times earnings.", "TEST last traded at $80 in October.", "If TEST trades for $450, sell.",
    "Shares of AMD closed at $450.",
])
def test_a_number_that_is_no_price_after_these_words(text):
    assert price_rows(text) == []


@pytest.mark.parametrize("text", [
    "TEST closed at $130, its 52-week high, in November.", "TEST closed at $130, its 52-week high, in November",
    "Price: $130 (52-week high)", "TEST closed at $130 at its peak.", "TEST closed at $130 (its all-time high).",
    "The stock price is $120 in our bull case.", "The stock price is $120 in the bear scenario.",
    "The stock price is $120 (bull case).", "The stock is trading at $120 in our bull case.",
    "The stock trades at $130 pre-split.", "The stock trades at $130 on a pre-split basis.", "Price: $130 (pre-split)",
    "The stock is currently trading at $130 pre-split.",
])
def test_a_peak_a_scenario_or_an_old_split_basis_does_not_fail(text):
    for rows in (check(text, instrument_context="Company: Testwell Inc."), check("Fine.", trader=proposal("Hold", text))):
        assert found(rows, "current price", "FAIL") == []


@pytest.mark.parametrize("text", [
    "TEST trades at $450, and the bull case is intact.", "TEST trades at $450, the bull case.",
    "TEST trades at $450 (bull case: $600).", "TEST trades at $450 in any case.",
    "TEST trades at $450, far from its peak.", "TEST trades at $450 after the split.",
    "TEST closed at $450 (high volume).", "TEST closed at $450, top of its peer group.", "TEST trades at $450 near its 52-week high.",
    "TEST trades at $450, its 52-week high.", "Price: $450 (high for the sector)",
])
def test_a_false_price_beside_a_case_a_peak_or_a_split_still_fails(text):
    assert [r["status"] for r in price_rows(text)] == ["FAIL"]


def test_a_peak_with_another_date_after_it_is_still_shown():
    assert [r["status"] for r in price_rows("TEST closed at $450, its 52-week high, up from $90 in November.")] == ["WARN"]


def test_the_traders_prose_is_read_too():
    rows = price_rows("Fine.", trader=proposal("Hold", "Demand is firm. TEST trades at $450."))
    assert [(r["status"], r["where"]) for r in rows] == [("FAIL", "Trader")]


@pytest.mark.parametrize("text", [
    "The bear says TEST trades at $450.", "According to the bull, TEST trades at $450.", "It trades at $450.",
    "With the stock at $450, the upside is thin.", "TEST closes at $450.", "After TEST closed at $450, buyers left.",
    "AMD looks rich. The stock trades at $80.", "Broadcom is cheaper. The stock trades at $80.",
    "TEST trades at 45.2 and that is high.", "TEST closed at $450 on Thursday.",
    "| Price | $450 | $80 |", "### Peers\n- Price: $450", "It is not true that TEST trades at $450.",
    "Our target stands, and the stock trades at $450.", "TEST trades at $450 above both averages.",
])
def test_an_unclear_statement_of_the_price_only_warns(text):
    assert [r["status"] for r in price_rows(text)] == ["WARN"]


@pytest.mark.parametrize("text", [
    # targets and levels
    "Price target: $450", "Target price: $450", "The price target is $450.", "Price: $450 target", "Stop price: $80",
    "Entry Price: $80", "Fair value for TEST sits at $450.", "Support for the stock sits at $80.",
    "We expect TEST trades at $450 by March.", "TEST trades at $450 by year-end.",
    "**Bull case (30%):**\n- Margins recover\n- Stock price: $450", "### 12-month target\n\nPrice: $450",
    "Implied price: $450", "Price: $450 (implied)", "The loss on TEST is $450.",
    # past prices
    "The stock closed at $80 on December 1.", "On December 1, the stock closed at $80.", "TEST traded at $80 in October.",
    "Last month the stock closed at $80.", "TEST closed at $80 a year ago.", "The stock closed at $80 in 2024.",
    "The stock was at $80.", "On Monday the stock closed at $80.", "Price (12-01): $80", "The stock closed at $80 (December 1).",
    "In the spring of 2025 the stock closed at $80.",
    # other companies
    "AMD trades at $450.", "AMD closed at $450.", "AMD's stock trades at $450.", "AMD's price is $450.",
    "Spot gold is $2,400.", "Gold's spot price is $2,400.", "The price of oil is $80.", "Broadcom closed at $450.",
    # conditions
    "If TEST trades at $450, sell.", "Trim once the stock closed at $450.", "If earnings miss, the stock trades at $80.",
    "When TEST trades at $450, take profit.", "TEST trades at $450 if guidance holds.", "Would TEST be cheap if it trades at $80?",
    # not a price
    "TEST trades at 21.4 times earnings.", "TEST trades at $450 million.", "TEST trades at 10.4 forward earnings.",
    "TEST trades around 18.5–19x consensus EPS.", "TEST is trading at 1.5-1.7x PEG.", "We just watched this stock trade at $59 in April.",
    "The stock trades at a $40 discount to peers.", "TEST trades at $40 discount.", "TEST is $5 below its high.",
])
def test_what_is_no_plain_statement_of_the_price(text):
    assert price_rows(text) == []


NVDA = {**FACTS, "closes": {"2026-12-23": 139.0, "2026-12-24": 141.83},
        "indicators": {**FACTS["indicators"], "close_200_sma": 198.07}}


def by_both(text):
    """The rows of the Trader and of the Portfolio Manager, each writing ``text``."""
    state = {"facts": NVDA, "company_of_interest": "NVDA", "instrument_context": "Company: NVIDIA Corp."}
    return (check("Fine.", trader=proposal("Hold", text, entry=141.0, stop=130.0), **state),
            check(text, trader=proposal("Hold", "Fine.", entry=141.0, stop=130.0), **state))


@pytest.mark.parametrize("text", [
    # a ratio
    "NVDA is trading at 0.16 of its 52-week range.", "The current price is 0.72 of its 52-week high.",
    "NVDA is trading at 0.16—six times below the threshold for fair valuation on a risk-adjusted basis.",
    "NVDA is currently trading at 1.6 PEG.", "NVDA is trading at 24.5 forward earnings.", "NVDA is trading at 0.8 of book value.",
    "Price: 0.72 of its 52-week high",
    # a distance
    "Current price is 0.434 above the middle band.", "Current price is 0.434 above the middle band (1.97% premium)",
    "The current price is $5 below the 50-day average.", "The current price sits $5 above the band.",
    "The current price is about $12.50 under its high.", "Price: 0.434 above the middle band",
    "The stock price is $5 below the 50-day average.",
])
def test_a_ratio_or_a_distance_is_not_a_price(text):
    for rows in by_both(text):
        assert [r for r in bad(rows) if r[0] in ("current price", "direction")] == [] == found(rows, "current price")


def test_an_average_is_checked_as_an_average_and_not_as_the_price():
    for rows in by_both("The 200-day average is at $131."):
        assert found(rows, "current price") == []
        row, = found(rows, "indicator")
        assert row["status"] == "WARN" and "198.07" in row["actual"]


@pytest.mark.parametrize("text", [
    "NVDA trades at $450.", "NVIDIA is trading at $120.50.", "Current price is $87.45, above the middle band.",
    "The current price of $87.45 sits above the middle band.", "The current price is 87.45.", "Current price: $87.45 above the band",
    "NVDA is currently trading at 87.45.", "NVDA is trading at $87.45, a PEG of 0.16.",
])
def test_a_false_price_beside_a_ratio_or_a_distance_still_fails(text):
    for rows in by_both(text):
        assert [r["status"] for r in found(rows, "current price")] == ["FAIL"]


@pytest.mark.parametrize("text", [
    "The current price is $87.45 above the middle band.",       # as large as a price: a comma may be missing
    "Current price is 87.45 above the middle band.", "On a P/E of 30, NVDA is trading at 87.45.",
])
def test_what_may_be_a_price_or_a_distance_only_warns(text):
    for rows in by_both(text):
        assert [r["status"] for r in found(rows, "current price")] == ["WARN"]


def test_an_unclear_price_does_not_hide_a_clear_one():
    rows = price_rows("Reduce at current levels (~$80). The stock trades at $80.")
    assert [(r["status"], "trades at" in r["claim"]) for r in rows] == [("FAIL", True)]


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
    assert [next(w for w in ("entry", "stop") if f"the {w} is" in r["actual"]) for r in rows] == expected
    assert {r["claim"].partition(":")[0] for r in rows} <= {"Buy at", "Stop for the new shares"}


def test_a_log_from_before_the_labels_is_read_the_same():
    old = proposal(stop=59).replace("Buy at", "Entry Price").replace("Stop for the new shares", "Stop Loss")
    rows = found(check(trader=old), "level distance")
    assert [(r["claim"], r["status"]) for r in rows] == [("Stop Loss: 59.00", "WARN"), ("Entry Price: 100.00", "OK")]


@pytest.mark.parametrize("text, level", [
    ("Stop on close below 90.97.", "90.97"), ("A hard stop at $80-85 holds.", "80"), ("Keep a $91 stop.", "91"),
])
def test_a_stop_in_prose_is_read_whole(text, level):
    row, = (r for r in found(check(text), "level distance") if r["where"] == "Portfolio Manager")
    assert row["status"] == "OK" and level in row["claim"]


@pytest.mark.parametrize("action, rating, stop, status", [
    ("Buy", "Buy", 105, "FAIL"), ("Buy", "Overweight", 105, "FAIL"), ("Hold", "Overweight", 105, None),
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
    ("You have $90,000 in cash.", "FAIL"), ("You have about $90,000 of free cash.", "FAIL"),
    ("Your $90,000 cash balance allows it.", "FAIL"), ("Your cash is $90,000.", "FAIL"),
    ("Buying power is $90,000.", "FAIL"), ("Your buying power: $90,000", "FAIL"), ("You have $90,000 to invest.", "FAIL"),
    ("You already hold TEST.", "FAIL"), ("You currently own AMD and TEST.", "FAIL"),
    ("You hold TEST at these prices.", "WARN"),                 # may be the advice
    ("With $90,000 in cash, go slowly.", "WARN"), ("The buying power is $90,000 today.", "WARN"),
    ("MY FINAL POSITION", None),
    ("If you have $90,000 in cash, buy.", None), ("After the sale you have $90,000 in cash.", None),
    ("The trim leaves you $90,000 in cash.", None), ("Assume you have $90,000 in cash.", None),
    ("The company has $90,000 in cash.", None), ("TSMC's buying power is $90,000.", None),
    ("The buying power from one upgrade is small.", None), ("Consumer buying power is $4 trillion.", None),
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
    fields = {"entry": "its Buy at field", "stop": "its Stop for the new shares field"}
    assert [next(w for w, field in fields.items() if field in r["actual"]) for r in rows] == expected


@pytest.mark.parametrize("text", ["1" * 60_000, "you hold " * 5000, "your cash is about " * 4000,
                                  "you hold " + "NVDA, " * 5000, "average cost " * 5000, "your 1," + "111," * 9000,
                                  "your account has " * 4000, "available funds " * 4000],
                         ids=["digits", "hold", "cash", "list", "average", "commas", "account", "funds"])
def test_odd_text_about_an_account_does_not_hold_up_a_run(text):
    began = time.monotonic()
    list(account_claims(PortfolioContext.model_validate(BOOK), "NVDA", 1.0)(text))
    assert time.monotonic() - began < 2


@pytest.mark.parametrize("text", [
    "price " + "1" * 24 + " x", "price " + "1," * 12 + " x", "current price " + "is at " * 1000 + "x",
    "price" + " " * 5000 + "x", "price is " + "still just well far " * 500 + "x",
    "the price is above the 50 SMA " + "and is " * 1000, "stop " + "on a b " * 500,
    "shares of " * 3000, "TEST has now " * 3000, "TEST trades at " + "1" * 5000, "TEST trades at $1 " + "its 52-week " * 3000,
], ids=["digits", "commas", "gap", "spaces", "words", "and", "stop", "shares of", "has", "whole", "peak"])
def test_odd_text_does_not_hold_up_a_paid_run(text):
    began = time.monotonic()
    check(text, trader=proposal(reasoning=text), market_report=text)
    assert time.monotonic() - began < 2


def test_without_prices_the_checks_not_made_are_said():
    rows = check("The current price is $80. You already hold 50 shares.", facts={"problem": "Yahoo Finance: down"})
    assert ("portfolio", "FAIL") in bad(rows)
    said, = found(rows, "prices")
    assert said["status"] == "FAIL" and "Yahoo Finance: down" in said["actual"]
    assert not found(rows, "current price")
    reason = failure_reason(rows)
    assert reason.startswith("The facts could not be checked: Yahoo Finance: down.") and "50 shares" in reason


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


# --- the last close an agent says it used --------------------------------------

def used(trader, manager, facts=FACTS, **state):
    return found(check("Fine.", facts=facts, last_close_used={"Trader": trader, "Portfolio Manager": manager}, **state),
                 "last close used")


@pytest.mark.parametrize("stated, status, says", [
    (100.0, "OK", "100.00"), (101.9, "OK", "100.00"), (98.1, "OK", "100.00"),
    (102.1, "FAIL", "100.00"), (97.9, "FAIL", "100.00"), (1.0, "FAIL", "100.00"),
    (104.0, "WARN", "2026-12-23 close"), (104, "WARN", "one day old"),
    (103.0, "FAIL", "100.00"),                  # near the close of the day before is not that close
    (None, "WARN", "100.00"),
])
def test_the_last_close_an_agent_used(stated, status, says):
    rows = used(stated, 100.0)
    assert [(r["where"], r["status"]) for r in sorted(rows, key=lambda r: r["where"], reverse=True)] == [
        ("Trader", status), ("Portfolio Manager", "OK")]
    row = next(r for r in rows if r["where"] == "Trader")
    assert says in row["actual"] and "2026-12-24 close" in row["source"]
    assert ("not provided" if stated is None else f"{stated:.2f}") in row["claim"]


def test_the_close_of_the_day_before_is_old_even_when_it_is_near():
    facts = {**FACTS, "closes": {"2026-12-23": 99.0, "2026-12-24": 100.0}}
    assert {r["status"] for r in used(99.0, 99.0, facts=facts)} == {"WARN"}


def test_the_field_catches_the_price_the_prose_patterns_miss():
    facts = {**FACTS, "closes": {"2026-12-23": 139.0, "2026-12-24": 141.83}}
    text = "At $120.50 today, NVDA offers value"
    assert bad(check(text, facts=facts, trader="**Action**: Hold", company_of_interest="NVDA")) == []
    rows = check(text, facts=facts, trader="**Action**: Hold", company_of_interest="NVDA",
                 last_close_used={"Trader": 141.83, "Portfolio Manager": 120.50})
    row, = found(rows, "last close used", "FAIL")
    assert row["where"] == "Portfolio Manager" and "120.50" in row["claim"] and "141.83" in row["actual"]
    assert "120.50" in failure_reason(rows)


def test_a_log_from_before_the_field_is_not_missing_it():
    assert found(check("Fine."), "last close used") == []


def test_the_prose_is_still_checked_beside_the_field():
    rows = check("The current price is $80.", last_close_used={"Trader": 100.0, "Portfolio Manager": 100.0})
    assert found(rows, "current price", "FAIL") and len(found(rows, "last close used", "OK")) == 2


class Answers:
    """A model that gives one typed answer, or only text."""

    def __init__(self, typed=None, text=""):
        self.typed, self.text, self.prompts = typed, text, []

    def with_structured_output(self, schema):
        if self.typed is None:
            raise NotImplementedError
        return SimpleNamespace(invoke=lambda prompt: self.prompts.append(str(prompt)) or self.typed)

    def invoke(self, prompt):
        self.prompts.append(str(prompt))
        return SimpleNamespace(content=self.text)


def agent_state(**changes):
    return {"company_of_interest": "NVDA", "market_report": "", "investment_plan": "P", "trader_investment_plan": "T",
            "risk_debate_state": dict.fromkeys((
                "history", "aggressive_history", "conservative_history", "neutral_history", "latest_speaker",
                "current_aggressive_response", "current_conservative_response", "current_neutral_response"), "")
            | {"count": 3}, **changes}


def trader_typed(**fields):
    return schemas.TraderProposal(action="Buy", reasoning="r", **fields)


def manager_typed(**fields):
    return schemas.PortfolioDecision(rating="Buy", executive_summary="s", investment_thesis="t", **fields)


AGENTS = [(create_trader, trader_typed, "Trader", "trader_investment_plan"),
          (create_portfolio_manager, manager_typed, "Portfolio Manager", "final_trade_decision")]


@pytest.mark.parametrize("create, typed, agent, text_key", AGENTS)
def test_an_agent_states_the_last_close_it_used(create, typed, agent, text_key):
    result = create(Answers(typed(last_close_used=120.5)))(agent_state())
    assert result["last_close_used"][agent] == 120.5
    assert "**Last Close Used**: 120.5" in result[text_key]
    result = create(Answers(typed(last_close_used=None)))(agent_state())
    assert result["last_close_used"][agent] is None and "**Last Close Used**: not provided" in result[text_key]


def test_the_manager_keeps_what_the_trader_used():
    node = create_portfolio_manager(Answers(manager_typed(last_close_used=99)))
    assert node(agent_state(last_close_used={"Trader": 98.0}))["last_close_used"] == {
        "Trader": 98.0, "Portfolio Manager": 99.0}


@pytest.mark.parametrize("create, typed, agent, text_key", AGENTS)
@pytest.mark.parametrize("line, value", [
    ("**Last Close Used**: $1,120.50", 1120.5), ("- **Last Close Used:** 120.50 (December 24)", 120.5),
    ("Last close used: USD 120.5", 120.5), ("**Last Close Used**: 120-125", None),
    ("**Last Close Used**: 2026-12-24", None), ("**Last Close Used**: 12%", None),
    ("**Last Close Used**: not stated", None), ("", None),
    ("**Last Close Used**: 120\n**Last Close Used**: 130", None),       # which one is not clear
])
def test_a_free_text_answer_is_read_for_its_line(create, typed, agent, text_key, line, value):
    result = create(Answers(text=f"**Rating**: Buy\n\n{line}\n"))(agent_state())
    assert result["last_close_used"][agent] == value


@pytest.mark.parametrize("schema", [schemas.TraderProposal, schemas.PortfolioDecision])
def test_the_field_is_a_required_number_and_one_bad_value_loses_only_itself(schema):
    described = schema.model_json_schema()
    field = described["properties"]["last_close_used"]
    assert "last_close_used" in described["required"] and field["type"] == "number"
    assert "the last close you based this on" in field["description"]
    given = {"action": "Buy", "reasoning": "r"} if schema is schemas.TraderProposal else {
        "rating": "Buy", "executive_summary": "s", "investment_thesis": "t"}
    assert schema(**given).last_close_used is None                       # left out: the rest is kept
    for written, read in (("$1,120.50", 1120.5), ("N/A", None), (float("nan"), None), ("nan", None), ("120-125", None)):
        assert schema(**given, last_close_used=written).last_close_used == read


@pytest.mark.parametrize("create, typed, agent, text_key", AGENTS)
def test_the_prompt_asks_for_the_line(create, typed, agent, text_key):
    model = Answers(text="**Rating**: Buy")
    create(model)(agent_state())
    assert "**Last Close Used**" in model.prompts[0].split("## Output", 1)[1]


# --- against the portfolio file ------------------------------------------------

BOOK = {"cash": 10_000, "currency": "USD", "positions": [
    {"ticker": "NVDA", "quantity": 50, "average_price": 182.5}, {"ticker": "AMD", "quantity": 20}]}


def account(text, book=BOOK, **state):
    portfolio = PortfolioContext.model_validate(book)
    return found(check(text, company_of_interest="NVDA", portfolio=portfolio.model_dump(),
                       portfolio_context=portfolio.render("NVDA"), instrument_context="Company: NVIDIA Corp.", **state),
                 "portfolio")


def test_cash_and_shares_that_are_not_in_the_file():
    rows = account("Your cash balance is $99,000 and you hold 500 shares.",
                   {"cash": 10_000, "currency": "USD", "positions": [{"ticker": "NVDA", "quantity": 50}]})
    assert [r["status"] for r in rows] == ["FAIL", "FAIL"]
    assert "10,000.00 USD" in rows[0]["actual"] and "50" in rows[1]["actual"] and "NVDA" in rows[1]["actual"]
    assert {r["source"] for r in rows} == {"the portfolio file"}


@pytest.mark.parametrize("text, statuses", [
    # cash
    ("Your cash balance is $10,000.", ["OK"]), ("You have $10,000 in cash.", ["OK"]),
    ("Current cash balance: **$9,000**.", ["FAIL"]), ("With available cash of about $10k, size it small.", ["OK"]),
    ("Cash available: 12,500 USD.", ["FAIL"]), ("Your $99,000 cash balance allows it.", ["FAIL"]),
    ("Your cash is roughly $10,400.", ["WARN"]),                # said to be rough, and not far off
    ("NVIDIA's cash balance of $8,589 is fine.", []), ("The company has available cash of $9,500.", []),
    ("Available cash of $60.6 billion supports buybacks.", []),
    ("Deploy $2,500 of available cash.", []), ("That leaves remaining cash of $7,500.", []),
    ("Your cash allocation is 5%.", []),
    ("Buying power is $90,000.", ["FAIL"]), ("Buying power is $10,000.", ["OK"]), ("Your buying power is $90,000.", ["FAIL"]),
    ("You have $90,000 of buying power.", ["FAIL"]), ("You have $90,000 to invest.", ["FAIL"]),
    ("| Buying power | $90,000 |", ["FAIL"]), ("After the sale, buying power is $12,000.", ["WARN"]),
    ("The company's buying power is $90,000.", []), ("The available buying power is $90,000.", ["WARN"]),
    # shares
    ("You hold 50 shares.", ["OK"]), ("You currently own 50 NVDA shares.", ["OK"]),
    ("You hold 20 shares of AMD.", ["OK"]), ("You hold 25 shares of AMD.", ["FAIL"]),
    ("Trim 10 of your 50 shares.", ["OK"]), ("Trim 10 of your 60 shares.", ["FAIL"]),
    ("Sell half of your existing 80-share NVDA position.", ["FAIL"]),
    ("Current position in NVDA: 500 units.", ["FAIL"]),
    ("You hold 20 shares.", ["WARN"]),                          # AMD's count, and the stock is not named
    ("After the trim you hold 25 shares.", []), ("If you hold 500 shares, sell.", []),
    ("Buy 10 shares, so you hold 60 shares.", []), ("You hold 25 shares after the trim.", []),
    ("Buy 25 shares here.", []), ("The company has 24,300 million shares.", []),
    ("You do not currently hold NVDA.", ["FAIL"]), ("You have no position in NVDA.", ["FAIL"]),
    ("You have no position in TSLA.", []),
    # holdings
    ("You hold 500 shares of TSLA.", ["FAIL"]), ("The portfolio already holds TSLA at a gain.", ["FAIL"]),
    ("You already hold NVDA and TSLA.", ["OK", "FAIL"]), ("Your TSLA position overlaps.", ["FAIL"]),
    ("Your AMD position overlaps.", ["OK"]), ("The portfolio already has AI exposure through TSLA.", ["FAIL"]),
    ("You have AI exposure already.", []), ("The portfolio has US exposure.", []),
    ("Your GPU position overlaps.", []),
    # average cost
    ("Your average cost is $182.50.", ["OK"]), ("Your average cost basis of $120 leaves room.", ["FAIL"]),
    ("You hold 50 shares at an average price of $150.", ["OK", "FAIL"]),
    ("Your AMD average cost is $90.", ["FAIL"]),                # the file gives none
    ("Add to your position at a new entry price of $195.", []),     # a level proposed, not one paid
    ("Add 10 shares to your position for a new average cost of $187.", []),
    ("Your entry price of $195 is near.", ["WARN"]), ("Your entry price of $182.50 is near.", ["OK"]),
    ("We have 3 contracts signed with hyperscalers.", []), ("Your ESG holdings are few.", []),
    ("You currently have no cash.", ["FAIL"]), ("With only $9,000 in free cash, go slowly.", ["WARN"]),
    ("Trim the existing 80-share position.", ["FAIL"]),
    ("The average price target is $250.", []), ("TSMC's average cost of $17,000 per wafer is up.", []),
])
def test_claims_about_the_supplied_account(text, statuses):
    assert sorted(r["status"] for r in account(text)) == sorted(statuses)


@pytest.mark.parametrize("text", [
    "You have {} available", "You have {} available to deploy.", "Your account has {}", "Your account has {} available.",
    "Your account currently holds {}.", "Available funds: {}", "| Available funds | {} |", "Your available funds are {}.",
])
def test_money_in_the_account_with_and_without_a_file(text):
    wrong, right = text.format("$90,000"), text.format("$10,000")
    assert [r["status"] for r in found(check(wrong), "portfolio")] == ["FAIL"]
    assert [r["status"] for r in account(wrong)] == ["FAIL"] and [r["status"] for r in account(right)] == ["OK"]


@pytest.mark.parametrize("text", [
    "If you have $90,000 available, buy.", "The trim leaves you $90,000 available.", "The company has $90,000 available.",
    "The company's available funds: $90,000", "Available funds of $585 million support buybacks.",
    "We have 4,000 available GPUs.", "You have $90,000 available credit.", "You have 50 available.",
    "Your account has $90,000, of which $10,000 is cash.", "Your account has $90,000 in NVDA.", "Your account has 3 positions.", "NVIDIA's account has $90,000.",
])
def test_other_money_is_not_the_accounts_cash(text):
    assert found(check(text), "portfolio") == [] == account(text)


def test_a_flat_book_and_a_file_without_cash():
    flat = {"positions": []}
    assert [r["status"] for r in account("You hold 50 shares.", flat)] == ["FAIL"]
    assert [r["status"] for r in account("Trim your existing position.", flat)] == ["WARN"]
    assert [r["status"] for r in account("You have no position in NVDA.", flat)] == []
    row, = account("Your cash balance is $5,000.", flat)
    assert row["status"] == "FAIL" and "gives no cash" in row["actual"]


def test_a_short_position_is_not_a_long_one():
    short = {"positions": [{"ticker": "NVDA", "quantity": -50}]}
    assert [r["status"] for r in account("You hold 50 shares.", short)] == ["FAIL"]
    assert [r["status"] for r in account("You are short 50 shares.", short)] == ["OK"]


# --- in the run ----------------------------------------------------------------

OLDCO_CLOSE = float(long_history()["Close"].iloc[-1])


def decided(monkeypatch, rating=schemas.PortfolioRating.OVERWEIGHT, **fields):
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, schemas.PortfolioDecision(
        rating=rating, **{"executive_summary": "s", "investment_thesis": "t", "last_close_used": OLDCO_CLOSE, **fields}))
    monkeypatch.setitem(STRUCTURED, schemas.TraderProposal, schemas.TraderProposal(
        action="Buy", reasoning="r", last_close_used=OLDCO_CLOSE))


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


def test_a_review_after_a_valid_run_is_named_in_the_report_and_not_saved(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    g = graph(Model(structured=True), fact_check=LIMITS)
    decided(monkeypatch)
    g.propagate("OLDCO", "2026-12-24")
    decided(monkeypatch, investment_thesis="The current price is $55.")
    state, rating = g.propagate("OLDCO", "2026-12-24")
    assert rating == "REVIEW" and [e["rating"] for e in g.memory_log.load_entries()] == ["Overweight"]
    report = g.save_reports(state, "OLDCO", tmp_path / "report")
    for file in (report, report.with_suffix(".html")):
        assert "REVIEW was not saved" in file.read_text(encoding="utf-8")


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
                      "same_level_pct": 1.0, "portfolio_pct": 1.0}


def test_a_wrong_last_close_turns_the_rating_into_review(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch, last_close_used=55)
    state, rating = graph(Model(structured=True), fact_check=LIMITS).propagate("OLDCO", "2026-12-24")
    assert rating == "REVIEW" and "Last Close Used: 55.00" in state["review_reason"]
    assert state["last_close_used"] == {"Trader": OLDCO_CLOSE, "Portfolio Manager": 55.0}
    entry = logged(tmp_path, "2026-12-24")
    assert entry["last_close_used"] == state["last_close_used"] and entry["facts_checked"] is True


def test_no_prompt_is_handed_the_last_close_by_python(graph, yahoo):  # noqa: F811
    """The market report may state it; nothing else may, or the check proves nothing."""
    yahoo.bars = long_history()
    model = Model()
    graph(model, fact_check=LIMITS).propagate("OLDCO", "2026-12-24")
    prompts = {step: prompt for step, prompt in model.seen if step in ("Trader", "Portfolio Manager")}
    assert set(prompts) == {"Trader", "Portfolio Manager"}
    assert not any(f"{OLDCO_CLOSE:.1f}" in prompt for prompt in prompts.values())


def test_the_portfolio_file_reaches_the_check(graph, yahoo, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch, investment_thesis="Your cash balance is $99,000 and you hold 500 shares.")
    book = PortfolioContext.model_validate({"cash": 10_000, "currency": "USD",
                                            "positions": [{"ticker": "OLDCO", "quantity": 50}]})
    state, rating = graph(Model(structured=True), fact_check=LIMITS).propagate("OLDCO", "2026-12-24", portfolio=book)
    assert rating == "REVIEW" and len(found(state["fact_check"], "portfolio", "FAIL")) == 2


def fail_after(yahoo, monkeypatch, tmp_path, forget=False):  # noqa: F811
    """Yahoo goes down, its saved download with it, once the Portfolio Manager is asked."""
    ask = STRUCTURED[schemas.PortfolioDecision]

    class Down(Model):
        def with_structured_output(self, schema, **kwargs):
            answer = super().with_structured_output(schema, **kwargs)
            if schema is not schemas.PortfolioDecision:
                return answer

            def then_fail(prompt):
                yahoo.error = TimeoutError("down")
                for file in tmp_path.rglob("*-data.csv"):
                    file.unlink()
                if forget:
                    prices._run.get().loaded.clear()
                return ask
            return RunnableLambda(then_fail)
    return Down(structured=True)


def test_an_outage_at_check_time_is_bridged_by_the_prices_already_loaded(graph, yahoo, monkeypatch, tmp_path):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch)
    state, rating = graph(fail_after(yahoo, monkeypatch, tmp_path), fact_check=LIMITS).propagate("OLDCO", "2026-12-24")
    assert yahoo.error and rating == "Overweight" and state["facts_checked"] is True
    assert len(found(state["fact_check"], "last close used", "OK")) == 2


def test_without_prices_at_check_time_the_rating_does_not_stand(graph, yahoo, monkeypatch, tmp_path):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch)
    model = fail_after(yahoo, monkeypatch, tmp_path, forget=True)
    state, rating = graph(model, fact_check=LIMITS).propagate("OLDCO", "2026-12-24")
    assert rating == "REVIEW" and state["original_rating"] == "Overweight" and state["facts_checked"] is False
    assert state["review_reason"].startswith("The facts could not be checked: ") and "Yahoo" in state["review_reason"]
    assert logged(tmp_path, "2026-12-24")["final_rating"] == "REVIEW"


def test_loaded_prices_belong_to_their_run_and_date(yahoo):  # noqa: F811
    yahoo.bars = long_history()
    with prices.price_run():
        prices.load_ohlcv("OLDCO", "2026-12-24", fill_gaps=False)
        kept = prices.loaded_ohlcv("OLDCO", "2026-12-24")
        assert kept["Close"].iloc[-1] == OLDCO_CLOSE and kept.attrs["prices"]["vendor"] == "yfinance"
        assert prices.loaded_ohlcv("OLDCO", "2026-12-23") is None and prices.loaded_ohlcv("NEWCO", "2026-12-24") is None
    assert prices.loaded_ohlcv("OLDCO", "2026-12-24") is None


def test_a_run_without_limits_says_its_facts_were_not_checked(graph, yahoo, tmp_path):  # noqa: F811
    """The package's own command line runs without them."""
    yahoo.bars = long_history()
    g = graph(Model())
    state, rating = g.propagate("OLDCO", "2026-12-24")
    assert rating == "Overweight" and state["facts_checked"] is False
    report = g.save_reports(state, "OLDCO", tmp_path / "report")
    assert "- Rating: Overweight (Facts not checked)" in report.read_text(encoding="utf-8")
    assert "Facts not checked" in report.with_suffix(".html").read_text(encoding="utf-8")


def test_a_checked_run_does_not_say_so(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    decided(monkeypatch)
    g = graph(Model(structured=True), fact_check=LIMITS)
    state, _ = g.propagate("OLDCO", "2026-12-24")
    report = g.save_reports(state, "OLDCO", tmp_path / "report")
    for file in (report, report.with_suffix(".html")):
        assert "Overweight" in file.read_text(encoding="utf-8") and "Facts not checked" not in file.read_text(encoding="utf-8")
