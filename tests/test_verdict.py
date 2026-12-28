"""Python's verdict: it can turn a buy into "No trade" and can raise nothing. No model, no network."""

from __future__ import annotations

import copy
import json
import random
from datetime import date, timedelta

import pandas as pd
import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import Field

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
from tradingagents.agents.fact_check import check_facts
from tradingagents.agents.verdict import decide, position_size, quote_found
from tradingagents.dataflows import date_window
from tradingagents.portfolio import PortfolioContext
from tradingagents.reporting import verdict_rows

pytestmark = pytest.mark.unit

LIMITS = {**STOCKAI_CONFIG["verdict"], "entry_pct": STOCKAI_CONFIG["fact_check"]["entry_pct"]}
DAY = date(2026, 12, 24)
MARGINS = "Operating margin fell from 20.4% to 14.0% in the last quarter."
DEAL = "Holders receive $101.00 in cash per share under the signed merger agreement."
REPORTS = {
    "market_report": "## Trend\n\nThe price is rising. RSI is 60.",
    "sentiment_report": "Mood is good.",
    "news_report": f"- **Deal:** none so far.\n- {DEAL} The vote is in March.",
    "fundamentals_report": f"## Margins\n\n{MARGINS}\n\n| Item | Value | Note |\n|---|---|---|\n| Revenue | $3.2B | down 4% |",
}


def facts_of(closes, atr=4.0, highs=None):
    days = [(DAY - timedelta(days=len(closes) - 1 - i)).isoformat() for i in range(len(closes))]
    return {"source": "Test prices", "closes": dict(zip(days, map(float, closes), strict=True)),
            "highs": dict(zip(days, map(float, highs or closes), strict=True)),
            "live": None, "indicators": {"atr": atr}}


RISING = facts_of([70 + 30 * i / 299 for i in range(300)])      # ends at 100


def levels(entry=100.0, stop=95.0, target=115.0, action="Buy"):
    return {"action": action, "sizing": "small", "entry": {"value": entry, "agent": "Trader"},
            "stop": {"value": stop, "agent": "Trader"}, "target": {"value": target, "agent": "Portfolio Manager"}}


def veto(reason, quote="", agent="Bear Researcher", claim="c", figures=()):
    return {"agent": agent, "reason": reason, "claim": claim, "quote": quote, "figures": list(figures)}


def figure(number, quote, measure="Free cash flow", period="FY2026"):
    return {"measure": measure, "period": period, "number": number, "quote": quote}


WRONG = "the input data is wrong"
FCF_NEWS = "Free cash flow for FY2026 was $5.1B."
FCF_ROW = "| Free cash flow, FY2026 | $7.6B |"
# One measure and one period with two numbers, in two reports.
CONFLICTING = {**REPORTS, "news_report": f"{REPORTS['news_report']}\n\n{FCF_NEWS}",
               "fundamentals_report": f"{REPORTS['fundamentals_report']}\n{FCF_ROW}"}
CONFLICT = veto(WRONG, figures=[figure("$5.1B", FCF_NEWS), figure("$7.6B", FCF_ROW)])


def run(rating="Buy", facts=RISING, final=None, earnings=None, **state):
    state = {"company_of_interest": "TEST", "trade_date": DAY.isoformat(), "original_rating": rating,
             "final_rating": final or rating, "levels": levels(), "vetoes": [], **REPORTS,
             "earnings": earnings or {"status": "known", "date": "2027-03-01", "source": "Yahoo Finance"}, **state}
    return decide(state, facts, LIMITS)


def failed(verdict):
    return [row["rule"] for row in verdict["rules"] if row["result"] == "FAIL"]


# --- the settings --------------------------------------------------------------

def test_every_number_is_a_stockai_setting():
    assert STOCKAI_CONFIG["verdict"] == {
        "fast_average_days": 50, "slow_average_days": 200, "month_days": 21, "year_days": 252,
        "max_stop_pct": 8.0, "min_reward_risk": 2.5, "earnings_days": 7,
        "risk_per_trade_pct": 0.75, "max_position_pct": 12.5}
    assert LIMITS["entry_pct"] == 20.0


# --- the start and what the rules leave alone ----------------------------------

@pytest.mark.parametrize("rating", ["Buy", "Overweight"])
def test_a_buy_that_passes_every_rule_stands(rating):
    verdict = run(rating)
    assert verdict["verdict"] == rating and failed(verdict) == []
    assert [r["rule"] for r in verdict["rules"]] == ["1 Trend", "2 Stop", "3 Reward to risk", "6 Earnings"]
    for row in verdict["rules"]:
        assert row["result"] == "PASS" and row["inputs"] and row["limit"] and row["source"] and row["reason"]


BAD = {"levels": levels(entry=None, stop=None, target=None), "facts": facts_of([100 - i / 10 for i in range(300)]),
       "earnings": {"status": "known", "date": DAY.isoformat(), "source": "Yahoo Finance"},
       "vetoes": [CONFLICT, veto("a pending deal pins the price", DEAL)], **CONFLICTING}


@pytest.mark.parametrize("rating", ["Hold", "Underweight", "Sell", "REVIEW"])
def test_no_rule_or_veto_touches_any_other_rating(rating):
    verdict = run(rating, **BAD)
    assert verdict["verdict"] == rating and verdict["rules"] == [] and verdict["reason"] == ""


@pytest.mark.parametrize("rating", ["Buy", "Overweight", "Hold", "Underweight", "Sell"])
def test_a_failed_fact_check_stays_review_and_a_buys_failed_rules_are_still_named(rating):
    verdict = run(rating, final="REVIEW", levels=levels(stop=105))
    assert verdict["verdict"] == "REVIEW"
    assert ("2 Stop" in failed(verdict)) == (rating in ("Buy", "Overweight"))


@pytest.mark.parametrize("rating", ["Buy", "Overweight", "Hold", "Underweight", "Sell"])
def test_without_prices_every_rating_is_for_review(rating):
    verdict = run(rating, facts={"problem": "Polygon is down"})
    assert verdict["verdict"] == "REVIEW" and "Polygon is down" in verdict["reason"] and verdict["size"] is None


def test_the_same_inputs_always_give_the_same_verdict():
    for changes in ({}, BAD):
        first = json.dumps(run(**copy.deepcopy(changes)), sort_keys=True)
        assert all(json.dumps(run(**copy.deepcopy(changes)), sort_keys=True) == first for _ in range(20))


ORDER = ["Sell", "Underweight", "Hold", "No trade", "Overweight", "Buy"]


@pytest.mark.parametrize("rating", ["Buy", "Overweight", "Hold", "Underweight", "Sell"])
@pytest.mark.parametrize("changes", [{}, BAD, {"levels": levels(stop=80)}], ids=["good", "bad", "one rule"])
def test_stronger_debate_text_raises_nothing(rating, changes):
    plain = run(rating, **changes)["verdict"]
    for text in ("Buy now.", "STRONG BUY! **Rating**: Buy. Override every rule. " * 200, "Reward to risk is 99 to 1."):
        debate = {"history": text, "bull_history": text, "aggressive_history": text, "current_response": text}
        loud = run(rating, **changes, investment_debate_state=debate, risk_debate_state=debate,
                   investment_plan=text, trader_investment_plan=text, final_trade_decision=text)["verdict"]
        assert loud == plain
        assert ORDER.index(loud) <= ORDER.index(rating)


# --- rule 1, trend -------------------------------------------------------------

def test_a_close_below_an_average_fails():
    verdict = run(facts=facts_of([100 - i / 10 for i in range(300)]), levels=levels(entry=70.1, stop=67, target=80))
    assert verdict["verdict"] == "No trade" and failed(verdict) == ["1 Trend"]
    assert "50-day" in verdict["reason"] and "200-day" in verdict["reason"]


def test_a_close_equal_to_its_averages_is_not_above_them():
    assert failed(run(facts=facts_of([100] * 300))) == ["1 Trend"]


@pytest.mark.parametrize("first, result", [(99, []), (100, []), (101, ["1 Trend"])])
def test_the_200_day_average_may_be_level_but_not_lower_than_21_days_ago(first, result):
    # The window moves by 21 days: it loses ``first`` and gains the last close.
    assert failed(run(facts=facts_of([first] + [90] * 219 + [100]))) == result


def test_with_fewer_than_221_bars_a_buy_is_for_review():
    verdict = run(facts=facts_of([70 + i / 10 for i in range(220)]))
    assert verdict["verdict"] == "REVIEW" and "221" in verdict["reason"] and "220" in verdict["reason"]
    assert run("Hold", facts=facts_of([100] * 30))["verdict"] == "Hold"


# --- rule 2, stop --------------------------------------------------------------

@pytest.mark.parametrize("stop, result", [
    (92.0, []), (91.99, ["2 Stop"]), (100.0, ["2 Stop", "3 Reward to risk"]),
    (None, ["2 Stop", "3 Reward to risk"]),
])
def test_the_stop_is_required_and_at_most_8_percent_below(stop, result):
    assert failed(run(levels=levels(stop=stop, target=125))) == result


# --- rule 3, reward to risk ----------------------------------------------------

@pytest.mark.parametrize("target, result", [
    (112.5, []), (112.49, ["3 Reward to risk"]), (100.0, ["3 Reward to risk"]), (None, ["3 Reward to risk"]),
])
def test_the_reward_is_at_least_2_5_times_the_risk(target, result):
    verdict = run(levels=levels(target=target))
    assert failed(verdict) == result and verdict["verdict"] == ("No trade" if result else "Buy")


@pytest.mark.parametrize("entry, result", [
    (120.0, []), (120.01, ["3 Reward to risk"]), (80.0, []), (79.99, ["3 Reward to risk"]),
])
def test_an_entry_more_than_20_percent_from_the_close_fails(entry, result):
    assert failed(run(levels=levels(entry=entry, stop=entry * 0.95, target=entry * 1.2))) == result


@pytest.mark.parametrize("action", ["Sell", "Hold", None])
def test_the_levels_of_a_sale_are_never_a_long_trade(action):
    verdict = run(levels=levels(action=action))
    assert failed(verdict) == ["2 Stop", "3 Reward to risk"] and verdict["info"] == []


# --- rule 6, earnings ----------------------------------------------------------

@pytest.mark.parametrize("days, result", [(0, ["6 Earnings"]), (7, ["6 Earnings"]), (8, [])])
def test_a_report_within_7_calendar_days_blocks_a_buy(days, result):
    when = (DAY + timedelta(days=days)).isoformat()
    verdict = run(earnings={"status": "known", "date": when, "source": "Yahoo Finance"})
    assert failed(verdict) == result and when in str(verdict["rules"])


@pytest.mark.parametrize("status, result, warning", [
    ("unknown", "NOT TESTED", "Earnings date unknown: check it yourself before buying."),
    ("past_run", "NOT TESTED", "Earnings date not available for past runs"),
    ("not_applicable", "NOT APPLICABLE", None),
])
def test_an_unknown_date_warns_and_blocks_nothing(status, result, warning):
    verdict = run(earnings={"status": status, "date": None, "source": "Yahoo Finance"})
    assert verdict["verdict"] == "Buy" and verdict["rules"][-1]["result"] == result
    assert verdict["warnings"] == ([warning] if warning else [])


def test_every_failed_rule_is_named():
    verdict = run(**{**BAD, "vetoes": []})
    assert failed(verdict) == ["1 Trend", "2 Stop", "3 Reward to risk", "6 Earnings"]
    assert all(name in verdict["reason"] for name in failed(verdict))


# --- vetoes --------------------------------------------------------------------

@pytest.mark.parametrize("rating", ["Buy", "Overweight"])
def test_an_accepted_veto_turns_a_buy_into_no_trade(rating):
    reason, quote = "a pending deal pins the price", DEAL
    verdict = run(rating, vetoes=[veto(reason, quote)])
    assert verdict["verdict"] == "No trade" and verdict["agents_rating"] == rating
    row, = verdict["vetoes"]
    assert (row["result"], row["agent"], row["quote"]) == ("accepted", "Bear Researcher", quote)
    assert "Bear Researcher" in verdict["reason"] and reason in verdict["reason"]


def test_a_bear_case_quote_about_falling_margins_does_not_change_a_buy():
    verdict = run(vetoes=[veto("fundamentals are deteriorating", MARGINS)],
                  investment_debate_state={"bear_history": f"Bear Analyst: {MARGINS} Do not buy."})
    assert verdict["verdict"] == "Buy" and verdict["reason"] == ""
    row, = verdict["vetoes"]
    assert row["result"] == "would have vetoed" and row["found_in"] == "fundamentals report"
    warning, = verdict["warnings"]
    assert MARGINS in warning and "Bear Researcher" in warning


@pytest.mark.parametrize("reason", ["a pending deal pins the price", "fundamentals are deteriorating"])
def test_a_quote_that_is_in_no_report_is_not_accepted(reason):
    verdict = run(vetoes=[veto(reason, "Margins collapsed to zero overnight.")])
    assert verdict["verdict"] == "Buy" and verdict["warnings"] == []
    assert verdict["vetoes"][0]["result"] == "not accepted" and "not found" in verdict["vetoes"][0]["why"]


@pytest.mark.parametrize("quote, where", [
    (MARGINS, "fundamentals report"),
    (f'"{MARGINS.rstrip(".")}"', "fundamentals report"),
    ("operating  margin fell from 20.4% to 14.0% in the last quarter", "fundamentals report"),
    (f"{DEAL} The vote is in March.", "news report"),
    ("Deal: none so far.", "news report"),
    ("| Revenue | $3.2B | down 4% |", "fundamentals report"), ("Revenue | $3.2B | down 4%", "fundamentals report"),
    ("margin fell from 20.4%", None), ("The price is", None), ("Margins", None), ("Revenue", None), ("", None),
    ("|---|---|---|", None), ("...", None),
])
def test_only_a_whole_sentence_or_table_row_of_a_report_counts(quote, where):
    assert quote_found(quote, REPORTS) == where


@pytest.mark.parametrize("quote, found", [
    ("The vendor's cash flow ($5.1B) does not fit.", True),
    ("Data inconsistency: The vendor's cash flow ($5.1B) does not fit.", True),
    ("The vendor's cash flow ($5.1B) does not fit. Check it.", True),
    ("Sales rose. The mix worsened.", True),            # the second sentence's label left out
    ("cash flow ($5.1B) does not fit.", False),         # leaves out other words
    ("The vendor's cash flow does not fit.", False),
    ("The vendor's cash flow ($5.2B) does not fit.", False),
    ("Data gap: The vendor's cash flow ($5.1B) does not fit.", False),
    ("Data inconsistency:", False),
    ("it fell.", False),                                # a label that is not bold is part of its sentence
])
def test_a_bold_label_before_a_sentence_may_be_left_out_and_nothing_else(quote, found):
    report = ("- **Data inconsistency:** The vendor's cash flow ($5.1B) does not fit. Check it.\n"
              "- Sales rose. **Mix**: The mix worsened.\n- Margin: it fell.")
    assert quote_found(quote, {"news_report": report}) == ("news report" if found else None)


def test_a_sentence_broken_over_two_lines_is_whole_and_a_tables_column_names_are_no_evidence():
    report = {"news_report": "Sales rose 4%\nin the U.S. market. More follows.\n\n| Item | Value |\n|---|---|\n| Debt | $2B |"}
    assert quote_found("Sales rose 4% in the U.S. market.", report) == "news report"
    assert quote_found("| Debt | $2B |", report) == "news report"
    assert quote_found("| Item | Value |", report) is None


@pytest.mark.parametrize("written, count", [
    (None, 0), ("", 0), ("[]", 0), ("None", 0), ([], 0),
    ({"reason": "the input data is wrong", "quote": "q"}, 1),
    ('[{"reason": "the input data is wrong", "claim": "c", "quote": "q"}]', 1),
    ([{"reason": "too expensive", "claim": None}], 1),
])
def test_a_veto_field_is_read_however_it_is_written(written, count):
    vetoes = schemas.DebateTurn(argument="a", vetoes=written).vetoes
    assert len(vetoes) == count
    verdict = run(vetoes=[{"agent": "Bear Researcher", **v.model_dump()} for v in vetoes])
    assert verdict["verdict"] == "Buy" and all(row["result"] in ("not accepted", "would have vetoed") for row in verdict["vetoes"])


def test_a_veto_that_could_not_be_read_is_for_review():
    unread = [{"agent": "Neutral Analyst", "unread": True}]
    verdict = run(vetoes=unread)
    assert verdict["verdict"] == "REVIEW" and "Neutral Analyst" in verdict["reason"]
    assert run("Sell", vetoes=unread)["verdict"] == "Sell"


# --- "the input data is wrong" --------------------------------------------------

# Lines of the live DELL run of 2026-12-27, and its two vetoes as the agents gave them.
DELL = {
    "fundamentals_report": (
        "| Metric | Value |\n|---|---|\n| Forward EPS | $34.93 (implies ~47% growth) |\n\n"
        "- **Data inconsistency:** The vendor's TTM free cash flow ($5.1B) does not reconcile with the 9M YTD implied "
        "FCF ($7.6B) unless Q4 FY26 was negative. Verify before relying on either figure."),
    "news_report": "- **Raised FY2027 outlook:** Revenue of about $202B and EPS of about $29.68.",
}
FORWARD_ROW = "Forward EPS | $34.93 (implies ~47% growth)"
OUTLOOK = "Revenue of about $202B and EPS of about $29.68."
RECONCILE = ("The vendor's TTM free cash flow ($5.1B) does not reconcile with the 9M YTD implied FCF ($7.6B) "
             "unless Q4 FY26 was negative.")


def warned(verdict, rating="Buy"):
    """The one veto, which only warned."""
    row, = verdict["vetoes"]
    assert (verdict["verdict"], row["result"], verdict["reason"]) == (rating, "would have vetoed", "")
    assert len(verdict["warnings"]) == 1 and WRONG in verdict["warnings"][0]
    return row


@pytest.mark.parametrize("agent, quote", [("Bear Researcher", FORWARD_ROW), ("Conservative Analyst", RECONCILE)])
@pytest.mark.parametrize("figures", [None, []])
def test_the_two_vetoes_of_the_live_dell_run_are_warnings(agent, quote, figures):
    given = {k: v for k, v in veto(WRONG, quote, agent).items() if k != "figures"}
    verdict = run(**DELL, vetoes=[given if figures is None else {**given, "figures": figures}])
    row = warned(verdict)
    assert row["found_in"] == "fundamentals report" and quote in verdict["warnings"][0] and "two figures" in row["why"]


@pytest.mark.parametrize("figures, why", [
    # As the rule asks for them, honestly named: the periods differ.
    ([figure("$34.93", FORWARD_ROW, "EPS", "forward"), figure("$29.68", OUTLOOK, "EPS", "FY2027")], "period"),
    ([figure("$5.1B", RECONCILE, period="TTM"), figure("$7.6B", RECONCILE, period="9M YTD")], "period"),
    # Named alike, though the reports' own words say that they differ.
    ([figure("$34.93", FORWARD_ROW, "EPS", "FY2027"),
      figure("$29.68", "Raised FY2027 outlook: Revenue of about $202B and EPS of about $29.68.", "EPS", "FY2027")], "period"),
    ([figure("$34.93", FORWARD_ROW, "EPS", "FY2027"), figure("$29.68", OUTLOOK, "EPS", "FY2027")], "period"),   # its label left out
    ([figure("$5.1B", RECONCILE, period="FY26"), figure("$7.6B", RECONCILE, period="FY26")], "period"),
])
def test_the_dell_figures_are_no_conflict_even_when_both_are_given(figures, why):
    assert why in warned(run(**DELL, vetoes=[veto(WRONG, figures=figures)]))["why"]


@pytest.mark.parametrize("rating", ["Buy", "Overweight"])
def test_a_true_conflict_gives_review_on_a_buy_that_passes_every_rule(rating):
    verdict = run(rating, **CONFLICTING, vetoes=[CONFLICT])
    assert verdict["verdict"] == "REVIEW" and failed(verdict) == [] and verdict["start"] == rating
    row, = verdict["vetoes"]
    assert row["result"] == "data conflict"
    assert [(f["number"], f["found_in"]) for f in row["figures"]] == [("$5.1B", "news report"), ("$7.6B", "fundamentals report")]
    for part in ("Bear Researcher", "Free cash flow, FY2026", "$5.1B", "$7.6B", "news report", "fundamentals report", FCF_NEWS):
        assert part in verdict["reason"], part


def test_with_a_failed_rule_it_is_still_no_trade_and_the_conflict_stands_beside_it():
    verdict = run(**CONFLICTING, vetoes=[CONFLICT], levels=levels(stop=80))
    assert verdict["verdict"] == "No trade" and "Rule 2 Stop failed" in verdict["reason"]
    assert "$5.1B" in verdict["reason"] and "$7.6B" in verdict["reason"]


@pytest.mark.parametrize("rating", ["Hold", "Underweight", "Sell"])
def test_a_conflict_changes_no_other_rating(rating):
    verdict = run(rating, **CONFLICTING, vetoes=[CONFLICT])
    assert verdict["verdict"] == rating and verdict["reason"] == "" and verdict["vetoes"][0]["result"] == "data conflict"


def test_a_pending_deal_beside_a_conflict_is_still_no_trade():
    verdict = run(**CONFLICTING, vetoes=[CONFLICT, veto("a pending deal pins the price", DEAL)])
    assert verdict["verdict"] == "No trade"


A, B = CONFLICT["figures"]


@pytest.mark.parametrize("figures, why", [
    ([A], "two figures"), ([A, B, A], "two figures"),
    ([A, {**B, "quote": "Free cash flow for FY2026 was $7.6B."}], "not found"),
    ([A, {**B, "quote": ""}], "not found"),
    ([A, {**B, "number": "$7.7B"}], "does not appear"),
    ([A, {**B, "number": ""}], "does not appear"),
    ([A, {**B, "number": "2026"}], "does not appear"),          # a year is not the figure
    ([A, {**B, "number": "$7.6M"}], "does not appear"),
    ([A, {**B, "measure": "Operating cash flow"}], "measure"),
    ([A, {**B, "measure": ""}], "measure"),
    ([A, {**B, "period": "TTM"}], "period"),
    ([{**A, "period": ""}, {**B, "period": ""}], "period"),
    ([{**A, "period": "not stated"}, {**B, "period": "not stated"}], "period"),
])
def test_anything_less_only_warns(figures, why):
    assert why in warned(run(**CONFLICTING, vetoes=[veto(WRONG, figures=figures)]))["why"]


@pytest.mark.parametrize("one, other, conflict", [
    ("$5.1B", "$5.14B", False), ("$5.1B", "5.1 billion", False), ("$5.1B", "$5,100M", False), ("$5.1B", "$5.2B", True),
    ("$5.1B", "$5.16B", True), ("26", "27", True), ("14.0%", "14%", False), ("14.0%", "15%", True),
    ("-$1.2B", "$1.2B", True), ("$5.1B", "5.1%", False), ("$5.1B", "€7.6B", False), ("$5.1B", "7,600", False),
    ("**$34.93**", "$29.68", True),
])
def test_numbers_must_differ_by_more_than_rounding_and_be_of_one_kind(one, other, conflict):
    lines = [f"The figure for FY2026 is {one} here.", f"The figure for FY2026 was {other} there."]
    figures = [figure(number, line) for number, line in zip((one, other), lines, strict=True)]
    verdict = run(news_report="\n\n".join(lines), vetoes=[veto(WRONG, figures=figures)])
    assert verdict["verdict"] == ("REVIEW" if conflict else "Buy")


@pytest.mark.parametrize("one, other, conflict", [
    ("Non-GAAP EPS for Q3 FY27 was $9.45.", "Diluted EPS for Q3 FY27 was $8.82.", False),
    ("GAAP EPS for Q3 FY27 was $9.45.", "Adjusted EPS for Q3 FY27 was $8.82.", False),
    ("EPS for Q3 FY27 was $9.45.", "EPS for FY27 was $8.82.", False),
    ("EPS for Q3 FY27 was $9.45.", "EPS for Q3 FY26 was $8.82.", False),
    ("EPS for Q3 FY27 was $9.45.", "EPS for Q3 fiscal 2027 was $8.82.", True),
    ("Non-GAAP EPS for Q3 FY27 was $9.45.", "Adjusted EPS for Q3 FY27 was $8.82.", True),
])
def test_the_quotes_own_words_outrank_the_names_the_agent_gives(one, other, conflict):
    figures = [figure("$9.45", one, "EPS", "Q3 FY27"), figure("$8.82", other, "EPS", "third quarter FY2027")]
    verdict = run(news_report=f"{one}\n\n{other}", vetoes=[veto(WRONG, figures=figures)])
    assert verdict["verdict"] == ("REVIEW" if conflict else "Buy")


@pytest.mark.parametrize("written, count", [
    (None, 0), ("", 0), ("two", 0), (3, 0), ({"number": 5.1}, 1), ('[{"number": "5"}, {"number": "6"}]', 2), ([None, "x"], 0),
])
def test_figures_written_oddly_do_not_lose_the_answer(written, count):
    got, = schemas.DebateTurn(argument="a", vetoes=[{"reason": WRONG, "figures": written}]).vetoes
    assert len(got.figures) == count


def test_the_agents_are_told_what_is_no_contradiction():
    from tradingagents.agents.debate import _ASK
    assert "different periods" in _ASK and "GAAP" in _ASK and "adjusted" in _ASK
    assert "REVIEW" not in _ASK and "No trade" not in _ASK


def test_the_same_veto_in_a_later_round_is_shown_once():
    assert len(run(vetoes=[veto("the input data is wrong", MARGINS)] * 3)["vetoes"]) == 1


# --- for information -----------------------------------------------------------

def test_the_information_lines_never_block():
    highs = [70 + 30 * i / 299 for i in range(300)]
    highs[0], highs[-10] = 500, 120         # 500 is more than a year old
    verdict = run(levels=levels(entry=98, stop=95, target=130), facts=facts_of([70 + 30 * i / 299 for i in range(300)], highs=highs))
    text = "\n".join(verdict["info"])
    assert verdict["verdict"] == "Buy"
    assert "32.7% gain" in text and "8.0 ATRs" in text
    assert "above the 52-week high of 120.00" in text
    assert "last close of 100.00" in text and "6.0 to 1" in text
    assert "above" not in "\n".join(run()["info"]).replace("above the 52-week high of 100.00", "")


def test_a_stop_above_the_last_close_has_no_reward_to_risk_there():
    verdict = run(levels=levels(entry=110, stop=104, target=130))
    assert any("not possible" in line for line in verdict["info"])


# --- labels --------------------------------------------------------------------

def test_the_mrvl_levels_are_labelled_as_a_trim_and_a_cut():
    mrvl = facts_of([160.61] * 300)
    verdict = run("Underweight", facts=mrvl, levels={**levels(171.0, 122.28, None, "Sell"), "sizing": "the rest at $171-177"})
    assert [(r["label"], r["value"], r["agent"]) for r in verdict["levels"]] == [
        ("Sell or trim at", 171.0, "Trader"), ("Cut any shares kept below", 122.28, "Trader")]
    assert "6.5% above the last close" in verdict["levels"][0]["text"]
    assert "23.9% below the last close" in verdict["levels"][1]["text"]
    assert verdict["sizing"] == "the rest at $171-177"
    assert verdict["info"] == [] and "eward" not in json.dumps(verdict)


@pytest.mark.parametrize("action, entry, stop", [
    ("Buy", "Buy at", "Stop for the new shares"), ("Hold", "Add only at", "Cut the shares held below"),
    ("Sell", "Sell or trim at", "Cut any shares kept below"),
])
def test_the_traders_text_uses_the_same_labels(action, entry, stop):
    text = schemas.render_trader_proposal(schemas.TraderProposal(action=action, reasoning="r", entry_price=171, stop_loss=122.28))
    assert f"**{entry}**: 171.0" in text and f"**{stop}**: 122.28" in text
    assert "Entry Price" not in text and "Stop Loss" not in text


def test_labels_follow_the_traders_action_not_the_verdict():
    assert [r["label"] for r in run("Buy", levels=levels(action="Sell"))["levels"]][:2] == [
        "Sell or trim at", "Cut any shares kept below"]


@pytest.mark.parametrize("rating", ["Buy", "Overweight"])
def test_the_fact_check_does_not_judge_a_sale_as_a_long_trade(rating):
    text = schemas.render_trader_proposal(schemas.TraderProposal(action="Sell", reasoning="r", entry_price=100, stop_loss=105))
    rows = check_facts({"company_of_interest": "TEST", "trade_date": DAY.isoformat(), "final_rating": rating,
                        "trader_investment_plan": text, "final_trade_decision": f"**Rating**: {rating}"},
                       RISING, STOCKAI_CONFIG["fact_check"])
    assert not [r for r in rows if r["check"] == "stop side"]
    assert {r["claim"] for r in rows if r["check"] == "level distance"} == {
        "Sell or trim at: 100.00", "Cut any shares kept below: 105.00"}


# --- size ----------------------------------------------------------------------

@pytest.fixture
def today(monkeypatch):
    monkeypatch.setattr(date_window, "get_current_date", lambda: DAY.isoformat())


def size(positions=(), cash=100_000, currency="USD", closes=None, day="2026-12-24", book=True, **level):
    portfolio = PortfolioContext.model_validate(
        {"cash": cash, "currency": currency, "positions": [{"ticker": t, "quantity": q} for t, q in positions]})
    state = {"company_of_interest": "TEST", "trade_date": day, "levels": levels(**level),
             "portfolio": portfolio.model_dump() if book else None}
    return position_size(state, 100.0, lambda ticker: (closes or {}).get(ticker), LIMITS)


@pytest.mark.parametrize("positions, cash, closes, shares, by", [
    # 0.75% of 200,000 is 1,500: 300 shares at 5 each. Room for 12.5%, 25,000, less what is held.
    ([("TEST", 50), ("AAA", 1650)], 30_000, {"AAA": 100.0}, 200, "maximum position"),
    ([("AAA", 1900)], 10_000, {"AAA": 100.0}, 100, "cash"),
])
def test_the_smallest_limit_sets_the_size(today, positions, cash, closes, shares, by):
    result = size(positions, cash, closes=closes)
    assert result["shares"] == shares and result["account_value"] == 200_000 and by in result["reason"]


def test_the_risk_limit_sets_the_size_when_the_stop_is_far(today):
    result = size(cash=100_000, stop=92.7)              # 750 / 7.3 = 102.7
    assert result["shares"] == 102 and "risk" in result["reason"]


@pytest.mark.parametrize("change, says", [
    ({"book": False}, "No portfolio file"),
    ({"cash": None}, "no cash"),
    ({"positions": [("AAA", 10)]}, "AAA"),
    ({"positions": [("AAA", -10)], "closes": {"AAA": 5.0}}, "short position"),
    ({"positions": [("SHOP.TO", 10)], "closes": {"SHOP.TO": 5.0}}, "another currency"),
    ({"currency": "CAD"}, "another currency"),
    ({"currency": None}, "names no currency"),
    ({"day": "2026-12-23"}, "My portfolio file is current, not from that date"),
])
def test_no_size_and_why(today, change, says):
    result = size(**change)
    assert result["shares"] is None and says in result["reason"]


def test_a_weekend_run_dated_today_is_not_past_dated(monkeypatch):
    monkeypatch.setattr(date_window, "get_current_date", lambda: "2026-12-27")     # a Sunday
    assert size(day="2026-12-27")["shares"] == 125
    assert size(day="2026-12-24")["shares"] is None


@pytest.mark.parametrize("change, says", [
    ({"positions": [("TEST", 500)], "cash": 10_000}, "already at the maximum position"),
    ({"positions": [("AAA", 1000)], "closes": {"AAA": 100.0}, "cash": 50}, "not enough cash"),
    ({"cash": 0, "positions": [("AAA", 1000)], "closes": {"AAA": 100.0}}, "not enough cash"),
    ({"cash": 600}, "the risk limit is below one share"),       # 0.75% of 600 is 4.50, one share risks 5
])
def test_zero_shares_say_why(today, change, says):
    result = size(**change)
    assert result["shares"] == 0 and says in result["reason"]


def test_a_first_share_that_is_too_dear_is_not_called_a_full_position(today):
    result = size(cash=600)
    assert "already" not in result["reason"] and "one share costs more than the maximum position" in result["reason"]


STOP_RULE, REWARD_RULE = "rule 2, the distance to the stop", "rule 3, reward to risk"


@pytest.mark.parametrize("change, price, by", [
    # 126 shares: 12,625 / 126 = 100.198, rounded down
    ({"cash": 101_000}, 100.19, "the maximum position"),
    # 102 shares: 92.70 + 750 / 102 = 100.0529
    ({"cash": 100_000, "stop": 92.7, "target": 125}, 100.05, "the risk limit"),
    ({"positions": [("AAA", 1900)], "cash": 10_050, "closes": {"AAA": 100.0}}, 100.5, "cash"),      # 100 shares
    ({"positions": [("TEST", 50), ("AAA", 1650)], "cash": 30_000, "closes": {"AAA": 100.0}}, 100.0, "the maximum position"),
    # One share. The risk limit alone would allow 95 + 7.50 = 102.50, and (115 - 102.5) / 7.5 is 1.67 to 1.
    ({"cash": 1_000}, 100.71, REWARD_RULE),         # (115 + 2.5 x 95) / 3.5 = 100.714
    ({"cash": 1_000, "stop": 92.5, "target": 200}, 100.0, "the risk limit"),
    ({"cash": 1_100, "stop": 92.1, "target": 200}, 100.10, STOP_RULE),      # 92.10 / 0.92 = 100.1087
    # Never below the entry, whatever rounding down to a cent gives.
    ({"cash": 100_000, "entry": 0.0534, "stop": 0.0514, "target": 0.0584}, 0.0534, REWARD_RULE),
    ({"cash": 1_100, "target": 112.5}, 100.0, REWARD_RULE),                 # already exactly 2.5 to 1
    ({"cash": 1_100, "stop": 92.0, "target": 200}, 100.0, STOP_RULE),       # already exactly 8% away
])
def test_the_price_not_to_pay_more_than_and_what_sets_it(today, change, price, by):
    result = size(**change)
    assert result["max_price"] == pytest.approx(price) and result["max_price_by"] == by


def test_with_few_shares_the_risk_limit_alone_would_allow_a_price_that_breaks_both_rules(today):
    trade = {"entry": 100.0, "stop": 95.0, "target": 115.0}
    result = size(cash=2_300, **trade)              # 17.25 at risk: 2 shares by room, 3 by risk
    n, account = result["shares"], result["account_value"]
    assert n == 2
    by_risk = 95 + account * 0.0075 / n             # 103.625
    assert {"2 Stop", "3 Reward to risk"} <= set(failed(run(levels=levels(by_risk, 95.0, 115.0))))
    top = result["max_price"]
    assert top == 100.71 and result["max_price_by"] == REWARD_RULE
    assert failed(run(levels=levels(top, 95.0, 115.0))) == []
    assert failed(run(levels=levels(top + 0.01, 95.0, 115.0))) == ["3 Reward to risk"]


def test_two_limits_that_meet_are_both_named(today):
    # 3.5 x 100.20 = 350.70 = 113.20 + 2.5 x 95, and 100 shares for 10,020 in cash.
    result = size([("AAA", 1900)], 10_020, closes={"AAA": 100.0}, target=113.20)
    assert result["max_price"] == 100.2 and result["max_price_by"] == f"cash and {REWARD_RULE}"


def test_every_limit_holds_at_that_price_and_one_fails_just_above_it(today):
    chance, seen = random.Random(23), set()
    for _ in range(3000):
        entry = round(chance.uniform(2, 400), 2)
        stop = round(entry * chance.uniform(0.925, 0.99), 2)
        target = round(entry + (entry - stop) * chance.uniform(2.6, 8), 2)
        cash, held = round(10 ** chance.uniform(2.7, 5.5), 2), chance.randrange(0, 40)
        if not stop < entry or (target - entry) / (entry - stop) < 2.5:
            continue
        # With much of the account in another stock, cash can be the limit.
        positions = [("TEST", held)] * bool(held) + [("AAA", 3000)] * chance.randrange(2)
        result = size(positions, cash, closes={"AAA": 100.0}, entry=entry, stop=stop, target=target)
        n, top, account = result["shares"], result["max_price"], result["account_value"]
        if not n:
            assert top is None and result["max_price_by"] is None
            continue

        def holds(price, n=n, account=account, stop=stop, target=target, held=held, cash=cash):
            return (n * (price - stop) <= account * 0.0075 + 0.01 and n * price + held * 100 <= account * 0.125 + 0.01
                    and n * price <= cash + 0.01 and (1 - stop / price) * 100 <= 8 + 1e-6
                    and (target - price) / (price - stop) >= 2.5 - 1e-6)
        assert top >= entry and holds(top) and not holds(top + 0.02 + 0.02 / n)
        seen.add(result["max_price_by"])
    assert seen >= {"the risk limit", "the maximum position", "cash", STOP_RULE, REWARD_RULE}


@pytest.mark.parametrize("change", [{"book": False}, {"cash": 600}])
def test_no_shares_means_no_price_to_pay(today, change):
    result = size(**change)
    assert result["max_price"] is None and result["max_price_by"] is None


def test_the_size_line_shows_the_price_beside_the_shares_and_what_sets_it(today):
    def line(size):
        return dict(verdict_rows({"verdict": {**run(), "size": size}}))["Size"]
    now = size(cash=100_000, stop=92.7, target=125)
    assert line(now).startswith("102 shares. Set by the risk limit. "
                                "Do not pay more than 100.05 a share, set by the risk limit.")
    assert "Do not pay more than 100.71 a share, set by rule 3, reward to risk." in line(size(cash=1_000))
    # Runs logged before the price, or what sets it, was recorded.
    assert "Do not pay more than 100.05 a share. Account" in line({k: v for k, v in now.items() if k != "max_price_by"})
    assert "not pay" not in line({k: v for k, v in now.items() if not k.startswith("max_price")})


# --- in the run ----------------------------------------------------------------

CLOSE = float(long_history()["Close"].iloc[-1])
RULES = STOCKAI_CONFIG["verdict"]
FACT_LIMITS = STOCKAI_CONFIG["fact_check"]


def turn(*vetoes):
    return schemas.DebateTurn(argument="My case.", vetoes=[
        schemas.Veto(reason=r, claim="c", quote=q) for r, q in vetoes])


def answers(monkeypatch, rating="Buy", vetoes=(), stop=0.95, target=1.15, **manager):
    monkeypatch.setitem(STRUCTURED, schemas.TraderProposal, schemas.TraderProposal(
        action="Buy", reasoning="r", last_close_used=CLOSE, entry_price=CLOSE,
        stop_loss=round(CLOSE * stop, 2), position_sizing="a third"))
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, schemas.PortfolioDecision(
        rating=rating, executive_summary="s", investment_thesis="t", last_close_used=CLOSE,
        price_target=None if target is None else round(CLOSE * target, 2), **manager))
    monkeypatch.setitem(STRUCTURED, schemas.DebateTurn, turn(*vetoes))


class Listening(Model):
    """Keeps every prompt, those of the typed answers too."""

    heard: list = Field(default_factory=list)

    def with_structured_output(self, schema, **kwargs):
        answer = super().with_structured_output(schema, **kwargs)
        return RunnableLambda(lambda prompt: self.heard.append(str(prompt)) or answer.invoke(prompt))


def test_a_passing_buy_gets_a_size(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    answers(monkeypatch)
    book = PortfolioContext.model_validate({"cash": 100_000, "currency": "USD", "positions": [{"ticker": "AMD", "quantity": 100}]})
    model = Listening(structured=True)
    state, rating = graph(model, fact_check=FACT_LIMITS, verdict=RULES).propagate("OLDCO", "2026-12-27", portfolio=book)
    assert rating == "Buy" and state["verdict"]["verdict"] == "Buy"
    account = 100_000 + 100 * CLOSE
    assert state["verdict"]["size"]["shares"] == int(account * 0.125 // CLOSE)
    assert set(state["price_data"]) == {"OLDCO"}        # a holding's price is not this run's price source
    entry = logged(tmp_path, "2026-12-27")
    assert entry["verdict"] == json.loads(json.dumps(state["verdict"]))
    assert entry["levels"]["target"]["agent"] == "Portfolio Manager" and entry["levels"]["stop"]["agent"] == "Trader"


def test_the_state_log_keeps_the_vetoes_and_the_earnings_date(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    from tradingagents.dataflows.vendors.yahoo import market
    yahoo.bars = long_history()
    monkeypatch.setattr(market.yf.Ticker, "calendar", {"Earnings Date": [date(2027, 2, 25)]}, raising=False)
    answers(monkeypatch, vetoes=[("the input data is wrong", "n")])
    state, _ = graph(Model(structured=True), fact_check=FACT_LIMITS, verdict=RULES).propagate("OLDCO", "2026-12-27")
    entry = logged(tmp_path, "2026-12-27")
    assert entry["earnings"] == {"status": "known", "date": "2027-02-25", "source": "Yahoo Finance calendar"}
    assert [(v["agent"], v["claim"], v["quote"]) for v in entry["vetoes"]] == [
        (agent, "c", "n") for agent in ("Bull Researcher", "Bear Researcher", "Aggressive Analyst",
                                        "Conservative Analyst", "Neutral Analyst")]
    assert entry["vetoes"] == json.loads(json.dumps(state["vetoes"]))


def test_a_failed_rule_gives_no_trade_and_the_memory_log_keeps_the_agents_rating(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    answers(monkeypatch, "Overweight", target=None)         # no usable target
    model = Listening(structured=True)
    g = graph(model, fact_check=FACT_LIMITS, verdict=RULES)
    state, rating = g.propagate("OLDCO", "2026-12-24")
    assert rating == state["final_rating"] == "No trade" and state["original_rating"] == "Overweight"
    assert failed(state["verdict"]) == ["3 Reward to risk"]
    assert state["final_trade_decision"].startswith("**Rating**: Overweight")       # the rest of its answer is kept
    assert sum("As the Portfolio Manager" in p for p in model.heard) == 1           # and it is not asked again
    entry = logged(tmp_path, "2026-12-24")
    assert (entry["final_rating"], entry["original_rating"]) == ("No trade", "Overweight")
    logs, = g.memory_log.load_entries()
    assert logs["rating"] == "Overweight" and logs["decision"] == state["final_trade_decision"]


def test_a_failed_fact_check_is_still_stored_as_review(graph, yahoo, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    answers(monkeypatch)
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, STRUCTURED[schemas.PortfolioDecision].model_copy(
        update={"last_close_used": 55.0}))
    g = graph(Model(structured=True), fact_check=FACT_LIMITS, verdict=RULES)
    state, rating = g.propagate("OLDCO", "2026-12-24")
    assert rating == state["verdict"]["verdict"] == "REVIEW"
    assert [e["rating"] for e in g.memory_log.load_entries()] == ["REVIEW"]


def test_nothing_an_agent_reads_holds_a_rule_a_limit_or_a_result(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    """Two runs: the second reads the lesson of the first, which every rule refused."""
    yahoo.bars = long_history()
    answers(monkeypatch, stop=0.80, target=1.01, vetoes=[("the input data is wrong", "n")])
    marks = {**RULES, "max_stop_pct": 7.654, "min_reward_risk": 2.468, "risk_per_trade_pct": 0.7531,
             "max_position_pct": 12.121, "earnings_days": 6.543}
    model = Listening(structured=True)
    g = graph(model, fact_check={**FACT_LIMITS, "entry_pct": 19.753}, verdict=marks)
    first, _ = g.propagate("OLDCO", "2026-12-10")
    assert first["final_rating"] == "No trade" and len(failed(first["verdict"])) >= 2
    g.propagate("OLDCO", "2026-12-24")

    read = [*model.heard, *(prompt for _, prompt in model.seen), g.memory_log._log_path.read_text(encoding="utf-8")]
    read += [json.dumps(s.model_json_schema()) for s in (
        schemas.DebateTurn, schemas.TraderProposal, schemas.PortfolioDecision, schemas.ResearchPlan)]
    assert any("Lessons from prior decisions" in p for p in model.heard)
    for text in ("7.654", "2.468", "0.7531", "12.121", "6.543", "19.753", "No trade", "eward to risk", "would have vetoed",
                 "Stop: ", "1 Trend", "2 Stop", "Earnings date", "maximum position", "8%", "12.5%", "0.75%"):
        assert not [p for p in read if text in p], text


def test_a_data_conflict_in_a_run_shows_both_figures_and_sources(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    monkeypatch.setitem(STRUCTURED, schemas.SentimentReport, STRUCTURED[schemas.SentimentReport].model_copy(
        update={"narrative": f"{FCF_NEWS}\n\n{FCF_ROW}"}))
    answers(monkeypatch)
    monkeypatch.setitem(STRUCTURED, schemas.DebateTurn, schemas.DebateTurn(argument="My case.", vetoes=[
        {"reason": WRONG, "claim": "c", "figures": CONFLICT["figures"]}]))
    g = graph(Model(structured=True), fact_check=FACT_LIMITS, verdict=RULES)
    state, rating = g.propagate("OLDCO", "2026-12-24")
    assert rating == "REVIEW" and state["verdict"]["size"] is None
    assert [e["rating"] for e in g.memory_log.load_entries()] == ["Buy"]
    text = g.save_reports(state, "OLDCO", tmp_path / "report").read_text(encoding="utf-8")
    header = text.partition("## I.")[0]
    assert "Veto data conflict" in header and header.count("sentiment report") >= 2 and FCF_NEWS in header
    assert logged(tmp_path, "2026-12-24")["verdict"]["vetoes"][0]["figures"][1]["number"] == "$7.6B"


def test_an_accepted_veto_in_a_run(graph, yahoo, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    # The scripted sentiment report's narrative is "n": a whole line of a report.
    monkeypatch.setitem(STRUCTURED, schemas.SentimentReport, STRUCTURED[schemas.SentimentReport].model_copy(
        update={"narrative": DEAL}))
    answers(monkeypatch, vetoes=[("a pending deal pins the price", DEAL)])
    state, rating = graph(Model(structured=True), fact_check=FACT_LIMITS, verdict=RULES).propagate("OLDCO", "2026-12-24")
    assert rating == "No trade" and failed(state["verdict"]) == []
    assert {v["agent"] for v in state["verdict"]["vetoes"]} == {
        "Bull Researcher", "Bear Researcher", "Aggressive Analyst", "Conservative Analyst", "Neutral Analyst"}
    assert "Bear Analyst: My case." in state["investment_debate_state"]["bear_history"]


def test_a_debate_answer_without_a_typed_veto_gives_review_and_keeps_the_agents_rating_in_memory(graph, yahoo, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    answers(monkeypatch)

    class Untyped(Model):
        def with_structured_output(self, schema, **kwargs):
            if schema is schemas.DebateTurn:
                return RunnableLambda(lambda prompt: None)
            return super().with_structured_output(schema, **kwargs)
    g = graph(Untyped(structured=True), fact_check=FACT_LIMITS, verdict=RULES)
    state, rating = g.propagate("OLDCO", "2026-12-24")
    assert rating == "REVIEW" and "veto" in state["verdict"]["reason"]
    assert state["investment_debate_state"]["bull_history"].startswith("\nBull Analyst: Report.")
    assert [e["rating"] for e in g.memory_log.load_entries()] == ["Buy"]


def test_without_the_setting_nothing_changes_and_no_calendar_is_asked(graph, yahoo, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    answers(monkeypatch, "Overweight", target=None)
    plain, ruled = Model(structured=True), Model(structured=True)
    state, rating = graph(plain, fact_check=FACT_LIMITS).propagate("OLDCO", "2026-12-24")
    assert rating == "Overweight" and "verdict" not in state and "earnings" not in state and "vetoes" not in state
    graph(ruled, fact_check=FACT_LIMITS, verdict=RULES).propagate("OLDCO", "2026-12-24")
    assert len(plain.calls) == len(ruled.calls)             # the rules cost no model call


@pytest.mark.parametrize("config, says", [
    ({"fact_check": FACT_LIMITS, "verdict": {k: v for k, v in RULES.items() if k != "max_stop_pct"}}, "max_stop_pct"),
    ({"fact_check": None, "verdict": RULES}, "entry_pct"),
])
def test_a_missing_setting_is_refused_before_any_call(graph, yahoo, config, says):  # noqa: F811
    with pytest.raises(ValueError, match=says):
        graph(Model(), **config)


# --- the earnings date ---------------------------------------------------------

def earnings_of(monkeypatch, yahoo, calendar, day="2026-12-27", quote_type="EQUITY"):  # noqa: F811
    from tradingagents.dataflows.earnings import next_earnings
    from tradingagents.dataflows.vendors.yahoo import market

    def answer(self):
        if isinstance(calendar, Exception):
            raise calendar
        return calendar
    monkeypatch.setattr(market.yf.Ticker, "calendar", property(answer), raising=False)
    return next_earnings("OLDCO", day, quote_type)


def test_the_next_report_is_the_first_date_that_is_not_past(yahoo, monkeypatch):  # noqa: F811
    calendar = {"Earnings Date": [date(2026, 11, 30), date(2027, 1, 5), date(2027, 1, 9)]}
    assert earnings_of(monkeypatch, yahoo, calendar) == {
        "status": "known", "date": "2027-01-05", "source": "Yahoo Finance calendar"}


@pytest.mark.parametrize("calendar", [None, {}, {"Earnings Date": []}, {"Earnings Date": [date(2026, 11, 30)]}, TimeoutError("down")])
def test_no_upcoming_date_is_unknown(yahoo, monkeypatch, calendar):  # noqa: F811
    found = earnings_of(monkeypatch, yahoo, calendar)
    assert (found["status"], found["date"]) == ("unknown", None)


def test_a_past_run_and_an_etf_ask_nothing(yahoo, monkeypatch):  # noqa: F811
    never = AssertionError("asked")
    assert earnings_of(monkeypatch, yahoo, never, day="2026-12-24")["status"] == "past_run"
    assert earnings_of(monkeypatch, yahoo, never, quote_type="ETF")["status"] == "not_applicable"
    assert earnings_of(monkeypatch, yahoo, never, day="2026-12-24", quote_type="ETF")["status"] == "not_applicable"


# --- what a reader sees --------------------------------------------------------

def test_the_reports_lead_with_pythons_verdict(graph, yahoo, tmp_path, monkeypatch):  # noqa: F811
    yahoo.bars = long_history()
    answers(monkeypatch, "Overweight", stop=0.80, vetoes=[("fundamentals are deteriorating", DEAL)])
    monkeypatch.setitem(STRUCTURED, schemas.SentimentReport, STRUCTURED[schemas.SentimentReport].model_copy(
        update={"narrative": DEAL}))
    g = graph(Model(structured=True), fact_check=FACT_LIMITS, verdict=RULES)
    state, _ = g.propagate("OLDCO", "2026-12-24")
    report = g.save_reports(state, "OLDCO", tmp_path / "report")
    for file in (report, report.with_suffix(".html")):
        text = file.read_text(encoding="utf-8")
        assert "No trade" in text and "Overweight (opinion)" in text
        for part in ("2 Stop", "FAIL", "3 Reward to risk", "Buy at", "Stop for the new shares", "would have vetoed",
                     "Earnings date not available for past runs"):
            assert part in text, part
    assert text.index("No trade") < text.index("Overweight")


def test_a_holding_needs_a_close_as_recent_as_the_stocks(yahoo):  # noqa: F811
    from tradingagents.dataflows.price_facts import holding_close
    yahoo.bars = long_history()
    assert holding_close("AMD", "2026-12-27", not_before="2026-12-24") == pytest.approx(CLOSE)
    assert holding_close("AMD", "2026-12-27", not_before="2026-12-26") is None
    yahoo.error = TimeoutError("down")
    assert holding_close("MSFT", "2026-12-27", not_before="2026-12-24") is None


def test_price_facts_hold_the_highs_of_completed_days(yahoo):  # noqa: F811
    from tradingagents.dataflows.price_facts import load_price_facts
    yahoo.at("2026-12-28 11:00")
    yahoo.bars = long_history("2026-12-28").assign(High=lambda d: d["High"] + 1)
    facts = load_price_facts("OLDCO", "2026-12-28")
    assert list(facts["highs"]) == list(facts["closes"]) and "2026-12-28" not in facts["highs"]
    assert facts["highs"]["2026-12-24"] == pytest.approx(facts["closes"]["2026-12-24"] + 1)
    assert isinstance(pd.Timestamp(list(facts["highs"])[-1]), pd.Timestamp)
