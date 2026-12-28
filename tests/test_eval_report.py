"""Stage 2's report: the three stop signs at their exact marks, blocked buys, and no price outcome."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from stockai_eval.cases import Case, blockers
from stockai_eval.report import fleiss_kappa, report, stop_signs

pytestmark = pytest.mark.unit
B, H, N = "Buy", "Hold", "No trade"


def case(rating=(H, H, H), verdict=None, single=(H, H, H), single_verdict=None, n=0, date="2027-01-15", runs=None):
    return Case(date=date, ticker=f"T{n}", trend=True, rating=list(rating), verdict=list(verdict or rating),
                single=list(single), runs=runs or [{} for _ in rating], singles=[{"rules_verdict": v} for v in single_verdict or single])


def cases(*groups):
    """(how many, case arguments) groups as one list."""
    return [case(n=i, **args) for i, args in enumerate(a for count, a in groups for _ in range(count))]


def sign(found, mark, output):
    return next(s for s in found if s["mark"] == mark and s["output"] == output)


# --- a: agreement among the repeats --------------------------------------------

def test_mark_a_stops_below_half_and_not_at_half():
    at_half = cases((5, {"rating": (B, B, B)}), (5, {"rating": (B, H, H)}), (70, {}))
    assert sign(stop_signs(at_half), "a", "rating")["stop"] is False
    below = cases((4, {"rating": (B, B, B)}), (5, {"rating": (B, B, H)}), (71, {}))
    found = sign(stop_signs(below), "a", "rating")
    assert found["stop"] is True and found["counts"] == "4 of 9 cases with at least one buy"


def test_mark_a_judges_the_verdict_by_itself_and_overweight_is_a_buy():
    mixed = cases((10, {"rating": (B, "Overweight", B), "verdict": (B, N, N)}), (70, {}))
    found = stop_signs(mixed)
    assert sign(found, "a", "rating")["stop"] is False and sign(found, "a", "verdict")["stop"] is True


# --- b: enough verdict buys ------------------------------------------------------

def test_mark_b_stops_at_eleven_buys_in_240_runs_and_not_at_twelve():
    eleven = cases((3, {"rating": (B, B, B)}), (1, {"rating": (B, B, H)}), (76, {}))
    twelve = cases((4, {"rating": (B, B, B)}), (76, {}))
    assert sign(stop_signs(eleven), "b", "verdict")["stop"] is True
    found = sign(stop_signs(twelve), "b", "verdict")
    assert found["stop"] is False and found["counts"] == "12 buys in 240 runs"
    assert not [s for s in stop_signs(twelve) if s["mark"] == "b" and s["output"] == "rating"]


# --- c: is it only the single call again? -----------------------------------------

def test_mark_c_needs_both_halves():
    same = {"rating": (B, B, B), "single": (B, B, B)}
    only_single = {"single": (B, B, B)}
    # 74 of 80 agree (92.5%); 6 of the 12 with a buy agree: exactly half does not stop it.
    assert sign(stop_signs(cases((6, same), (6, only_single), (68, {}))), "c", "rating")["stop"] is False
    # 76 of 80 agree (95%); 6 of the 10 with a buy agree.
    found = sign(stop_signs(cases((6, same), (4, only_single), (70, {}))), "c", "rating")
    assert found["stop"] is True
    assert found["counts"] == "228 of 240 pairs agree; 18 of 30 pairs with a buy agree"
    # 72 of 80 agree: exactly 90% does not stop it.
    assert sign(stop_signs(cases((20, same), (8, only_single), (52, {}))), "c", "rating")["stop"] is False


def test_mark_c_compares_the_rating_with_the_rating_and_the_verdict_with_the_verdict():
    """Both say buy and Python's rules block both: the same twice, not a disagreement about the verdict."""
    blocked = {"rating": (B, B, B), "verdict": (N, N, N), "single": (B, B, B), "single_verdict": (N, N, N)}
    passed = {"rating": (B, B, B), "single": (B, B, B)}
    found = stop_signs(cases((20, blocked), (10, passed), (50, {})))
    assert sign(found, "c", "rating")["counts"] == "240 of 240 pairs agree; 90 of 90 pairs with a buy agree"
    assert sign(found, "c", "verdict")["counts"] == "240 of 240 pairs agree; 30 of 30 pairs with a buy agree"
    assert sign(found, "c", "rating")["stop"] is True and sign(found, "c", "verdict")["stop"] is True


def test_one_comparison_of_mark_c_can_stop_without_the_other():
    # The same ratings, but the rules let only the single call's buys through.
    split = {"rating": (B, B, B), "verdict": (N, N, N), "single": (B, B, B), "single_verdict": (B, B, B)}
    found = stop_signs(cases((20, split), (60, {})))
    assert sign(found, "c", "rating")["stop"] is True and sign(found, "c", "verdict")["stop"] is False
    assert sign(found, "c", "verdict")["counts"] == "180 of 240 pairs agree; 0 of 60 pairs with a buy agree"


def test_the_report_shows_both_comparisons_of_mark_c_and_names_them():
    text = report(full_stage(rating=(B, B, B), single_verdict=(N, N, N)), [], spent=1, dates=4)
    rows = [line for line in text.splitlines() if line.startswith("| c |")]
    assert len(rows) == 2
    assert "Agents' rating" in rows[0] and "the single call's rating" in rows[0]
    assert "Python verdict" in rows[1] and "the single call's verdict after the same rules" in rows[1]


def test_repeat_one_is_paired_with_single_call_one():
    crossed = cases((40, {"rating": (B, H, H), "single": (H, B, H)}), (40, {}))
    assert sign(stop_signs(crossed), "c", "rating")["counts"] == "160 of 240 pairs agree; 0 of 80 pairs with a buy agree"


def test_no_buys_at_all_is_no_cases_and_mark_b_stops_it():
    found = stop_signs(cases((80, {})))
    assert sign(found, "a", "rating")["stop"] is False and "no cases" in sign(found, "a", "rating")["counts"]
    assert sign(found, "c", "verdict")["stop"] is False and sign(found, "b", "verdict")["stop"] is True


# --- the report --------------------------------------------------------------------

DATES = ["2027-01-15", "2027-01-22", "2027-01-29", "2027-02-05"]


def full_stage(**args):
    return [case(n=i, date=d, **args) for d in DATES for i in range(20)]


def test_the_marks_are_judged_only_after_the_fourth_date():
    text = report([c for c in full_stage(rating=(B, H, H)) if c.date != DATES[3]], [], spent=1.0, dates=4)
    assert "3 of 4 dates" in text and "STOP" not in text and "with at least one buy" not in text


def test_the_report_leads_with_the_decision_and_shows_counts():
    text = report(full_stage(rating=(B, H, H)), [], spent=51.2, dates=4)
    assert "**STOP the whole test**" in text.splitlines()[2]
    assert "0 of 80 cases with at least one buy" in text and "80 buys in 240 runs" in text and "$51.20" in text
    assert "rough stop signs, not proof" in text
    go = report(full_stage(rating=(B, B, B)), [], spent=1, dates=4)
    assert "No stop sign" in go.splitlines()[2] and "does not approve Stage 3" in go


def test_dropped_cases_are_listed_with_the_reason():
    gone = [{"date": DATES[0], "ticker": "ZZZ", "reason": "repeat 2 crossed midnight"}]
    text = report(full_stage()[1:], gone, spent=1, dates=4)
    assert "| 2027-01-15 | ZZZ | repeat 2 crossed midnight |" in text


def test_a_pilot_report_judges_no_mark():
    text = report(full_stage(rating=(B, H, H))[:5], [], spent=3.1, dates=1, judge=False)
    assert "STOP" not in text and "not judged" in text


# --- what blocked a buy ---------------------------------------------------------------

def state(original="Buy", start="Buy", verdict=N, rules=(), vetoes=(), reason=""):
    return {"original_rating": original, "review_reason": reason, "verdict": {
        "verdict": verdict, "start": start, "reason": reason, "warnings": [],
        "rules": [{"rule": r, "result": x} for r, x in rules],
        "vetoes": [{"agent": "Bear", "reason": w, "result": x} for w, x in vetoes]}}


def test_every_kind_of_block_is_named():
    rules = (("1 Trend", "FAIL"), ("2 Stop", "PASS"), ("6 Earnings", "NOT TESTED"))
    vetoes = (("legal problem", "accepted"), ("weak fundamentals", "would have vetoed"), ("bad data", "data conflict"),
              ("", "could not be read"), ("x", "not accepted"))
    assert blockers(state(rules=rules, vetoes=vetoes)) == [
        "Rule 1 Trend", "Veto: legal problem", "Data conflict", "Veto that could not be read"]
    assert blockers(state(rules=(("1 Trend", "NOT TESTED"),), verdict="REVIEW")) == ["Rule 1 Trend not tested"]
    assert blockers(state(start="REVIEW", verdict="REVIEW")) == ["Fact check"]
    assert blockers(state(verdict="REVIEW", reason="No usable prices: none were loaded")) == ["No usable prices"]
    assert blockers(state(verdict="REVIEW")) == ["Not explained by the log"]
    assert blockers(state(verdict="Buy")) == [] and blockers(state(original="Hold", start="Hold", verdict="Hold")) == []


def test_blocks_vetoes_warnings_and_conflicts_are_counted():
    run = {"rating": B, "verdict": N, "blocked_by": ["Rule 1 Trend", "Data conflict"], "warnings": ["w1", "w2"],
           "vetoes": [{"result": "data conflict"}, {"result": "would have vetoed"}, {"result": "accepted"}]}
    alone = {**run, "blocked_by": ["Rule 1 Trend"], "vetoes": [], "warnings": []}
    held = {"rating": H, "verdict": H, "blocked_by": [], "warnings": [], "vetoes": [{"result": "not accepted"}]}
    text = report([case(rating=(B, B, H), verdict=(N, N, H), runs=[run, alone, held]), *full_stage()[1:]], [], 1, 4)
    assert "| Rule 1 Trend | 2 | 1 |" in text and "| Data conflict | 1 | 0 |" in text
    assert "2 of 2 buys were blocked" in text
    for line in ("| Vetoes raised | 4 |", "| Accepted | 1 |", "| Warning only | 1 |", "| Data conflicts | 1 |",
                 "| Not accepted | 1 |", "| Could not be read | 0 |", "| Warnings shown | 2 |"):
        assert line in text, line
    assert "| 2027-01-15 | T0 | 1 | Buy | No trade | Rule 1 Trend; Data conflict |" in text


def test_kappa_matches_a_worked_example():
    assert fleiss_kappa([[B, B, B], [H, H, H]]) == pytest.approx(1.0)
    assert fleiss_kappa([[B, B, H], [H, H, B]]) == pytest.approx(-1 / 3)
    assert fleiss_kappa([[H, H, H]]) is None        # one answer everywhere: not defined


def test_the_report_cannot_reach_a_price_outcome():
    folder = Path(__file__).parents[1] / "stockai_eval"
    for name in ("report", "cases", "logger"):
        tree = ast.parse((folder / f"{name}.py").read_text(encoding="utf-8"))
        used = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        assert not {u for u in used if u and any(w in u for w in ("outcome", "score", "settle"))}, name
