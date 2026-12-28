"""The logged decisions: what one run said, what blocked its buy, and which cases are complete."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from stockai_eval.settings import REPEATS
from tradingagents.agents import verdict as rules
from tradingagents.agents.rating import RATING_REVIEW

DONE, FAILED, CROSSED, STARTED = "done", "failed", "crossed midnight", "started"
NOT_EXPLAINED = "Not explained by the log"


def is_buy(answer: str) -> bool:
    return answer in ("Buy", "Overweight")


@dataclass
class Case:
    """One ticker on one date, with one answer per repeat from each arm."""

    date: str
    ticker: str
    trend: bool
    rating: list[str]
    verdict: list[str]
    single: list[str]
    runs: list[dict]
    singles: list[dict]

    @property
    def single_verdict(self) -> list[str]:
        """What Python's rules made of each single call: the counterpart of ``verdict``."""
        return [record["rules_verdict"] for record in self.singles]


def blockers(state: dict) -> list[str]:
    """Everything that stood between the agents' buy and a buy in the verdict; empty when nothing did."""
    found = state.get("verdict") or {}
    if not is_buy(state.get("original_rating", "")) or is_buy(found.get("verdict", "")):
        return []
    if found.get("reason", "").startswith("No usable prices"):
        return ["No usable prices"]
    named = ["Fact check"] if found.get("start") == RATING_REVIEW else []
    for row in found.get("rules", []):
        if row["result"] == rules.FAIL:
            named.append(f"Rule {row['rule']}")
        elif row["result"] == rules.NOT_TESTED and row["rule"] == rules.TREND:
            named.append(f"Rule {row['rule']} not tested")
    for veto in found.get("vetoes", []):
        if veto["result"] == rules.ACCEPTED:
            named.append(f"Veto: {veto['reason']}")
        elif veto["result"] == rules.CONFLICT:
            named.append("Data conflict")
        elif veto["result"] == rules.UNREAD:
            named.append("Veto that could not be read")
    return list(dict.fromkeys(named)) or [NOT_EXPLAINED]


def run_record(state: dict) -> dict:
    """What the evaluation keeps of a run's final state; the state log holds the rest."""
    found = state["verdict"]
    return {
        "rating": state["original_rating"], "checked_rating": found["start"], "verdict": found["verdict"],
        "reason": found["reason"], "blocked_by": blockers(state), "rules": found["rules"],
        "vetoes": found["vetoes"], "warnings": found["warnings"], "levels": state.get("levels"),
    }


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _why_unusable(name: str, record: dict, stopped: str) -> str:
    status = record.get("status")
    if status == DONE:
        return ""
    if status == CROSSED:
        return f"{name} crossed midnight (started {record['started']}, ended {record['finished']})"
    if status == FAILED:
        return f"{name} failed {record['attempts']} times: {record['errors'][-1]}"
    return stopped or f"{name} did not finish on its date"


def load_cases(root: Path, repeats: int = REPEATS) -> tuple[list[Case], list[dict]]:
    """The complete cases, and every drawn ticker that is not one, with the reason."""
    cases, dropped = [], []
    for drawn in sorted((Path(root) / "dates").glob("*/universe.json")):
        folder, date = drawn.parent, drawn.parent.name
        stopped = _read(folder / "stopped.json").get("reason", "")
        for stock in json.loads(drawn.read_text(encoding="utf-8")):
            ticker = stock["symbol"]
            case = _read(folder / ticker / "case.json")
            runs = [_read(folder / ticker / f"r{n}.json") for n in range(1, repeats + 1)]
            singles = [_read(folder / ticker / f"single-{n}.json") for n in range(1, repeats + 1)]
            reasons = [case["dropped"]] if case.get("dropped") else [
                why for name, group in (("repeat", runs), ("single call", singles))
                for n, record in enumerate(group, 1)
                if (why := _why_unusable(f"{name} {n}", record, stopped))]
            if reasons:
                # A single call is not made once a repeat is unusable, so its absence explains nothing.
                own = [r for r in reasons if not r.startswith("single call")] or reasons
                dropped.append({"date": date, "ticker": ticker, "reason": "; ".join(dict.fromkeys(own))})
                continue
            cases.append(Case(date, ticker, case["trend"], [r["rating"] for r in runs], [r["verdict"] for r in runs],
                              [s["rating"] for s in singles], runs, singles))
    return cases, dropped
