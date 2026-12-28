"""The result: each output against each simpler arm, judged once by the plan's fixed mark."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date as calendar_date
from pathlib import Path

import numpy as np
import pandas as pd

from stockai_eval import outcomes
from stockai_eval.cases import Case, is_buy, load_cases
from stockai_eval.report import (
    OUTPUTS,
    agreement_lines,
    blocked_lines,
    dropped_lines,
    table,
)
from stockai_eval.settings import (
    COST_PER_BUY,
    FEWEST_DATES,
    FULL_DATES,
    MAX_DROPPED,
    MEAN_BLOCK,
    MIN_BUYS,
    MULTIPLIER,
    PRIMARY_DAYS,
    REPEATS,
    RESAMPLES,
    SECONDARY_DAYS,
    USEFUL_GAIN,
)
from tradingagents.dataflows.sessions import is_session

_SEED = 20261227
_SINGLE_RATING, _SINGLE_VERDICT = "single call's rating", "single call's verdict after the same rules"
# What each output must beat to pass, like against like, and what is shown beside it and decides nothing.
_MUST_BEAT = {"rating": ("SPY", "trend rule", _SINGLE_RATING), "verdict": ("SPY", "trend rule", _SINGLE_VERDICT)}
_SHOWN_ONLY = {"rating": (), "verdict": (_SINGLE_RATING,)}


class Refused(RuntimeError):
    """Scoring now would break the plan."""


def _bootstrap_error(sums: np.ndarray, counts: np.ndarray, picks: np.ndarray) -> float:
    return float((sums[picks].sum(1) / counts[picks].sum(1)).std())


def _blocks(n: int, rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap picks, drawn as in docs/evaluation_support/calib.py, which set the multiplier."""
    picks = np.empty((RESAMPLES, n), int)
    picks[:, 0] = rng.integers(0, n, RESAMPLES)
    jump, fresh = rng.random((RESAMPLES, n)) < 1 / MEAN_BLOCK, rng.integers(0, n, (RESAMPLES, n))
    for t in range(1, n):
        picks[:, t] = np.where(jump[:, t], fresh[:, t], (picks[:, t - 1] + 1) % n)
    return picks


def interval(values: np.ndarray, dates: np.ndarray, tickers: np.ndarray, multiplier: float) -> dict:
    """The average over dates, and the wider of the intervals from resampling dates and tickers."""
    rng, frame = np.random.default_rng(_SEED), pd.DataFrame({"v": values, "d": dates, "t": tickers})
    by_date = frame.groupby("d")["v"].mean().to_numpy()             # in date order
    date_error = _bootstrap_error(by_date, np.ones(len(by_date)), _blocks(len(by_date), rng))
    own = frame.groupby("t")["v"].agg(["sum", "count"]).to_numpy(float)
    picks = rng.integers(0, len(own), (RESAMPLES, len(own)))
    ticker_error = _bootstrap_error(own[:, 0], own[:, 1], picks)
    mean, half = float(by_date.mean()), multiplier * max(date_error, ticker_error)
    return {"mean": mean, "low": mean - half, "high": mean + half, "by_date": date_error, "by_ticker": ticker_error}


def arm_values(cases: list[Case], found: dict, cost: float) -> dict[str, np.ndarray]:
    """What each arm's slot gained over SPY in every case, after costs, averaged over its repeats."""
    gain = np.array([found[c.date, c.ticker] - cost for c in cases])
    bought = {
        "SPY": [0.0 for _ in cases], "trend rule": [float(c.trend) for c in cases],
        _SINGLE_RATING: [np.mean([is_buy(a) for a in c.single]) for c in cases],
        _SINGLE_VERDICT: [np.mean([is_buy(a) for a in c.single_verdict]) for c in cases],
        **{output: [np.mean([is_buy(a) for a in getattr(c, output)]) for c in cases] for output in ("rating", "verdict")},
    }
    return {arm: np.array(share, float) * gain for arm, share in bought.items()}


def judge(cases: list[Case], found: dict, dropped: list[dict], multiplier: float | None = None) -> dict:
    """The pass mark for the rating and for the verdict. ``found`` maps (date, ticker) to the gain over SPY."""
    dates, tickers = np.array([c.date for c in cases]), np.array([c.ticker for c in cases])
    count = len(set(dates))
    if multiplier is None:
        if count < FULL_DATES:
            raise Refused(f"{count} dates need a multiplier of their own: run docs/evaluation_support/calib.py")
        multiplier = MULTIPLIER
    values, doubled = arm_values(cases, found, COST_PER_BUY), arm_values(cases, found, 2 * COST_PER_BUY)
    lost, result = len(dropped) / (len(dropped) + len(cases)), {}
    for output in ("rating", "verdict"):
        against, information = (
            {arm: interval(values[output] - values[arm], dates, tickers, multiplier) for arm in arms[output]}
            for arms in (_MUST_BEAT, _SHOWN_ONLY))
        buys = float(sum(np.mean([is_buy(a) for a in getattr(c, output)]) for c in cases))
        why = [f"not shown to beat {arm}" for arm, seen in against.items() if seen["low"] <= 0]
        if round(buys, 6) < MIN_BUYS:
            why.append(f"only {buys:g} buys, fewer than {MIN_BUYS}")
        if lost > MAX_DROPPED:
            why.append(f"{lost:.1%} of cases were dropped, more than {MAX_DROPPED:.0%}")
        if count < FEWEST_DATES:
            outcome, why = "INCOMPLETE", [f"{count} dates, fewer than {FEWEST_DATES}"]
        elif not why:
            outcome = "PASS"
        else:
            outcome = "FAIL: no useful benefit" if against["SPY"]["high"] < USEFUL_GAIN else "FAIL: not shown"
        result[output] = {"outcome": outcome, "why": why, "buys": buys, "against": against, "information": information,
                          "against_at_double_cost": interval(doubled[output], dates, tickers, multiplier)}
    return {**result, "dates": count, "cases": len(cases), "dropped": len(dropped), "multiplier": multiplier}


def _window_end(date: str, days: int) -> str:
    day = pd.Timestamp(date)
    for _ in range(days + 1):       # the entry session, and ``days`` more
        day += pd.Timedelta(days=1)
        while not is_session(day):
            day += pd.Timedelta(days=1)
    return f"{day:%Y-%m-%d}"


def run(root: Path, today: str | None = None, repeats: int = REPEATS, multiplier: float | None = None,
        ended_early: bool = False) -> tuple[dict, str]:
    """Score a finished test: the results by holding period, and the text to report."""
    root, today = Path(root), today or f"{calendar_date.today():%Y-%m-%d}"
    cases, dropped = load_cases(root, repeats)
    dates = sorted({c.date for c in cases} | {d["date"] for d in dropped})
    if len(dates) < FULL_DATES and not ended_early:
        raise Refused(f"only {len(dates)} of {FULL_DATES} dates are logged, and the test was not declared ended")
    if not dates or today <= _window_end(dates[-1], PRIMARY_DAYS):
        raise Refused("the last 21-day window has not closed")

    prices, missing = {"SPY": outcomes.fetch("SPY", dates[0], today)}, {}
    for ticker in sorted({c.ticker for c in cases} - {"SPY"}):
        try:
            prices[ticker] = outcomes.fetch(ticker, dates[0], today)
        except outcomes.MissingPrice as exc:
            missing[ticker] = str(exc)
    results, gains, notes = {}, {}, {}
    for days in (PRIMARY_DAYS, SECONDARY_DAYS):
        if today <= _window_end(dates[-1], days):
            continue
        found, gone = {}, list(dropped)
        for case in cases:
            key = (case.date, case.ticker)
            try:
                if case.ticker in missing:
                    raise outcomes.MissingPrice(missing[case.ticker])
                found[key], note = outcomes.excess(prices[case.ticker], prices["SPY"], case.date, days)
            except outcomes.MissingPrice as exc:
                gone.append({"date": case.date, "ticker": case.ticker, "reason": str(exc)})
                continue
            if note:
                notes[key] = note
        used = [c for c in cases if (c.date, c.ticker) in found]
        results[days] = {**judge(used, found, gone, multiplier), "used": used, "gone": gone}
        gains[days] = found
    kept = {"prices": {t: asdict(p) for t, p in prices.items()},
            "gain_over_spy": {str(d): {" ".join(k): v for k, v in found.items()} for d, found in gains.items()},
            "delisted": {" ".join(k): note for k, note in notes.items()}}
    (root / "outcomes.json").write_text(json.dumps(kept, indent=1), encoding="utf-8")
    return results, render(results, gains, notes)


def _percent(value: float) -> str:
    return f"{value:+.2%}"


def _range(seen: dict) -> str:
    return f"{_percent(seen['low'])} to {_percent(seen['high'])}"


def render(results: dict, gains: dict, notes: dict) -> str:
    """Pass or fail first, then each simpler arm, agreement, blocked buys and what was dropped."""
    main, later = results[PRIMARY_DAYS], results.get(SECONDARY_DAYS)
    lines = ["# Evaluation result", ""]
    for output, name in (("rating", "Agents' rating"), ("verdict", "Python verdict")):
        seen, extra = main[output], ""
        if seen["outcome"] == "PASS" and later and later[output]["against"]["SPY"]["mean"] < 0:
            extra = " at 21 days, not confirmed at 63"
        why = f" ({'; '.join(seen['why'])})" if seen["why"] else ""
        lines += [f"**{name}: {seen['outcome']}{extra}**{why}", ""]
    lines += [f"{main['cases']} cases on {main['dates']} dates; {main['dropped']} dropped. Gains are per slot over the "
              f"holding period, after {COST_PER_BUY:.2%} a buy. Intervals use {main['multiplier']:g} standard errors.", ""]
    for days, result in results.items():
        rows = [(OUTPUTS[o], arm, _percent(seen["mean"]), _range(seen)) for o in ("rating", "verdict")
                for arm, seen in (*result[o]["against"].items(),
                                  *((f"{arm} (for information only)", s) for arm, s in result[o]["information"].items()))]
        rows += [(OUTPUTS[o], f"SPY, at {2 * COST_PER_BUY:.2%} a buy", _percent((s := result[o]["against_at_double_cost"])["mean"]),
                  _range(s)) for o in ("rating", "verdict")]
        lines += [f"## {days} trading days" + ("" if days == PRIMARY_DAYS else " (a description, not a test)"), "",
                  *table(("Output", "Against", "Average gain", "Interval"), rows), ""]
    if later is None:
        lines += ["## 63 trading days", "", "The last window has not closed yet.", ""]
    lines += [*_information(main["used"], gains[PRIMARY_DAYS]), "## Agreement between repeats", "",
              *agreement_lines(main["used"]), "", *blocked_lines(main["used"])]
    if notes:
        lines += ["## Delisted during the window", "",
                  *table(("Date", "Ticker", "What was done"), [(*key, note) for key, note in notes.items()]), ""]
    return "\n".join([*lines, *dropped_lines(main["gone"])])


def _information(cases: list[Case], found: dict) -> list[str]:
    """The average outcome behind every answer. It decides nothing."""
    rows = []
    answers = {name: [(a, found[c.date, c.ticker]) for c in cases for a in getattr(c, output)]
               for output, name in OUTPUTS.items()}
    answers["Single call after the Python rules"] = [
        (s["rules_verdict"], found[c.date, c.ticker]) for c in cases for s in c.singles if "rules_verdict" in s]
    for name, pairs in answers.items():
        for answer in sorted({a for a, _ in pairs}):
            gains = [g for a, g in pairs if a == answer]
            rows.append((name, answer, len(gains), _percent(float(np.mean(gains)))))
    return ["## Average gain over SPY by answer, before costs", "", "For information only.", "",
            *table(("Output", "Answer", "Runs", "Average gain, 21 days"), rows), ""]
