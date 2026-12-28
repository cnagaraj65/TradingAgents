"""What may be looked at before any outcome is: agreement, blocked buys, dropped cases and cost.

It has no way to a price, and stays that way: a test reads its imports.
"""

from __future__ import annotations

from collections import Counter

from stockai_eval.cases import NOT_EXPLAINED, Case, is_buy
from tradingagents.agents import verdict as rules

OUTPUTS = {"rating": "Agents' rating", "verdict": "Python verdict", "single": "Single call"}
# Mark c compares like with like: a rating with a rating, and a verdict with a verdict.
_COUNTERPART = {"rating": ("single", "the single call's rating"),
                "verdict": ("single_verdict", "the single call's verdict after the same rules")}
NO_CASES = "no cases with a buy, so there is no share"
_VETO_RESULTS = (("Accepted", rules.ACCEPTED), ("Data conflicts", rules.CONFLICT), ("Warning only", rules.WARNING_ONLY),
                 ("Not accepted", rules.NOT_ACCEPTED), ("Could not be read", rules.UNREAD))


def table(head: tuple, rows: list[tuple]) -> list[str]:
    return [f"| {' | '.join(str(x) for x in row)} |" for row in (head, ("---",) * len(head), *rows)]


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "no cases"


def _buys(case: Case, output: str) -> list[bool]:
    return [is_buy(answer) for answer in getattr(case, output)]


def stop_signs(cases: list[Case]) -> list[dict]:
    """The plan's marks a, b and c, each with its counts. Whole numbers are compared, so a mark is exact."""
    found = []

    def add(mark: str, output: str, stop: bool, counts: str, share: str) -> None:
        found.append({"mark": mark, "output": output, "stop": stop, "counts": counts, "share": share})

    for output in ("rating", "verdict"):
        some = [buys for case in cases if any(buys := _buys(case, output))]
        full = sum(all(buys) for buys in some)
        add("a", output, 2 * full < len(some), f"{full} of {len(some)} cases with at least one buy" if some else NO_CASES,
            _share(full, len(some)))
    answers = [buy for case in cases for buy in _buys(case, "verdict")]
    add("b", "verdict", 20 * sum(answers) < len(answers), f"{sum(answers)} buys in {len(answers)} runs",
        f"{sum(answers) / len(answers):.1%}" if answers else "no cases")
    for output, (counterpart, _) in _COUNTERPART.items():
        pairs = [pair for case in cases for pair in zip(_buys(case, output), _buys(case, counterpart), strict=True)]
        same, either, both = (sum(a == b for a, b in pairs), sum(a or b for a, b in pairs), sum(a and b for a, b in pairs))
        counts = f"{same} of {len(pairs)} pairs agree; " + (
            f"{both} of {either} pairs with a buy agree" if either else NO_CASES)
        add("c", output, 10 * same > 9 * len(pairs) and 2 * both > either, counts,
            f"{_share(same, len(pairs))}; {_share(both, either)}")
    return found


def fleiss_kappa(answers: list[list[str]]) -> float | None:
    """Agreement beyond chance, 1 at most; None when every answer is the same one."""
    raters = len(answers[0])
    counts = [Counter(row) for row in answers]
    totals = sum(counts, Counter())
    chance = sum((n / (raters * len(answers))) ** 2 for n in totals.values())
    if raters < 2 or chance == 1:
        return None
    seen = sum((sum(n * n for n in row.values()) - raters) / (raters * (raters - 1)) for row in counts) / len(counts)
    return (seen - chance) / (1 - chance)


def agreement_lines(cases: list[Case]) -> list[str]:
    rows = []
    for output, name in OUTPUTS.items():
        answers = [getattr(case, output) for case in cases]
        kappa = fleiss_kappa(answers)
        same, alike = sum(len(set(a)) == 1 for a in answers), sum(len(set(_buys(c, output))) == 1 for c in cases)
        rows.append((name, f"{same} of {len(cases)}", f"{alike} of {len(cases)}",
                     "not defined" if kappa is None else f"{kappa:.2f}"))
    return table(("Output", "Same answer every time", "Same buy or not buy every time", "Fleiss' kappa"), rows)


def blocked_lines(cases: list[Case]) -> list[str]:
    """Which rule, veto or conflict stood in the way of each buy, and what the vetoes came to."""
    wanted = [(case, n, run) for case in cases for n, run in enumerate(case.runs) if is_buy(case.rating[n])]
    blocked = [(case, n, run.get("blocked_by") or [NOT_EXPLAINED]) for case, n, run in wanted
               if not is_buy(case.verdict[n])]
    every = Counter(why for _, _, reasons in blocked for why in reasons)
    alone = Counter(reasons[0] for _, _, reasons in blocked if len(reasons) == 1)
    runs = [run for case in cases for run in case.runs]
    vetoes = Counter(veto["result"] for run in runs for veto in run.get("vetoes", []))
    lines = ["## Blocked buys", "", f"{len(blocked)} of {len(wanted)} buys were blocked, counted per run.", ""]
    if blocked:
        lines += [*table(("Blocked by", "Buys it blocked", "Of these, the only block"),
                         [(why, n, alone[why]) for why, n in every.most_common()]), ""]
    lines += ["## Vetoes, warnings and data conflicts", "", "Counted over all runs, whatever the rating.", "",
              *table(("What", "Count"), [("Vetoes raised", vetoes.total()),
                                         *((name, vetoes[result]) for name, result in _VETO_RESULTS),
                                         ("Warnings shown", sum(len(run.get("warnings", [])) for run in runs))]), ""]
    if blocked:
        lines += ["### Every blocked buy", "",
                  *table(("Date", "Ticker", "Repeat", "Rating", "Verdict", "Blocked by"),
                         [(c.date, c.ticker, n + 1, c.rating[n], c.verdict[n], "; ".join(why)) for c, n, why in blocked]), ""]
    return lines


def dropped_lines(dropped: list[dict]) -> list[str]:
    if not dropped:
        return ["## Dropped cases", "", "None.", ""]
    return [f"## Dropped cases: {len(dropped)}", "",
            *table(("Date", "Ticker", "Reason"), [(d["date"], d["ticker"], d["reason"]) for d in dropped]), ""]


def report(cases: list[Case], dropped: list[dict], spent: float, dates: int, judge: bool = True) -> str:
    """The report for a stage of ``dates`` dates. The marks are judged once, after the last of them."""
    logged = {c.date for c in cases} | {d["date"] for d in dropped}
    head = [f"{len(cases)} complete cases, {len(dropped)} dropped, on {len(logged)} of {dates} dates. "
            f"${spent:.2f} spent. No price outcome was read.", ""]
    title = ["# Evaluation: agreement, blocked buys and cost", ""]
    if judge and len(logged) < dates:
        return "\n".join([*title, f"**Not finished: {len(logged)} of {dates} dates.** The stop signs are looked at once, "
                          "after the last date.", "", *head, *dropped_lines(dropped)])
    if not cases:
        return "\n".join([*title, "**No complete case.**", "", *head, *dropped_lines(dropped)])
    signs = stop_signs(cases)
    if not judge:
        decision = "**Pilot: the stop signs are not judged.** The counts only show that they can be worked out."
    elif hit := [f"{s['mark']} ({OUTPUTS[s['output']]})" for s in signs if s["stop"]]:
        decision = f"**STOP the whole test**: mark {', mark '.join(hit)}."
    else:
        decision = "**No stop sign.** This does not approve Stage 3."
    meaning = {"a": "All repeats buy, of cases with a buy. Stop below 50%.", "b": "Verdict buys. Stop below 5%.",
               "c": "Same buy or not buy as {}. Stop above 90% and above 50%."}
    rows = [(s["mark"], OUTPUTS[s["output"]], meaning[s["mark"]].format(_COUNTERPART[s["output"]][1]), s["counts"], s["share"],
             "-" if not judge else "yes" if s["stop"] else "no") for s in signs]
    return "\n".join([
        *title, decision, "", *head, "## Stop signs", "",
        "With so few cases these are rough stop signs, not proof.", "",
        *table(("Mark", "Output", "What is counted", "Counts", "Share", "Stop?"), rows), "",
        "## Agreement between repeats", "", *agreement_lines(cases), "",
        *blocked_lines(cases), *dropped_lines(dropped)])
