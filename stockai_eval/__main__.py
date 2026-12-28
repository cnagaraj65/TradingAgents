"""python -m stockai_eval run|check|score. Only ``run --spend`` makes paid LLM calls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stockai_config import PROJECT_DIR, STOCKAI_CONFIG
from stockai_eval import score
from stockai_eval.cases import load_cases
from stockai_eval.logger import Refused, log_date
from stockai_eval.report import report
from stockai_eval.settings import CALLS_PER_CASE, CASE_COST, REPEATS, STAGES
from stockai_eval.version import NotFrozen
from tradingagents.dataflows.errors import VendorError
from tradingagents.dataflows.files import locked

HOME = Path(PROJECT_DIR) / "evaluation_runs"


def _spend(root: Path) -> tuple[float, list[str]]:
    """What a stage cost, in total and for each kind of work."""
    path = root / "spend.jsonl"
    calls = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    work: dict[str, float] = {}
    for call in calls:
        work[call["label"]] = work.get(call["label"], 0.0) + call["usd"]
    kinds = {"full run": [v for k, v in work.items() if " r" in k], "single call": [v for k, v in work.items() if " single" in k]}
    lines = [f"- {len(costs)} {kind}s, ${sum(costs) / len(costs):.3f} on average, ${max(costs):.3f} at most"
             for kind, costs in kinds.items() if costs]
    if unsure := [c for c in calls if "allowance" in c["note"]]:
        lines.append(f"- {len(unsure)} calls gave no usage; ${sum(c['usd'] for c in unsure):.2f} was charged for them as an estimate")
    return sum(work.values()), lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stockai_eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "check"):
        command = commands.add_parser(name)
        command.add_argument("--stage", choices=sorted(STAGES), required=True)
        if name == "run":
            command.add_argument("--spend", action="store_true", help="make the paid calls; only after approval")
    command = commands.add_parser("score")
    command.add_argument("--repeats", type=int, choices=(1, REPEATS), default=REPEATS)
    command.add_argument("--ended-early", action="store_true")
    command.add_argument("--multiplier", type=float, help="from docs/evaluation_support/calib.py, for fewer dates")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")    # a Windows console cannot print every company's name

    try:
        if args.command == "score":
            _, text = score.run(HOME / STAGES["2"].folder, repeats=args.repeats, multiplier=args.multiplier,
                                ended_early=args.ended_early)
            (HOME / STAGES["2"].folder / "result.md").write_text(text, encoding="utf-8")
            print(text)
            return 0
        stage = STAGES[args.stage]
        root = HOME / stage.folder
        if args.command == "run" and not args.spend:
            low, high = (stage.tickers * each for each in CASE_COST)
            print(f"Stage {stage.name}: {stage.tickers} tickers today, about {stage.tickers * CALLS_PER_CASE} paid calls, "
                  f"about ${low:.2f} to ${high:.2f}. The cap for the stage is ${stage.cap:g}.\n"
                  "Nothing was run. Add --spend once this stage is approved.")
            return 0
        if args.command == "run":
            date = log_date(stage, root, STOCKAI_CONFIG)
            print(f"Logged {date}.")
        if not (root / "manifest.json").exists():
            raise Refused("nothing has been logged for this stage")
        with locked(root / "logger", wait=False) as free:
            if not free:
                raise Refused("this stage is being logged right now")
            cases, dropped = load_cases(root)
            spent, lines = _spend(root)
        text = "\n".join([report(cases, dropped, spent, stage.dates, judge=stage.weekly), "## Cost", "",
                          *(lines or ["Nothing was spent."]), ""])
        (root / "report.md").write_text(text, encoding="utf-8")
        print(text)
        return 0
    except (Refused, score.Refused, NotFrozen, VendorError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
