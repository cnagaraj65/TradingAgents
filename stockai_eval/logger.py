"""Log one evening: every drawn ticker, three times through the full system and three single calls.

A case is a folder, ``dates/<date>/<ticker>/``: the vendor answers all repeats shared, a record per
run and one per single call. A record is written before its run starts, so what was interrupted can
be told from what was never tried. Running the same evening again goes on where it stopped.
No outcome is read here.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd

from stockai_eval import single_call, universe
from stockai_eval.cases import CROSSED, DONE, FAILED, STARTED, run_record
from stockai_eval.settings import (
    ATTEMPTS,
    CLOSE_DELAY_MINUTES,
    LAST_START,
    PRIMARY_DAYS,
    REPEATS,
    Stage,
)
from stockai_eval.spend import CapReached, Ledger, Meter
from stockai_eval.version import describe_version
from tradingagents.agents import verdict as rules
from tradingagents.agents.context import resolve_instrument_identity
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.earnings import next_earnings
from tradingagents.dataflows.files import locked, replace_file
from tradingagents.dataflows.price_check import check_prices
from tradingagents.dataflows.price_facts import load_price_facts
from tradingagents.dataflows.prices import price_run
from tradingagents.dataflows.recording import Recorder, recording
from tradingagents.dataflows.sessions import NEW_YORK, hours, is_session
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.llm_clients import create_tier_client

logger = logging.getLogger(__name__)

CAP_REASON = "not finished: the spending cap was reached"
LATE_REASON = f"not started: later than {LAST_START}"


class Refused(RuntimeError):
    """The evening may not be logged, and nothing was run."""


class Dropped(RuntimeError):
    """The case cannot be used, for the reason given."""


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=1, default=str)
    replace_file(path, lambda temp: Path(temp).write_text(text, encoding="utf-8"))


def _check_moment(stage: Stage, now: datetime) -> str:
    """The decision date, once its session has closed."""
    day = pd.Timestamp(now.date())
    if not is_session(day):
        raise Refused(f"{day:%Y-%m-%d} is not a trading day")
    if stage.weekly:
        following = day + pd.Timedelta(days=1)
        while not is_session(following):
            following += pd.Timedelta(days=1)
        if following.isocalendar()[:2] == day.isocalendar()[:2]:
            raise Refused(f"{day:%Y-%m-%d} is not the last trading day of its week")
    ready = hours(day)[1] + pd.Timedelta(minutes=CLOSE_DELAY_MINUTES)
    if pd.Timestamp(now.timestamp(), unit="s", tz=NEW_YORK) < ready:
        raise Refused(f"the {day:%Y-%m-%d} session has not closed, or its bars are not in yet; "
                      f"start after {ready:%H:%M} New York time")
    return f"{day:%Y-%m-%d}"


def _check_stage(stage: Stage, root: Path, date: str, version: dict) -> None:
    manifest = root / "manifest.json"
    if manifest.exists():
        logged = json.loads(manifest.read_text(encoding="utf-8"))
        if logged["version"]["fingerprint"] != version["fingerprint"]:
            raise Refused("the tested version has changed since the first date: "
                          f"{logged['version']['fingerprint']} then, {version['fingerprint']} now")
    dates = {p.name for p in (root / "dates").glob("*")}
    if date not in dates and len(dates) >= stage.dates:
        raise Refused(f"all {stage.dates} dates of this stage are logged")


class _Evening:
    """What every case of one evening shares."""

    def __init__(self, stage, root, config, date, clock, pause, say):
        self.root, self.date, self.clock, self.pause, self.say = root, date, clock, pause, say
        self.ledger = Ledger(root / "spend.jsonl", stage.cap)
        self.config = {**deepcopy(config), "holding_period_days": PRIMARY_DAYS}
        self.limits = rules.verdict_limits(self.config.get("verdict"), self.config.get("fact_check"))
        self.meters = {n: Meter(self.ledger) for n in range(1, REPEATS + 1)}
        self.graphs: dict[int, TradingAgentsGraph] = {}

    def own_config(self, repeat: int) -> dict:
        """The settings of a repeat, with files of its own: a checkpoint is not keyed by run."""
        home = self.root / f"r{repeat}"
        home.mkdir(parents=True, exist_ok=True)
        return {**deepcopy(self.config), "results_dir": str(home / "results"), "data_cache_dir": str(home / "cache"),
                "memory_log_path": str(home / "memory.md")}

    def graph(self, repeat: int) -> TradingAgentsGraph:
        if repeat not in self.graphs:
            self.graphs[repeat] = TradingAgentsGraph(config=self.own_config(repeat), callbacks=[self.meters[repeat]],
                                                     http_client=self.meters[repeat].http_client())
        return self.graphs[repeat]

    # --- one case -------------------------------------------------------------------

    def log_case(self, symbol: str) -> None:
        folder = self.root / "dates" / self.date / symbol
        recorder = Recorder(folder / "inputs")
        try:
            facts, earnings, trend = self._inputs(symbol, recorder)
        except Dropped as exc:
            _write(folder / "case.json", {"date": self.date, "ticker": symbol, "dropped": str(exc)})
            self.say(f"  {symbol}: dropped, {exc}")
            return
        _write(folder / "case.json", {"date": self.date, "ticker": symbol, "trend": trend["result"] == rules.PASS,
                                      "trend_rule": trend, "earnings": earnings})

        def full(repeat: int) -> dict:
            self.meters[repeat].label = f"{self.date} {symbol} r{repeat}"
            return self._attempts(folder / f"r{repeat}.json", lambda: self._full_run(symbol, repeat, recorder))
        if not self.graphs:     # built one at a time: each sets the process-wide config
            for repeat in range(1, REPEATS + 1):
                self.graph(repeat)
        with ThreadPoolExecutor(REPEATS) as pool:
            runs = list(pool.map(full, range(1, REPEATS + 1)))
        if any(run["status"] != DONE for run in runs):
            self.say(f"  {symbol}: dropped, " + "; ".join(run["status"] for run in runs))
            return

        data = single_call.tool_text(recorder.read_by("r1"))
        for repeat in range(1, REPEATS + 1):    # one after the other, so the later ones read the cached prompt
            self._attempts(folder / f"single-{repeat}.json",
                           lambda n=repeat: self._single(symbol, n, data, facts, earnings))
        self.say(f"  {symbol}: " + ", ".join(f"{r['rating']} -> {r['verdict']}" for r in runs)
                 + f"; ${self.ledger.spent:.2f} spent so far")

    def _inputs(self, symbol: str, recorder: Recorder) -> tuple[dict, dict, dict]:
        """The prices, the earnings date and the trend rule, asked for before any paid call."""
        for attempt in range(ATTEMPTS):
            if attempt:         # nobody has read these answers yet, so they may be asked for again
                recorder.forget()
                self.pause(5)
            with tempfile.TemporaryDirectory() as cache, recording(recorder, "check"), \
                    run_config({**self.config, "data_cache_dir": cache}), price_run():
                check = check_prices(symbol, self.date)
                if check["problem"] or check["price_date"] != self.date:
                    problem = check["problem"] or f"no close for {self.date}: {check['note']}"
                    continue
                facts = load_price_facts(symbol, self.date)
                identity = resolve_instrument_identity(symbol)
                earnings = next_earnings(symbol, self.date, identity.get("quote_type"))
                trend = next(r for r in self._rules(facts, earnings, "Buy", {})["rules"] if r["rule"] == rules.TREND)
                if trend["result"] == rules.NOT_TESTED:
                    raise Dropped(f"the trend rule could not be tested: {trend['reason']}")
                return facts, earnings, trend
        raise Dropped(problem)

    def _rules(self, facts: dict, earnings: dict, rating: str, levels: dict) -> dict:
        return rules.decide({"original_rating": rating, "final_rating": rating, "trade_date": self.date,
                             "levels": levels, "earnings": earnings}, facts, self.limits)

    def _attempts(self, path: Path, work: Callable[[], dict]) -> dict:
        """Run ``work`` until it succeeds, at most ATTEMPTS times, all on the decision date."""
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "status": STARTED, "attempts": 0, "errors": []}
        while record["status"] == STARTED:
            now = self.clock()
            if f"{now:%Y-%m-%d}" != self.date:
                record.update(status=CROSSED, finished=now.isoformat(timespec="seconds"))
                record.setdefault("started", record["finished"])
            elif record["attempts"] >= ATTEMPTS:
                record.update(status=FAILED, finished=now.isoformat(timespec="seconds"))
            else:
                record.setdefault("started", now.isoformat(timespec="seconds"))
                record["attempts"] += 1
                _write(path, record)
                try:
                    result = work()
                except Exception as exc:
                    if self.ledger.refused:     # an agent may have passed the refusal on as its own error
                        raise CapReached(CAP_REASON) from exc
                    logger.warning("%s, attempt %d: %s", path.stem, record["attempts"], exc)
                    record["errors"].append(f"{type(exc).__name__}: {str(exc)[:300]}")
                    _write(path, record)
                    continue
                if self.ledger.refused:         # or have worked around it
                    raise CapReached(CAP_REASON)
                ended = self.clock()
                record.update(result, finished=ended.isoformat(timespec="seconds"),
                              status=DONE if f"{ended:%Y-%m-%d}" == self.date else CROSSED)
            _write(path, record)
        return record

    def _full_run(self, symbol: str, repeat: int, recorder: Recorder) -> dict:
        with recording(recorder, f"r{repeat}"):
            state, _ = self.graph(repeat).propagate(symbol, self.date)
        check = state.get("price_check") or {}
        if check.get("problem") or check.get("price_date") != self.date:
            raise RuntimeError(f"the run had no close for {self.date}: {check.get('problem') or check.get('note')}")
        return run_record(state)

    def _single(self, symbol: str, repeat: int, data: str, facts: dict, earnings: dict) -> dict:
        meter = Meter(self.ledger, f"{self.date} {symbol} single-{repeat}")
        llm = create_tier_client(self.config, "deep", callbacks=[meter], http_client=meter.http_client()).get_llm()
        answer = single_call.ask(llm, symbol, self.date, data)
        prices = {kind: getattr(answer, kind) for kind in ("entry", "stop", "target")}
        levels = {"action": "Buy", **{kind: {"value": value, "agent": "single call"} for kind, value in prices.items()}}
        rating = str(answer.rating.value)
        return {"rating": rating, "levels": prices, "reasons": answer.reasons,
                "rules_verdict": self._rules(facts, earnings, rating, levels)["verdict"]}


def log_date(stage: Stage, root: Path, config: dict, *, clock: Callable[[], datetime] = datetime.now,
             draw: Callable[[str, int], list[dict]] | None = None, version: Callable[[], dict] | None = None,
             pause: Callable[[float], None] = time.sleep, say: Callable[[str], None] = print) -> str:
    """Log today's cases of ``stage`` under ``root``. This makes paid LLM calls."""
    root = Path(root)
    now = clock()
    date = _check_moment(stage, now)
    tested = version() if version else describe_version(config)
    _check_stage(stage, root, date, tested)
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / "logger", wait=False) as mine:
        if not mine:
            raise Refused("another logger is already running for this stage")
        day = root / "dates" / date
        chosen = day / "universe.json"
        if not chosen.exists():
            draw = draw or (lambda d, n: universe.draw(root.parent / "market", d, n))
            _write(chosen, draw(date, stage.tickers))
        if not (root / "manifest.json").exists():
            _write(root / "manifest.json", {"stage": stage.name, "first_date": date, "version": tested})
        _write(day / "version.json", tested)
        (day / "stopped.json").unlink(missing_ok=True)

        evening, reason = _Evening(stage, root, config, date, clock, pause, say), ""
        for stock in json.loads(chosen.read_text(encoding="utf-8")):
            now = clock()
            if f"{now:%Y-%m-%d %H:%M}" > f"{date} {LAST_START}":
                reason = LATE_REASON
                break
            try:
                evening.log_case(stock["symbol"])
            except CapReached:
                reason = CAP_REASON
                break
        if reason:
            _write(day / "stopped.json", {"reason": reason})
            say(f"Stopped: {reason}")
    return date
