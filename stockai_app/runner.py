"""One analysis at a time, on a worker thread.

The worker writes to its Run and to nothing else; the page reads the Run when it
redraws. A failed run is not started again here: the LLM client has already used
its own retries, and the checkpoint keeps the finished agents for a resume.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from stockai_config import STOCKAI_CONFIG
from tradingagents.graph.analyst_execution import ANALYST_NODE_SPECS
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.portfolio import PortfolioContext, load_portfolio

logger = logging.getLogger(__name__)

# The graph's steps in the order they work; those in one group work together.
_STAGES = (
    ("Price Check",),
    (*(spec.agent_node for spec in ANALYST_NODE_SPECS.values()), "Memory Log"),
    ("Bull Researcher",), ("Bear Researcher",), ("Research Manager",), ("Trader",),
    ("Aggressive Analyst",), ("Conservative Analyst",), ("Neutral Analyst",), ("Portfolio Manager",),
)
_STAGE = {agent: i for i, stage in enumerate(_STAGES) for agent in stage}
AGENTS = tuple(_STAGE)

WAITING, RUNNING, DONE, FAILED = "waiting", "running", "done", "failed"
SAVED = "done in an earlier attempt"
NOT_RUN = "not run"


class RunActiveError(RuntimeError):
    """A run was asked for while another one is active."""


@dataclass(frozen=True)
class RunRequest:
    """What a run was asked to do; a resume repeats it exactly, so it finds its checkpoint."""

    ticker: str
    trade_date: str
    analysts: tuple[str, ...]
    config: dict
    portfolio: PortfolioContext | None = None
    portfolio_name: str | None = None


class Run:
    """One analysis and its attempts."""

    def __init__(self, request: RunRequest):
        self.request = request
        self.started_at = datetime.now()
        self.seconds = 0.0          # time spent working, over all attempts
        self.attempts = 0
        self.active = False
        self.thread: threading.Thread | None = None
        self.settings: dict = {}
        self.final_state: dict | None = None
        self.rating: str | None = None
        self.error: str | None = None
        self._lock = threading.Lock()
        self._status: dict[str, str] = {}

    def progress(self) -> list[tuple[str, str]]:
        """Every agent and where it stands, in working order."""
        with self._lock:
            status = dict(self._status)
        skipped = {spec.agent_node for key, spec in ANALYST_NODE_SPECS.items()
                   if key not in self.request.analysts}
        reached = max((_STAGE[agent] for agent in status), default=-1)

        def standing(agent: str) -> str:
            if agent in skipped:
                return NOT_RUN
            # Later agents have worked, so the checkpoint already held this one.
            return status.get(agent) or (SAVED if _STAGE[agent] < reached else WAITING)

        return [(agent, standing(agent)) for agent in AGENTS]

    def _mark(self, agent: str, status: str) -> None:
        with self._lock:
            self._status[agent] = status

    def _begin(self) -> None:
        self.attempts += 1
        self.error = None
        self.active = True
        with self._lock:            # what finished is in the checkpoint; the rest starts over
            self._status = {a: s for a, s in self._status.items() if s == DONE}

    def _work(self) -> None:
        began = time.monotonic()
        request = self.request
        error = "The run ended without a result."
        try:
            graph = TradingAgentsGraph(selected_analysts=list(request.analysts), config=deepcopy(request.config))
            self.settings = graph.run_settings()
            self.final_state, self.rating = graph.propagate(
                request.ticker, request.trade_date, portfolio=request.portfolio, callbacks=[_Progress(self)])
            error = None
        except Exception as exc:
            logger.exception("The run for %s on %s failed", request.ticker, request.trade_date)
            error = f"{type(exc).__name__}: {exc}"
        finally:
            self.seconds += time.monotonic() - began
            self.error = error
            self.active = False     # last: the page reads the rest once this is off


class _Progress(BaseCallbackHandler):
    """Marks an agent on its Run as its graph step starts, finishes or fails."""

    def __init__(self, run: Run):
        self._run = run
        self._steps: dict = {}

    def on_chain_start(self, serialized, inputs, *, run_id, name=None, **kwargs):
        if name in _STAGE:
            self._steps[run_id] = name
            self._run._mark(name, RUNNING)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        if agent := self._steps.pop(run_id, None):
            self._run._mark(agent, DONE)

    def on_chain_error(self, error, *, run_id, **kwargs):
        if agent := self._steps.pop(run_id, None):
            self._run._mark(agent, FAILED)


_start_lock = threading.Lock()
_active: Run | None = None


def active_run() -> Run | None:
    """The run working now, whichever browser tab started it."""
    run = _active
    return run if run is not None and run.active else None


def start(request: RunRequest, resume: Run | None = None) -> Run:
    """Start a run, or the next attempt of a failed one, and return at once.

    Raises RunActiveError while a run is active anywhere in this process: the
    package keeps its settings process-wide, and each run is paid for.
    """
    global _active
    with _start_lock:
        if active_run() is not None:
            raise RunActiveError("A run is already active. Wait for it to finish.")
        run = resume or Run(request)
        run._begin()
        run.thread = threading.Thread(target=run._work, name="trading-agents-run", daemon=True)
        try:
            run.thread.start()
        except RuntimeError:
            run.active = False
            raise
        _active = run
        return run


def build_config(deep_model: str, quick_model: str, debate_rounds: int) -> dict:
    """StockAI's settings with the choices made on screen."""
    return {
        **deepcopy(STOCKAI_CONFIG),
        "deep_think_llm": deep_model,
        "quick_think_llm": quick_model,
        "max_debate_rounds": debate_rounds,
    }


def read_portfolio(name: str, data: bytes) -> PortfolioContext:
    """The portfolio in an uploaded file, read by the package's loader; ValueError if it is not usable."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "portfolio.json"
        path.write_bytes(data)
        try:
            return load_portfolio(path)
        except ValueError as exc:
            raise ValueError(str(exc).replace(str(path), name)) from exc
