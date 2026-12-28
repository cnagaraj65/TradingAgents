"""Keep each vendor answer on disk and serve it again, so that repeated runs read the same data.

Off unless a caller opens ``recording``: without it every function here only calls the vendor.
Inside it, the first answer to a request is written to the recorder's folder and served to every
later reader that makes the same request, in this process or another. A VendorError is an answer
too: a repeat must not get data that another one was told is missing. Any other exception is not
kept. LangGraph carries the context into tool calls, as it does the run's config.
"""

import functools
import inspect
import io
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

import pandas as pd

from tradingagents.dataflows import errors
from tradingagents.dataflows.files import replace_file

_READS = "reads.jsonl"


def _encode(value) -> dict:
    if isinstance(value, pd.DataFrame):
        return {"type": "table", "value": value.to_csv(index=False)}
    return {"type": "json", "value": value}


def _encode_error(exc: errors.VendorError) -> dict:
    if isinstance(exc, errors.NoMarketDataError):
        return {"type": "error", "error": "NoMarketDataError", "value": [exc.symbol, exc.canonical, exc.detail]}
    known = next(c for c in type(exc).__mro__ if c.__module__ == errors.__name__)
    return {"type": "error", "error": known.__name__, "value": [str(exc)]}


def _decode(entry: dict):
    if entry["type"] == "error":
        raise getattr(errors, entry["error"])(*entry["value"])
    if entry["type"] == "table":
        return pd.read_csv(io.StringIO(entry["value"]), float_precision="round_trip")
    return entry["value"]


class Recorder:
    """The answers kept in one folder, and which reader was given which."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._busy: dict[str, threading.Lock] = {}
        self._load()

    def _load(self) -> None:
        kept = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.folder.glob("*.json"))]
        self._answers = {entry["key"]: entry for entry in kept}
        reads = self.folder / _READS
        lines = reads.read_text(encoding="utf-8").splitlines() if reads.exists() else []
        self._reads = {tuple(json.loads(line)) for line in lines}

    def fetch(self, reader: str, kind: str, request, ask: Callable):
        key = json.dumps([kind, request], sort_keys=True, default=str)
        with self._lock:
            busy = self._busy.setdefault(key, threading.Lock())
        with busy:      # repeats that ask at once wait for one request
            entry = self._answers.get(key)
            if entry is None:
                try:
                    answer = _encode(ask())
                except errors.VendorError as exc:
                    answer = _encode_error(exc)
                entry = self._keep({"key": key, "kind": kind, "request": json.loads(key)[1],
                                    "fetched": datetime.now().isoformat(timespec="seconds"), **answer})
        self._note(reader, key)
        return _decode(entry)

    def _keep(self, entry: dict) -> dict:
        # Written and read back, so that the first reader gets what the others will.
        text = json.dumps(entry, ensure_ascii=False, indent=1, default=str)
        with self._lock:
            path = self.folder / f"{len(self._answers) + 1:03d}-{entry['kind']}.json"
            replace_file(path, lambda temp: Path(temp).write_text(text, encoding="utf-8"))
            self._answers[entry["key"]] = json.loads(text)
        return self._answers[entry["key"]]

    def _note(self, reader: str, key: str) -> None:
        with self._lock:
            if (reader, key) not in self._reads:
                self._reads.add((reader, key))
                with open(self.folder / _READS, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps([reader, key]) + "\n")

    def read_by(self, reader: str) -> list[dict]:
        """The answers ``reader`` was given, each once, in a fixed order."""
        return [self._answers[key] for who, key in sorted(self._reads) if who == reader]

    def forget(self) -> None:
        """Drop everything kept, before any reader depends on it."""
        for path in self.folder.iterdir():
            path.unlink()
        self._load()


_current: ContextVar[tuple[Recorder, str] | None] = ContextVar("tradingagents_recorder", default=None)


@contextmanager
def recording(recorder: Recorder, reader: str) -> Iterator[None]:
    """Serve every vendor request made inside the block through ``recorder``, on behalf of ``reader``."""
    token = _current.set((recorder, reader))
    try:
        yield
    finally:
        _current.reset(token)


def fetch(kind: str, request, ask: Callable):
    """``ask()``, or the answer kept for the same ``request`` when a recorder is open."""
    current = _current.get()
    if current is None:
        return ask()
    recorder, reader = current
    return recorder.fetch(reader, kind, request, ask)


def recorded(kind: str, leave_out: tuple[str, ...] = ()):
    """Pass a vendor function through ``fetch``; arguments in ``leave_out`` do not tell requests apart."""
    def wrap(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*args, **kwargs):
            if _current.get() is None:
                return function(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            request = {k: v for k, v in bound.arguments.items() if k not in leave_out}
            return fetch(kind, request, lambda: function(*args, **kwargs))
        return call
    return wrap
