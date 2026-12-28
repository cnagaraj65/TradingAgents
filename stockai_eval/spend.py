"""What each LLM call cost, and a cap that refuses the call that could pass it."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import anthropic
from langchain_core.callbacks import BaseCallbackHandler

# US dollars per million tokens: input, output, cached input read. Anthropic's pricing page, 2026-12-27.
# Haiku's cached rate was not checked and the system does not cache there, so it is charged in full.
PRICES = {"claude-sonnet-5-6": (2.00, 10.00, 0.10), "claude-haiku-5-5": (0.10, 0.50, 0.10)}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, (0.50, 2.50, 0.50))}   # beyond this many input tokens


class CapReached(anthropic.AnthropicError):
    """The next call could take the stage past its cap, so it was not made.

    An AnthropicError, because the SDK takes any other error raised while it sends for a lost
    connection and tries again.
    """


def _rates(model: str, tokens: float) -> tuple[float, float, float]:
    if model not in PRICES:
        raise ValueError(f"no price is known for {model!r}, so its cost cannot be capped")
    limit, long_rates = LONG_PROMPT.get(model, (float("inf"), None))
    return long_rates if tokens > limit else PRICES[model]


def cost(model: str, usage: dict) -> float:
    """US dollars for one call, from LangChain's usage, whose input count includes cached tokens."""
    details = usage.get("input_token_details") or {}
    read = details.get("cache_read") or 0
    short = (details.get("cache_creation") or 0) + (details.get("ephemeral_5m_input_tokens") or 0)
    long = details.get("ephemeral_1h_input_tokens") or 0
    price_in, price_out, price_read = _rates(model, usage["input_tokens"])
    plain = usage["input_tokens"] - read - short - long
    return (plain * price_in + read * price_read + short * price_in * 1.25 + long * price_in * 2
            + usage["output_tokens"] * price_out) / 1e6


def read_ledger(path: Path) -> list[dict]:
    """Every call in a stage's file. One that was started and has no end, because its run was
    killed, is charged at what was set aside for it: nobody knows whether it was billed."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    calls, started = [], {}
    for line in text[:text.rfind("\n") + 1].splitlines():      # a last line without its end was cut short
        entry = json.loads(line)
        if "held" in entry:
            started[entry["id"]] = entry
        else:
            started.pop(entry["id"], None)
            calls.append(entry)
    return calls + [{**entry, "usd": entry["held"], "note": "interrupted, charged at the allowance"}
                    for entry in started.values()]


class Ledger:
    """Every call of a stage and the money that may still be spent. The file gets one JSON line
    when a call's money is set aside, before the call, and one when its cost is known."""

    def __init__(self, path: Path, cap: float):
        self.path, self.cap = Path(path), cap
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.spent = sum(call["usd"] for call in read_ledger(self.path))
        if self.path.exists():      # drop a line cut short, or the next one would be joined to it
            with open(self.path, "r+b") as handle:
                handle.truncate(handle.read().rfind(b"\n") + 1)
        self.refused = False
        self._open: dict = {}           # run id: (id in the file, model, label, allowance)
        self._lock = threading.Lock()

    def start(self, run_id, model: str, label: str, characters: int, max_tokens: int) -> None:
        """Set aside the most a call can cost: its prompt, and a reply of ``max_tokens``."""
        tokens = characters / 3
        price_in, price_out, _ = _rates(model, tokens)
        allowance = (tokens * price_in * 1.25 + max_tokens * price_out) / 1e6
        with self._lock:
            self._reserve(run_id, model, label, allowance)

    def retry(self, run_id) -> None:
        """The same request goes out again after one that was not answered, which may be billed too."""
        with self._lock:
            if run_id in self._open:
                _, model, label, allowance = self._open[run_id]
                self._close(run_id, None, allowance, "no answer, charged at the allowance; the SDK tried again")
                self._reserve(run_id, model, label, allowance)

    def finish(self, run_id, usage: dict | None = None, billed: bool = True, note: str = "") -> None:
        with self._lock:
            if run_id in self._open:
                _, model, _, allowance = self._open[run_id]
                self._close(run_id, usage, cost(model, usage) if usage else allowance if billed else 0.0, note)

    # These three are called with the lock held.

    def _reserve(self, run_id, model: str, label: str, allowance: float) -> None:
        waiting = sum(held for *_, held in self._open.values())
        # One refusal ends the evening: the case is lost, so its other repeats stop as well.
        if self.refused or self.spent + waiting + allowance > self.cap:
            self.refused = True
            raise CapReached(f"${self.spent:.2f} spent and ${waiting:.2f} in progress; "
                             f"another call could pass the cap of ${self.cap:g}")
        entry = uuid4().hex
        self._append({"id": entry, "label": label, "model": model, "held": allowance})
        self._open[run_id] = (entry, model, label, allowance)

    def _close(self, run_id, usage: dict | None, usd: float, note: str) -> None:
        entry, model, label, _ = self._open.pop(run_id)
        self.spent += usd
        details = (usage or {}).get("input_token_details") or {}
        self._append({"id": entry, "label": label, "model": model,
                      "input": usage and usage["input_tokens"], "output": usage and usage["output_tokens"],
                      "cached": details.get("cache_read"), "usd": usd, "note": note})

    def _append(self, line: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **line}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


class Meter(BaseCallbackHandler):
    """Reports one repeat's calls to the ledger, under ``label``.

    LangChain announces a call once, however often the SDK then sends it. So the model must also
    use this meter's ``http_client``, which sees every request.
    """

    raise_error = True      # LangChain only logs a handler's error otherwise, and the call would go out

    def __init__(self, ledger: Ledger, label: str = ""):
        self.ledger, self.label = ledger, label
        self._call = threading.local()      # the call this thread is making: analysts work side by side

    def http_client(self, **options) -> anthropic.DefaultHttpxClient:
        return anthropic.DefaultHttpxClient(
            event_hooks={"request": [self._on_request], "response": [self._on_response]}, **options)

    def _on_request(self, request) -> None:
        if self._call.unanswered:
            self.ledger.retry(self._call.run_id)
        self._call.unanswered = True

    def _on_response(self, response) -> None:
        if response.status_code >= 400:     # an error the API answered with is not billed
            self._call.unanswered = False

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        settings, metadata = kwargs.get("invocation_params") or {}, metadata or {}
        model = settings.get("model") or metadata.get("ls_model_name") or ""
        max_tokens = settings.get("max_tokens") or metadata.get("ls_max_tokens")
        if not max_tokens:
            raise ValueError(f"no max_tokens is set for {model!r}, so its cost cannot be capped")
        size = sum(len(str(m.content)) for batch in messages for m in batch) + len(str(settings.get("tools") or ""))
        self.ledger.start(run_id, model, self.label, size, max_tokens)
        self._call.run_id, self._call.unanswered = run_id, False

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = getattr(response.generations[0][0].message, "usage_metadata", None)
        self.ledger.finish(run_id, usage, note="" if usage else "usage missing, charged at the allowance")

    def on_llm_error(self, error, *, run_id, **kwargs):
        # An error the API answered with is not billed. Without an answer nobody knows.
        status = getattr(error, "status_code", None)
        note = f"error {status}, not billed" if status else f"no answer ({type(error).__name__}), charged at the allowance"
        self.ledger.finish(run_id, billed=status is None, note=note)
