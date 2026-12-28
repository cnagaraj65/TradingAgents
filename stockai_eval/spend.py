"""What each LLM call cost, and a cap that refuses the call that could pass it."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

# US dollars per million tokens: input, output, cached input read. Anthropic's pricing page, 2026-12-27.
# Haiku's cached rate was not checked and the system does not cache there, so it is charged in full.
PRICES = {"claude-sonnet-5-6": (2.00, 10.00, 0.10), "claude-haiku-5-5": (0.10, 0.50, 0.10)}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, (0.50, 2.50, 0.50))}   # beyond this many input tokens

# Set aside for a call until its usage is known: the largest reply so far was under 5,000 tokens.
REPLY_ALLOWANCE = 16_000


class CapReached(RuntimeError):
    """The next call could take the stage past its cap, so it was not made."""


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


class Ledger:
    """Every call of a stage, one JSON line each, and the money that may still be spent."""

    def __init__(self, path: Path, cap: float):
        self.path, self.cap = Path(path), cap
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        self.spent = sum(json.loads(line)["usd"] for line in lines)
        self.refused = False
        self._open: dict = {}           # run id: (model, label, allowance)
        self._lock = threading.Lock()

    def start(self, run_id, model: str, label: str, characters: int) -> None:
        tokens = characters / 3
        price_in, price_out, _ = _rates(model, tokens)
        allowance = (tokens * price_in * 1.25 + REPLY_ALLOWANCE * price_out) / 1e6
        with self._lock:
            waiting = sum(held for _, _, held in self._open.values())
            # One refusal ends the evening: the case is lost, so its other repeats stop as well.
            if self.refused or self.spent + waiting + allowance > self.cap:
                self.refused = True
                raise CapReached(f"${self.spent:.2f} spent and ${waiting:.2f} in progress; "
                                 f"another call could pass the cap of ${self.cap:g}")
            self._open[run_id] = (model, label, allowance)

    def finish(self, run_id, usage: dict | None = None, billed: bool = True, note: str = "") -> None:
        with self._lock:
            if run_id not in self._open:
                return
            model, label, allowance = self._open.pop(run_id)
            usd = cost(model, usage) if usage else allowance if billed else 0.0
            self.spent += usd
            details = (usage or {}).get("input_token_details") or {}
            line = {"time": datetime.now().isoformat(timespec="seconds"), "label": label, "model": model,
                    "input": usage and usage["input_tokens"], "output": usage and usage["output_tokens"],
                    "cached": details.get("cache_read"), "usd": usd, "note": note}
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(line) + "\n")


class Meter(BaseCallbackHandler):
    """Reports one repeat's calls to the ledger, under ``label``."""

    raise_error = True      # LangChain only logs a handler's error otherwise, and the call would go out

    def __init__(self, ledger: Ledger, label: str = ""):
        self.ledger, self.label = ledger, label

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        settings = kwargs.get("invocation_params") or {}
        model = settings.get("model") or (metadata or {}).get("ls_model_name") or ""
        size = sum(len(str(m.content)) for batch in messages for m in batch) + len(str(settings.get("tools") or ""))
        self.ledger.start(run_id, model, self.label, size)

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = getattr(response.generations[0][0].message, "usage_metadata", None)
        self.ledger.finish(run_id, usage, note="" if usage else "usage missing, charged at the allowance")

    def on_llm_error(self, error, *, run_id, **kwargs):
        # An error the API answered with is not billed. Without an answer nobody knows.
        status = getattr(error, "status_code", None)
        note = f"error {status}, not billed" if status else f"no answer ({type(error).__name__}), charged at the allowance"
        self.ledger.finish(run_id, billed=status is None, note=note)
