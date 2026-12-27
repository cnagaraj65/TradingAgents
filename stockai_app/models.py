"""The Claude models the app offers. This is the only place that decides the list."""

import re

import anthropic

from stockai_config import STOCKAI_CONFIG


def available_models() -> tuple[list[str], str | None]:
    """The model IDs Anthropic's list-models endpoint returns, and a note when it could not be used.

    Listing models is not billed. If it fails, the two models in stockai_config.py are offered.
    """
    try:
        client = anthropic.Anthropic(timeout=10, max_retries=1)
        offered = [model.id for model in client.models.list(limit=1000)]
        if offered:
            return offered, None
        reason = "it was empty"
    except Exception as exc:
        reason = type(exc).__name__
    configured = [STOCKAI_CONFIG["deep_think_llm"], STOCKAI_CONFIG["quick_think_llm"]]
    return (list(dict.fromkeys(configured)),
            f"Anthropic's model list could not be read ({reason}). Offering the models in stockai_config.py.")


def index_of(configured: str, offered: list[str]) -> int | None:
    """Where the configured model is in the list, under its own name or its dated one."""
    dated = re.compile(re.escape(configured) + r"-\d{8}")
    for i, model in enumerate(offered):
        if model == configured or dated.fullmatch(model):
            return i
    return None
