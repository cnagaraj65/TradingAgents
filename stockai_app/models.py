"""The Claude models the app offers. This is the only place that decides the list."""

# Model ID: (name, price per million tokens), in the order shown. Prices are from Anthropic's page
# on 2026-12-28; Haiku's are for prompts up to 100,000 tokens, and longer ones cost more.
# Sonnet 5.6 and Haiku 5.5 have real runs behind them. Opus 5.6 and Fable 5.2 passed a small paid check
# on 2026-12-28 (one tool call and one structured reply each) but have no full run behind them yet.
OFFERED = {
    "claude-sonnet-5-6": ("Claude Sonnet 5.6", "$2 in / $10 out"),
    "claude-opus-5-6": ("Claude Opus 5.6", "$4 in / $20 out"),
    "claude-fable-5-2": ("Claude Fable 5.2", "$8 in / $40 out"),
    "claude-haiku-5-5": ("Claude Haiku 5.5", "from $0.10 in / $0.50 out"),
}

# What each box falls back to when stockai_config.py names a model that is not offered.
DEFAULTS = {"deep_think_llm": "claude-sonnet-5-6", "quick_think_llm": "claude-haiku-5-5"}


def label(model: str) -> str:
    """The name and price shown for a model ID."""
    name, price = OFFERED[model]
    return f"{name} ({price})"
