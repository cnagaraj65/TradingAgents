"""The backstop for agents that have no tools and write tool calls anyway.

Such an agent has no tool to run, so any result in its text is invented. Its prompt
tells it so (#1130); this catches the answer that ignores it. The step is taken once
more, and if the markup is still there the run ends in REVIEW (see ``fact_check``).
"""

import logging
import re
from collections.abc import Callable

logger = logging.getLogger(__name__)

_MARKUP = re.compile(
    r"<\s*/?\s*(?:\w+:)?(?:tool_calls?|tool_use|tool_results?|tool_responses?|"
    r"function_calls?|function_results?|invoke)\b", re.I
)

# Every agent without tools, and where its text is in the run's state.
_TEXT_OF = {
    "Sentiment Analyst": ("sentiment_report",),
    "Bull Researcher": ("investment_debate_state", "bull_history"),
    "Bear Researcher": ("investment_debate_state", "bear_history"),
    "Research Manager": ("investment_plan",),
    "Trader": ("trader_investment_plan",),
    "Aggressive Analyst": ("risk_debate_state", "aggressive_history"),
    "Conservative Analyst": ("risk_debate_state", "conservative_history"),
    "Neutral Analyst": ("risk_debate_state", "neutral_history"),
    "Portfolio Manager": ("final_trade_decision",),
}


def _markup(state: dict, agent: str) -> list[str]:
    value = state
    for key in _TEXT_OF[agent]:
        value = (value or {}).get(key)
    return [m[0] for m in _MARKUP.finditer(value)] if isinstance(value, str) else []


def _count(state: dict, agent: str) -> int:
    return len(_markup(state, agent))


def invented_tool_calls(state: dict) -> dict[str, str]:
    """The agents without tools whose text in ``state`` holds tool-call markup, and the first of it."""
    return {agent: found[0] for agent in _TEXT_OF if (found := _markup(state, agent))}


def agents_that_invented_tools(state: dict) -> list[str]:
    """The agents without tools whose text in ``state`` holds tool-call markup."""
    return list(invented_tool_calls(state))


def retry_invented_tools(agent: str, node: Callable[[dict], dict]) -> Callable[[dict], dict]:
    """``node``, taken once more when its answer holds tool-call markup. The second answer stands."""

    def step(state) -> dict:
        # A debater's text grows by a turn each time: only this turn's markup counts.
        before = _count(state, agent)
        result = node(state)
        if _count(result, agent) > before:
            logger.warning("%s has no tools but wrote a tool call; asking it once more", agent)
            result = node(state)
            if _count(result, agent) > before:
                logger.warning("%s wrote a tool call again; the run will end in REVIEW", agent)
        return result

    return step
