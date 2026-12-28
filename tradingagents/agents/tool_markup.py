"""The backstop for agents that have no tools and write tool calls anyway.

Such an agent has no tool to run, so any result in its text is invented. Its prompt
tells it so (#1130); this catches the answer that ignores it. The step is taken once
more, and if the call or result is still there the run ends in REVIEW (see ``fact_check``).

A call or a result is caught as a tag, a code block, JSON, a label ("Tool result (get_news):",
"Action: get_news") and a claim ("I called get_stock_data", "Let me call get_news"). What an
agent says about an analyst's tools is not its own call; a sentence that may be either is only
doubtful, which is a warning.
"""

import logging
import re
from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)

_TOOL = r"(?:(?:get|fetch|search|query|lookup|retrieve)_\w+|web_search)"
_KEY = r"""["']\s*:\s*"""
_CALLED = r"(?:called|queried|invoked|executed|ran|run)"
_USED = r"(?:used|fetched|pulled|checked|retrieved|requested|got)"
_I = r"\b(?:I|we)(?:\s+have|['’]ve)?\s+(?:(?:just|also|then|now|already|first|next|again)\s+)*+"
_NOUN = r"(?:tool|function)[\s_-]?(?:calls?|results?|outputs?|responses?)"
# The field names Python writes before an agent's own words ("**Reasoning**: ...").
_FIELD = (r"(?:(?:Reasoning|Rationale|Strategic\s+Actions|Executive\s+Summary|Investment\s+Thesis)\b[ \t*_]*:"
          r"[^\w\n|\[]*)?")

_WRITTEN = re.compile("|".join((
    # a tag
    r"<\s*/?\s*(?:\w+:)?(?:tool_calls?|tool_use|tool_results?|tool_responses?|"
    r"function_calls?|function_results?|invoke|tool_code)\b|<\s*function\s*=",
    # a code block
    r"```[ \t]*tool_(?:code|calls?|outputs?|results?)\b|^[ \t]*tool_code[ \t]*$",
    # JSON
    rf"""["'](?:tool|tool_(?:name|calls?|call_id|use_id|input|results?|outputs?|responses?)|function_(?:call|name)){_KEY}""",
    rf"""["']type{_KEY}["'](?:tool|function)(?:_\w+)?["']""",
    rf"""["']role{_KEY}["'](?:tool|function)["']""",
    rf"""["'](?:name|function|action){_KEY}["']{_TOOL}["']""",
    rf"""["']name{_KEY}["'][\w.-]+["']\s*,\s*["'](?:arguments|parameters|args){_KEY}""",
)), re.I | re.M)
# A label is the agent's own only where it opens a line or a sentence, or names its tool.
_LABELLED = re.compile(rf"(?:^[^\w\n|\[]*{_FIELD}|(?<=[.!?]\s)){_NOUN}\b[^\w\n:]*(?:\([^)\n]{{0,80}}\))?[^\w\n:|]*:"
                       rf"|\b{_NOUN}\s*\([^)\n]{{0,80}}\)\W{{0,3}}:"
                       rf"|\[\s*{_NOUN}\s*(?::[^\]\n]{{0,80}}|\([^)\n]{{0,80}}\))?\s*\]"
                       rf"|^[ \t>`]*{_TOOL}\([^)\n]*[\"'=]"
                       rf"|^[^\w\n|]*Action[ \t*_]*:[ \t*_`]*{_TOOL}", re.I | re.M)
_CLAIMED = re.compile(rf"{_I}(?:(?P<called>{_CALLED})|{_USED})\b[^.\n]{{0,60}}?\b{_TOOL}", re.I)
# "Let me call get_news", "After calling get_news, I see".
_ANNOUNCED = re.compile(rf"\blet(?:\s+me|\s+us|['’]s)\s+(?:(?:just|also|then|now|first|next)\s+)*+"
                        rf"(?:(?P<called>call|query|invoke|execute|run)|use|fetch|pull|check|retrieve|request|get)\b[^.\n]{{0,60}}?\b{_TOOL}", re.I)
_AFTER = re.compile(rf"\b(?:after|by|on|upon|having)\s+(?P<called>(?:call|query|invok|execut|runn)ing|{_CALLED})\b"
                    rf"[^.,\n]{{0,60}}?\b{_TOOL}[^.,\n]{{0,40}},\s*(?:I|we)\b", re.I)
# The sentence is about somebody else's call, or a call not made.
_CITED = re.compile(r"\b(?:reports?|analysts?|says?|said|writes?|wrote|claim(?:s|ed)?|cit(?:es|ed|ing)|states?|quot\w+|if|had|whether|"
                    r"provided|supplied|prompt)\b", re.I)
_QUOTED = re.compile(r"(?:[\"“]|\b(?:if|had|whether))\s*$", re.I)
_DOUBTFUL = re.compile("|".join((
    rf"{_I}(?:{_CALLED}|{_USED})\s+(?:the\s+|my\s+|all\s+|several\s+)*(?:available\s+)?(?:\w+\s+)?tools\b",
    r"\b(?:using|with|through|via)\s+(?:all\s+|the\s+|my\s+)*available\s+tools\b",
    r"\b(?:every|each|all)\s+(?:my\s+)?tool\s+calls?\b",
    rf"\bI(?:['’]ll|\s+will|\s+am\s+going\s+to)\s+(?:now\s+)?(?:call|use|run|query)\s+[`]?{_TOOL}",
)), re.I)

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


def _text(state: dict, agent: str) -> str:
    """The agent's words, without the "Bull Analyst: " that Python writes before each debate turn."""
    value = state
    for key in _TEXT_OF[agent]:
        value = (value or {}).get(key)
    if not isinstance(value, str):
        return ""
    if len(_TEXT_OF[agent]) == 1:
        return value
    # An agent that reads its label in the history may write it again.
    return re.sub(rf"^(?:[ \t*_#>]*{agent.split()[0]} Analyst[ \t*_]*:[ \t*_]*)+", "", value, flags=re.M)


def _claims(text: str) -> Iterator[tuple[int, str, bool]]:
    """Where, what, and whether it is clearly the agent's own: each call or result in ``text``."""
    for m in _WRITTEN.finditer(text):
        yield m.start(), m[0], True
    for pattern in (_LABELLED, _CLAIMED, _ANNOUNCED, _AFTER):
        for m in pattern.finditer(text):
            start = max(text.rfind(end, 0, m.start()) for end in ("\n", ". ", "! ", "? ")) + 1
            words = text[max(start, m.start() - 200):m.start()]
            if pattern is _LABELLED:
                cited = _CITED.search(words)
            elif m["called"]:       # "the report is thin, so I called get_news" is a claim of its own
                cited = _CITED.search(m[0]) or _QUOTED.search(words)
            else:                   # "I pulled the get_fundamentals figures from the report" cites
                said = m[0] + re.split(r"[.\n]", text[m.end():m.end() + 80])[0]
                # "The report is thin, so let me check get_news" does not
                cited = _CITED.search(said if pattern is _ANNOUNCED else words + said) or _QUOTED.search(words)
            yield m.start(), m[0].strip(), not cited
    for m in _DOUBTFUL.finditer(text):
        yield m.start(), m[0], False


def _markup(state: dict, agent: str) -> list[str]:
    return [found for _, found, own in sorted(_claims(_text(state, agent))) if own]


def _count(state: dict, agent: str) -> int:
    return len(_markup(state, agent))


def invented_tool_calls(state: dict) -> dict[str, str]:
    """The agents without tools whose text in ``state`` holds a tool call or result, and the first of it."""
    return {agent: found[0] for agent in _TEXT_OF if (found := _markup(state, agent))}


def doubtful_tool_claims(state: dict) -> dict[str, str]:
    """The agents without tools whose text may claim a tool call of their own, and the first such words."""
    return {agent: min(found)[1] for agent in _TEXT_OF
            if (found := [claim for claim in _claims(_text(state, agent)) if not claim[2]])}


def agents_that_invented_tools(state: dict) -> list[str]:
    """The agents without tools whose text in ``state`` holds a tool call or result."""
    return list(invented_tool_calls(state))


def retry_invented_tools(agent: str, node: Callable[[dict], dict]) -> Callable[[dict], dict]:
    """``node``, taken once more when its answer holds a tool call or result. The second answer stands."""

    def step(state) -> dict:
        # A debater's text grows by a turn each time: only this turn's calls count.
        before = _count(state, agent)
        result = node(state)
        if _count(result, agent) > before:
            logger.warning("%s has no tools but wrote a tool call; asking it once more", agent)
            result = node(state)
            if _count(result, agent) > before:
                logger.warning("%s wrote a tool call again; the run will end in REVIEW", agent)
        return result

    return step
