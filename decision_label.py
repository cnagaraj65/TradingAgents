"""Read the headline rating from a finished run. Plain text rules, no LLM."""

import re

REVIEW = "REVIEW"
RATINGS = ("Buy", "Overweight", "Hold", "Underweight", "Sell")
LABELS = RATINGS + (REVIEW,)

_WORD = "|".join(RATINGS)
# A line that starts with the label: "Rating", "1. Rating: ...", "Final Rating: ..."
_LABEL = re.compile(r"(?:[-•+]\s+)?(?:\d+[.)]\s*)?(?:final\s+)?rating\s*(?:(?::|(?<=\s)[–—-]\s)\s*(.*))?", re.I)
# One rating word, then nothing, or a note set off by . ( | or a spaced dash
_VALUE = re.compile(rf"({_WORD})\s*(?:$|[.(|]|[–—-]\s)\s*(.*)", re.I)
_TOOL_MARKUP = re.compile(
    r"<\s*/?\s*(?:\w+:)?(?:tool_call|tool_response|function_calls|invoke)\b", re.I
)


def _parse_value(text):
    match = _VALUE.match(text)
    # "Buy | Hold | Sell" is the list of choices, not a choice
    if not match or re.match(rf"(?:{_WORD})\b", match[2], re.I):
        return None
    return match[1].capitalize()


def read_rating(final_trade_decision):
    """Return Buy, Overweight, Hold, Underweight, Sell or REVIEW.

    Only a labelled rating counts: on the label's own line, or on the next line
    with text when the label stands alone. No label, any unreadable label, or
    labels that disagree, give REVIEW. Body text is never used.
    """
    if not isinstance(final_trade_decision, str):
        return REVIEW
    lines = [re.sub(r"[*_`#>]", "", line).strip() for line in final_trade_decision.splitlines()]
    lines = [line for line in lines if re.search(r"\w", line)]  # drop blanks and rules

    found = set()
    for i, line in enumerate(lines):
        label = _LABEL.fullmatch(line)
        if not label:
            continue
        value = label[1] or (lines[i + 1] if i + 1 < len(lines) else "")
        found.add(_parse_value(value))
    # None marks a label that could not be read; it must not let another label win
    return found.pop() if len(found) == 1 and None not in found else REVIEW


def has_tool_markup(final_state):
    """True if the trader text, final decision or any debate text has tool-call markup.

    These agents have no tools, so such markup means the results were invented.
    """
    texts = [
        final_state.get("trader_investment_plan"),
        final_state.get("trader_investment_decision"),  # same text, as named in saved logs
        final_state.get("final_trade_decision"),
    ]
    for key in ("investment_debate_state", "risk_debate_state"):
        texts.extend((final_state.get(key) or {}).values())
    return any(isinstance(text, str) and _TOOL_MARKUP.search(text) for text in texts)
