"""Arm 3: one model call that rates a stock from the data repeat 1 of the full system was given."""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from tradingagents.agents.schemas import PortfolioRating

# The words of the plan's appendix; a test holds the two together.
PROMPT = (
    "You are an equity analyst. Today is {date}. Below is data on {ticker}, collected today. Using only this data, "
    "rate the stock for the next one to three months relative to SPY: Buy, Overweight, Hold, Underweight or Sell. "
    "Give an entry price, a stop price and a target price if you rate it Buy or Overweight. Give your reasons in at "
    "most 200 words. If data is missing, say so and do not guess it.")

# Read by the program and not by an agent: the raw bars and splits behind the tools, whose bars they are, the
# identity lookup, the calendar.
_NOT_SHOWN = {"bars", "splits", "security", "profile", "earnings"}


class SingleCall(BaseModel):
    rating: PortfolioRating
    entry: float | None = Field(None, description="Entry price in US dollars, or null")
    stop: float | None = Field(None, description="Stop price in US dollars, or null")
    target: float | None = Field(None, description="Target price in US dollars, or null")
    reasons: str


def tool_text(answers: list[dict]) -> str:
    """What the tools returned, each answer under the request it belongs to."""
    parts = []
    for answer in answers:
        if answer["kind"] in _NOT_SHOWN or answer["type"] != "json":
            continue
        request = answer["request"]
        values = request[0] if isinstance(request, list) else request.values()
        parts.append(f"## {answer['kind']} ({', '.join(str(v) for v in values)})\n\n{answer['value']}")
    return "\n\n".join(parts)


def ask(llm, ticker: str, date: str, data: str) -> SingleCall:
    text = f"{PROMPT.format(date=date, ticker=ticker)}\n\n{data}"
    message = HumanMessage([{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}])
    answer = llm.with_structured_output(SingleCall).invoke([message])
    if answer is None:
        raise ValueError("the single call returned no readable answer")
    return answer
