"""Agents without tools that write a tool call, or a tool's answer, in any form.

Audit of 2026-12-27, item 2: only XML-style tags were caught, so invented results in JSON
or plain text reached the next agents.
"""

from __future__ import annotations

import time

import pytest

from tests.test_input_checks import (  # noqa: F401 - graph and yahoo are fixtures
    TOOLLESS,
    Model,
    graph,
    long_history,
    yahoo,
)
from tradingagents.agents.fact_check import check_facts
from tradingagents.agents.tool_markup import agents_that_invented_tools, doubtful_tool_claims

pytestmark = pytest.mark.unit

INVENTED = {
    "json call": '{"name": "get_stock_data", "arguments": {"symbol": "TEST"}}',
    "json call, spread out": '```json\n{\n  "name": "get_news",\n  "parameters": {\n    "ticker": "TEST"\n  }\n}\n```',
    "json, arguments first": '{"arguments": {"symbol": "TEST"}, "name": "get_stock_data"}',
    "json result": '{"tool": "get_income_statement", "result": {"revenue": "$9.9B"}}',
    "json result by name": '{"name": "get_income_statement", "output": "revenue $9.9B"}',
    "json, single quotes": "{'tool_name': 'get_news', 'content': 'contract won'}",
    "json type": '{"type": "tool_result", "content": "revenue $9.9B"}',
    "json role": '{"role": "tool", "content": "revenue $9.9B"}',
    "json calls": '{"tool_calls": [{"id": "1"}]}',
    "named result": "Tool result (get_income_statement): revenue $9.9B",
    "named result in a line": "Let me check. Tool result (get_income_statement): revenue $9.9B",
    "bracketed": "[Tool result] revenue $9.9B",
    "bracketed, named": "**[Tool Output: get_news]** contract won",
    "label": "**Tool output:** revenue $9.9B",
    "call label": "Tool call: get_news",
    "function label": "Function result: revenue $9.9B",
    "code": 'get_stock_data(symbol="TEST")',
    "claim": "I called get_stock_data and the close is $450.",
    "claim, perfect": "I have just queried `get_news`: a contract was won.",
    "claim, contracted": "I've pulled get_income_statement; revenue is $9.9B.",
    "claim beside a report": "The market report is thin, so I called get_stock_data myself.",
}

CITED = [
    "The Market Analyst's report cites get_verified_market_snapshot, and it shows a close of $100.",
    "According to the market report, the tool output shows the 50 SMA below the 200 SMA.",
    "The Fundamentals Analyst called get_income_statement; revenue was $9.9B.",
    "The market report states that all values come from `get_verified_market_snapshot`.",
    "| Data gaps | FRED macro data unavailable (no API key) | Tool output | Macro claims need verification |",
    "The News Analyst's tool call for macro data failed, so rates are unverified.",
    "I used eight indicators from the market report.", "I called this a buy last quarter.",
    "I used the close_50_sma from the market report.", "The stop is a risk tool.", "Developers use NVIDIA's tools.",
    "I have not called get_stock_data.", "I did not run any tool.", "No tool results were provided to me.",
    "Action: Buy\nResult: a strong quarter", '{"action": "Buy", "reasoning": "r", "entry_price": 100}',
    '{"name": "Data center", "output": "up 40%"}', "The function of the stop: to cap the loss.",
    "Use the ATR as a tool: 2x below the entry.",
]

UNCLEAR = [
    "I used available tools before deciding.", "Every tool call for TEST returned errors.",
    "I'll conduct the analysis using available tools.", "I will call get_stock_data next.",
    "I pulled the figures of get_fundamentals from the report.",
    "I ran the numbers from the market report's get_verified_market_snapshot.",
    'The bull wrote "I called get_stock_data", which it cannot.',
    'The market report says "Tool result (get_news): a contract was won".',
]


def state_of(agent, text):
    place = {"Sentiment Analyst": ("sentiment_report",), "Research Manager": ("investment_plan",),
             "Trader": ("trader_investment_plan",), "Portfolio Manager": ("final_trade_decision",)}
    side = agent.split()[0].lower()
    path = place.get(agent) or (("investment_debate_state" if "Researcher" in agent else "risk_debate_state"),
                                f"{side}_history")
    return {path[0]: text if len(path) == 1 else {path[1]: text}}


@pytest.mark.parametrize("agent", TOOLLESS)
@pytest.mark.parametrize("text", INVENTED.values(), ids=INVENTED.keys())
def test_an_invented_call_or_result_is_caught_in_every_agent_without_tools(agent, text):
    state = state_of(agent, f"Growth is strong.\n\n{text}\n\nSo buy.")
    assert agents_that_invented_tools(state) == [agent]
    assert [(r["status"], r["where"]) for r in check_facts(state, None, None)] == [("FAIL", agent)]


@pytest.mark.parametrize("text", CITED)
def test_citing_an_analyst_is_not_inventing(text):
    state = state_of("Bull Researcher", f"Growth is strong.\n\n{text}\n\nSo buy.")
    assert agents_that_invented_tools(state) == [] and doubtful_tool_claims(state) == {}
    assert check_facts(state, None, None) == []


@pytest.mark.parametrize("text", UNCLEAR)
def test_an_unclear_claim_about_tools_only_warns(text):
    state = state_of("Bull Researcher", f"Growth is strong.\n\n{text}\n\nSo buy.")
    assert agents_that_invented_tools(state) == []
    assert [(r["status"], r["where"]) for r in check_facts(state, None, None)] == [("WARN", "Bull Researcher")]


def test_an_analyst_with_tools_may_say_that_it_used_them():
    text = INVENTED["claim"]
    assert check_facts({"market_report": text, "news_report": text, "fundamentals_report": text}, None, None) == []


class Inventing(Model):
    """Writes the given text in the place of markup."""

    text: str = ""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        message = result.generations[0].message
        if isinstance(message.content, str) and "<tool_call>" in message.content:
            message.content = f"**Rating**: Buy\n{self.text}"
        return result


@pytest.mark.parametrize("form", ["json result", "named result", "claim"])
def test_the_step_is_taken_once_more_and_the_first_text_is_dropped(graph, yahoo, form):  # noqa: F811
    yahoo.bars = long_history()
    model = Inventing(inventing="Bull Researcher", times=1, text=INVENTED[form])
    state, rating = graph(model).propagate("OLDCO", "2026-12-24")
    assert model.steps.count("Bull Researcher") == 2 and rating == "Overweight"
    assert not any(INVENTED[form] in prompt for _, prompt in model.seen)


@pytest.mark.parametrize("form", ["json result", "named result", "claim"])
def test_a_second_invention_ends_in_review(graph, yahoo, form):  # noqa: F811
    yahoo.bars = long_history()
    model = Inventing(inventing="Bull Researcher", times=99, text=INVENTED[form])
    state, rating = graph(model).propagate("OLDCO", "2026-12-24")
    assert model.steps.count("Bull Researcher") == 2
    assert rating == "REVIEW" and "Bull Researcher" in state["review_reason"]


@pytest.mark.parametrize("text", ["{" * 20_000, '{"name": "a", ' * 4000, "I have " * 10_000, "tool result " * 8000,
                                  "get_" * 15_000, "[tool " * 8000, "I called " * 8000, "\n" * 30_000])
def test_odd_text_does_not_hold_up_a_run(text):
    began = time.monotonic()
    check_facts(state_of("Trader", text), None, None)
    assert time.monotonic() - began < 2
