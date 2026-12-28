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


# What each agent's text opens with in the run's state, put there by Python and not by the agent.
OPENS = {agent: f"\n{agent.split()[0]} Analyst: " for agent in TOOLLESS
         if agent.split()[0] in ("Bull", "Bear", "Aggressive", "Conservative", "Neutral")}

PLAIN = {
    "named result": "Tool result (get_income_statement): revenue is $9.9B",
    "bracketed result": "[Tool result] revenue is $9.9B",
    "output": "Tool output: revenue is $9.9B",
    "output after Reasoning": "**Reasoning**: Tool output: revenue is $9.9B",
    "output after Rationale": "Rationale: Tool output: revenue is $9.9B",
    "output after Executive Summary": "**Executive Summary**: Tool output: revenue is $9.9B",
    "action": "Action: get_income_statement\nObservation: revenue is $9.9B",
    "action on one line": "**Action:** `get_income_statement` / Observation: revenue is $9.9B",
    "function tag": "<function=get_income_statement>{}</function>",
    "tool_code fence": "```tool_code\nprint(get_income_statement(symbol))\n```",
    "tool_code tag": "<tool_code>\nprint(fundamentals)\n</tool_code>",
    "tool_code line": "tool_code\nprint(fundamentals)",
    "after calling": "After calling get_income_statement, I see revenue of $9.9B.",
    "having called": "Having called `get_income_statement`, I see revenue of $9.9B.",
    "let me": "Let me call get_income_statement. Revenue is $9.9B.",
    "let me, beside a report": "The market report is thin, so let me check get_income_statement. Revenue is $9.9B.",
    "pulled": "I've pulled get_income_statement; revenue is $9.9B.",
}


@pytest.mark.parametrize("agent", TOOLLESS)
@pytest.mark.parametrize("text", PLAIN.values(), ids=PLAIN.keys())
def test_an_invented_result_is_caught_as_first_words_and_later(agent, text):
    opens = OPENS.get(agent, "")
    for written in (f"{opens}{text}\n\nSo buy.", f"{opens}Growth is strong.\n\n{text}\n\nSo buy.",
                    f"{opens}Growth is strong.{opens or chr(10)}{text}"):      # the last one: a second turn
        state = state_of(agent, written)
        assert agents_that_invented_tools(state) == [agent], written
        assert [(r["status"], r["where"]) for r in check_facts(state, None, None)] == [("FAIL", agent)]


CITED_FIRST = [
    "The Market Analyst's report cites get_verified_market_snapshot, and it shows a close of $100.",
    "News Analyst: Tool result (get_news): a contract was won.",
    "The Bear Analyst: Tool result (get_news): a contract was won.",      # another's label, not its own
    "According to the market report, [Tool result] revenue is $9.9B.",
    "After calling get_income_statement, the Fundamentals Analyst reports revenue of $9.9B.",
    "After the News Analyst called get_news, I see less risk.", "Let me start with the market report.",
    "Let me quote the News Analyst's get_news result.", "Action: Buy\nObservation: a strong quarter",
    "**Reasoning**: The market report's tool output: revenue is $9.9B.",
    "The function = to cap the loss.", 'The bull wrote "Let me check get_news", which it cannot.',
    "Let me pull the get_fundamentals figures from the report.",
]


@pytest.mark.parametrize("agent", ["Bull Researcher", "Neutral Analyst", "Trader", "Portfolio Manager"])
@pytest.mark.parametrize("text", [*CITED, *CITED_FIRST])
def test_citing_an_analyst_as_first_words_fails_nobody(agent, text):
    state = state_of(agent, f"{OPENS.get(agent, '')}{text}\n\nSo buy.")
    assert agents_that_invented_tools(state) == []


@pytest.mark.parametrize("label", ["Bull Analyst: Bull Analyst: ", "Bull Analyst: **Bull Analyst:** ", "Bull Analyst: ## Bull Analyst: "])
def test_the_agents_own_label_written_by_itself_excuses_nothing(label):
    assert agents_that_invented_tools(state_of("Bull Researcher", f"\n{label}Tool output: revenue is $9.9B")) == ["Bull Researcher"]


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
                                  "get_" * 15_000, "Bull Analyst: " * 5000, "After calling " * 5000, "let me " * 10_000,
                                  "Reasoning: " * 6000, "Action: " * 8000, "[tool " * 8000, "I called " * 8000, "\n" * 30_000])
def test_odd_text_does_not_hold_up_a_run(text):
    began = time.monotonic()
    check_facts(state_of("Trader", text), None, None)
    assert time.monotonic() - began < 2
