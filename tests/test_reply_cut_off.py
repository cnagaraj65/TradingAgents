"""A reply the output limit cut off is a failed step. No part of it is used. No network."""

import json

import httpx2
import pytest
from langchain_core.tools import tool

from stockai_config import STOCKAI_CONFIG
from tradingagents.agents.debate import debater
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.llm_clients import create_tier_client
from tradingagents.llm_clients.base_client import ReplyCutOff

pytestmark = pytest.mark.unit
PLAN = {"recommendation": "Overweight", "rationale": "Earnings.", "strategic_actions": "Build in stages."}
STATE = {"company_of_interest": "DELL", "investment_debate_state": {"history": "Bull: ... Bear: ...", "count": 2}}


def claude(tier, requests, stop="max_tokens"):
    """StockAI's own model of ``tier``, whose every reply can be read and still stopped at the limit."""
    def answer(request):
        body = json.loads(request.content)
        requests.append(body)
        if body.get("tools"):
            block = {"type": "tool_use", "id": "t1", "name": body["tools"][0]["name"], "input": PLAN}
        else:
            wants_json = "format" in (body.get("output_config") or {})
            block = {"type": "text", "text": json.dumps(PLAN) if wants_json else "**Rating**: Buy"}
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": body["model"], "content": [block],
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 20_000}})
    return create_tier_client(STOCKAI_CONFIG, tier, api_key="placeholder",
                              http_client=httpx2.Client(transport=httpx2.MockTransport(answer))).get_llm()


@tool
def get_stock_data(symbol: str) -> str:
    """Prices."""
    return symbol


@pytest.mark.parametrize("tier", ["deep", "quick"])
def test_every_request_carries_the_limit_and_a_full_reply_is_used(tier):
    requests = []
    assert claude(tier, requests, stop="end_turn").invoke("hello").content == "**Rating**: Buy"
    assert [r["max_tokens"] for r in requests] == [20_000]


@pytest.mark.parametrize("tier", ["deep", "quick"])
def test_a_cut_off_text_or_tool_call_is_an_error_that_names_the_limit(tier):
    llm = claude(tier, [])
    with pytest.raises(ReplyCutOff, match="20,?000"):
        llm.invoke("hello")
    with pytest.raises(ReplyCutOff):
        llm.bind_tools([get_stock_data]).invoke("hello")


@pytest.mark.parametrize("tier", ["deep", "quick"])
def test_a_cut_off_typed_answer_fails_the_step_and_is_not_asked_again_as_text(tier):
    requests = []
    with pytest.raises(ReplyCutOff):
        create_research_manager(claude(tier, requests))(STATE)
    assert len(requests) == 1


def test_a_cut_off_debate_turn_is_a_failed_step_and_not_an_unread_veto():
    requests = []
    with pytest.raises(ReplyCutOff):
        debater(claude("quick", requests), "Bear Researcher", can_veto=True)({}, "Argue.")
    assert len(requests) == 1
