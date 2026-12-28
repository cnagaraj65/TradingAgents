"""Structured output on Claude models that refuse a forced tool call.

Sonnet 5.6 answered the Research Manager in prose on 2026-12-27: the schema was
only offered as a tool, so the step ran again as free text and was paid for twice.
"""

import json

import httpx2
import pytest

from stockai_config import STOCKAI_CONFIG
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.llm_clients.factory import build_llm_kwargs, create_llm_client

PLAN = {"recommendation": "Overweight", "rationale": "Earnings.", "strategic_actions": "Build in stages."}
STATE = {
    "company_of_interest": "DELL",
    "investment_debate_state": {"history": "Bull: ... Bear: ...", "count": 2},
}


def _claude(model, requests, always_prose=False, **settings):
    """A client whose API answers in JSON only when asked for a schema, and in prose otherwise."""
    def answer(request):
        body = json.loads(request.content)
        requests.append(body)
        if body.get("tool_choice"):
            block, stop = {"type": "tool_use", "id": "t1", "name": "ResearchPlan", "input": PLAN}, "tool_use"
        else:
            wants_json = "format" in (body.get("output_config") or {}) and not always_prose
            text = json.dumps(PLAN) if wants_json else "**Recommendation**: Overweight"
            block, stop = {"type": "text", "text": text}, "end_turn"
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}, block],
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
        })
    http_client = httpx2.Client(transport=httpx2.MockTransport(answer))
    return create_llm_client("anthropic", model, api_key="placeholder", http_client=http_client, **settings).get_llm()


@pytest.mark.parametrize("model", ["claude-sonnet-5-6", "claude-opus-5-5", "claude-fable-5-1"])
def test_a_model_that_refuses_forced_tools_is_asked_once_for_the_schema(model):
    requests = []
    result = create_research_manager(_claude(model, requests))(STATE)
    assert len(requests) == 1
    assert "tools" not in requests[0]
    assert requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert "Build in stages." in result["investment_plan"]


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-fable-5-2"])
def test_the_dearer_models_get_the_apps_settings(model):
    requests = []
    llm = _claude(model, requests, **build_llm_kwargs(STOCKAI_CONFIG))
    result = create_research_manager(llm)(STATE)
    llm.invoke("Plain text.")
    structured, plain = requests
    assert structured["output_config"]["format"]["type"] == "json_schema"
    assert "Build in stages." in result["investment_plan"]
    for body in (structured, plain):
        assert body["model"] == model
        assert body["max_tokens"] == 20_000
        assert "temperature" not in body
        assert "tools" not in body and "tool_choice" not in body


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5"])
def test_other_models_keep_the_forced_tool_call(model):
    requests = []
    create_research_manager(_claude(model, requests))(STATE)
    assert len(requests) == 1
    assert requests[0]["tool_choice"]["name"] == "ResearchPlan"


def test_an_answer_that_is_not_the_schema_still_falls_back_to_free_text():
    requests = []
    llm = _claude("claude-sonnet-5-6", requests, always_prose=True)
    result = create_research_manager(llm)(STATE)
    assert len(requests) == 2
    assert "output_config" not in requests[1]
    assert result["investment_plan"] == "**Recommendation**: Overweight"
