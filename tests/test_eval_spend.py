"""The cost meter: real usage per call, and a cap that refuses the call that could pass it."""

from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from stockai_eval.spend import CapReached, Ledger, Meter, cost

pytestmark = pytest.mark.unit
SONNET, HAIKU = "claude-sonnet-5-6", "claude-haiku-5-5"


def usage(inp, out, read=0, write=0):
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
            "input_token_details": {"cache_read": read, "cache_creation": 0, "ephemeral_5m_input_tokens": write}}


def start(meter, model=SONNET, text="hello"):
    run = uuid4()
    meter.on_chat_model_start({}, [[HumanMessage(text)]], run_id=run, invocation_params={"model": model})
    return run


def end(meter, run, used):
    message = AIMessage("x", usage_metadata=used) if used else AIMessage("x")
    meter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run)


def test_the_measured_dell_run_costs_what_was_measured():
    assert cost(HAIKU, usage(195_705 // 15, 37_046 // 15)) * 15 == pytest.approx(0.0381, abs=0.0002)
    assert cost(SONNET, usage(15_917, 4_833)) == pytest.approx(0.0802, abs=0.0002)


def test_cached_tokens_and_long_haiku_prompts_have_their_own_prices():
    assert cost(SONNET, usage(1_000_000, 0, read=600_000, write=400_000)) == pytest.approx(0.06 + 1.0)
    assert cost(HAIKU, usage(200_000, 1_000)) == pytest.approx(0.2 * 0.5 + 0.0025)


def test_a_model_without_a_price_is_refused_before_the_call(tmp_path):
    with pytest.raises(ValueError, match="no price"):
        start(Meter(Ledger(tmp_path / "s.jsonl", 6)), model="claude-next")


def test_the_call_that_could_pass_the_cap_is_refused_and_spend_survives_a_restart(tmp_path):
    ledger = Ledger(tmp_path / "s.jsonl", cap=0.50)
    meter = Meter(ledger)
    meter.label = "AAA r1"
    end(meter, start(meter), usage(100_000, 10_000))        # $0.30
    assert ledger.spent == pytest.approx(0.30) and not ledger.refused
    again = Ledger(tmp_path / "s.jsonl", cap=0.50)
    assert again.spent == pytest.approx(0.30)
    first = start(Meter(again))                             # about $0.16 set aside
    with pytest.raises(CapReached):
        start(Meter(again))                                 # in progress counts as well
    assert again.refused
    end(Meter(again), first, usage(10, 10))
    with pytest.raises(CapReached):
        start(Meter(again), model=HAIKU)                    # there is room again, but the case is lost
    lines = [json.loads(x) for x in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert lines[0]["label"] == "AAA r1" and lines[0]["input"] == 100_000 and len(lines) == 2


def test_the_meter_stops_langchain_and_not_only_logs():
    assert Meter(SimpleNamespace()).raise_error is True


def test_unknown_usage_is_charged_at_the_allowance_and_marked(tmp_path):
    ledger = Ledger(tmp_path / "s.jsonl", cap=6)
    meter = Meter(ledger)
    end(meter, start(meter), None)
    meter.on_llm_error(TimeoutError(), run_id=start(meter))
    refused = RuntimeError("overloaded")
    refused.status_code = 529
    before = ledger.spent
    meter.on_llm_error(refused, run_id=start(meter))        # the API answered with an error: not billed
    assert ledger.spent == before > 0.3
    notes = [json.loads(x)["note"] for x in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert ["usage missing" in n or "no answer" in n for n in notes] == [True, True, False]
