"""The cost meter: real usage per call, and a cap that refuses the call that could pass it."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

import httpx2
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from stockai_config import STOCKAI_CONFIG
from stockai_eval.__main__ import _spend
from stockai_eval.spend import CapReached, Ledger, Meter, cost, read_ledger
from tradingagents.llm_clients import create_tier_client
from tradingagents.llm_clients.base_client import ReplyCutOff

pytestmark = pytest.mark.unit
SONNET, HAIKU = "claude-sonnet-5-6", "claude-haiku-5-5"


def usage(inp, out, read=0, write=0):
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
            "input_token_details": {"cache_read": read, "cache_creation": 0, "ephemeral_5m_input_tokens": write}}


def start(meter, model=SONNET, text="hello", max_tokens=16_000):
    run = uuid4()
    meter.on_chat_model_start({}, [[HumanMessage(text)]], run_id=run,
                              invocation_params={"model": model, "max_tokens": max_tokens})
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
    lines = read_ledger(tmp_path / "s.jsonl")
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
    notes = [call["note"] for call in read_ledger(tmp_path / "s.jsonl")]
    assert ["usage missing" in n or "no answer" in n for n in notes] == [True, True, False]


# --- what is set aside ----------------------------------------------------------

@pytest.mark.parametrize("limit", [16_000, 4_000])
def test_the_requests_own_limit_is_set_aside(tmp_path, limit):
    ledger = Ledger(tmp_path / "s.jsonl", cap=6)
    end(Meter(ledger), start(Meter(ledger), text="", max_tokens=limit), None)
    assert ledger.spent == pytest.approx(limit * 10 / 1e6, abs=1e-4)


def test_a_call_without_a_limit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="max_tokens"):
        start(Meter(Ledger(tmp_path / "s.jsonl", 6)), max_tokens=None)


def test_a_killed_runs_calls_in_progress_still_count_after_a_restart(tmp_path):
    path = tmp_path / "spend.jsonl"
    killed = Ledger(path, cap=0.50)
    end(Meter(killed, "AAA r1"), start(Meter(killed, "AAA r1")), usage(1_000, 1_000))
    for _ in range(2):
        start(Meter(killed, "AAA r2"))                      # never finished
    for _ in range(2):                                      # and after a second restart
        again = Ledger(path, cap=0.50)
        assert again.spent == pytest.approx(0.012 + 0.32, abs=0.001)
    with pytest.raises(CapReached):
        start(Meter(again), text="x" * 60_000)
    total, lines = _spend(tmp_path)
    assert total == pytest.approx(again.spent)
    assert any("2 calls gave no usage" in line for line in lines)


def test_a_line_half_written_when_the_run_was_killed_does_not_lose_the_ledger(tmp_path):
    path = tmp_path / "s.jsonl"
    ledger = Ledger(path, cap=6)
    end(Meter(ledger), start(Meter(ledger)), usage(100_000, 10_000))
    start(Meter(ledger))
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"time": "2026-')
    assert sum(call["usd"] for call in read_ledger(path)) == pytest.approx(0.46, abs=0.001)
    again = Ledger(path, cap=6)
    end(Meter(again), start(Meter(again)), usage(100_000, 10_000))
    assert Ledger(path, cap=6).spent == pytest.approx(0.76, abs=0.001)


def test_calls_that_start_together_cannot_all_take_the_last_room(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path / "s.jsonl", cap=0.50)         # room for three calls of $0.16
    append = Ledger._append

    def slowly(self, line):
        time.sleep(0.05)        # time for the others to pass the check, unless the lock holds them
        append(self, line)
    monkeypatch.setattr(Ledger, "_append", slowly)
    together = threading.Barrier(8)

    def one(_):
        together.wait()
        try:
            return bool(start(Meter(ledger)))
        except CapReached:
            return False
    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(one, range(8))) == 3


# --- the real Claude client, on a fake server -----------------------------------

def reply(request, output=1_000, stop="end_turn"):
    body = json.loads(request.content)
    return httpx2.Response(200, json={
        "id": "m", "type": "message", "role": "assistant", "model": body["model"],
        "content": [{"type": "text", "text": "x"}], "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 1_000, "output_tokens": output}})


def claude(meter, server, http_client=None):
    http_client = http_client or meter.http_client(transport=httpx2.MockTransport(server))
    return create_tier_client(STOCKAI_CONFIG, "deep", callbacks=[meter], api_key="placeholder",
                              http_client=http_client).get_llm()


def test_three_repeats_of_the_longest_replies_stay_under_the_cap(tmp_path):
    path, billed = tmp_path / "s.jsonl", []
    ledger = Ledger(path, cap=6)

    def server(request):
        longest = json.loads(request.content)["max_tokens"]
        time.sleep(0.01)
        billed.append(cost(SONNET, usage(1_000, longest)))
        return reply(request, longest, "max_tokens")

    def repeat(n):
        llm = claude(Meter(ledger, f"AAA r{n}"), server, httpx2.Client(transport=httpx2.MockTransport(server)))
        while True:
            try:
                llm.invoke("hello " * 500)
            except ReplyCutOff:
                continue
            except CapReached:
                return
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(repeat, range(3)))
    assert 5.5 < sum(billed) <= 6
    assert sum(call["usd"] for call in read_ledger(path)) == pytest.approx(sum(billed))


def test_the_reservation_is_on_disk_before_the_request_goes_out(tmp_path):
    path, seen = tmp_path / "s.jsonl", []

    def server(request):
        seen.append(sum(call["usd"] for call in read_ledger(path)))
        return reply(request)
    claude(Meter(Ledger(path, cap=6)), server).invoke("hello")
    assert seen == [pytest.approx(20_000 * 10 / 1e6, abs=0.001)]      # StockAI's own max_tokens
    assert sum(call["usd"] for call in read_ledger(path)) == pytest.approx(0.012)


def failing_first(failure, requests):
    def server(request):
        requests.append(1)
        if len(requests) > 1:
            return reply(request)
        if isinstance(failure, Exception):
            raise failure
        return httpx2.Response(failure, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    return server


@pytest.mark.parametrize("failure, spent", [
    (httpx2.ReadTimeout("slow"), 0.20 + 0.012),     # sent and not answered: it may have been billed
    (529, 0.012),                                   # answered with an error: not billed
])
def test_a_retry_by_the_sdk_is_counted(tmp_path, failure, spent):
    requests, ledger = [], Ledger(tmp_path / "s.jsonl", cap=6)
    claude(Meter(ledger), failing_first(failure, requests)).invoke("hello")
    assert len(requests) == 2
    assert ledger.spent == pytest.approx(spent, abs=0.001)
    assert Ledger(tmp_path / "s.jsonl", cap=6).spent == pytest.approx(ledger.spent)


def test_a_retry_that_could_pass_the_cap_is_not_sent(tmp_path):
    requests, ledger = [], Ledger(tmp_path / "s.jsonl", cap=0.25)
    with pytest.raises(CapReached):
        claude(Meter(ledger), failing_first(httpx2.ReadTimeout("slow"), requests)).invoke("hello")
    assert len(requests) == 1 and ledger.refused
    assert ledger.spent == pytest.approx(0.20, abs=0.001)


def test_analysts_side_by_side_do_not_mix_up_their_retries(tmp_path):
    ledger, both, tried = Ledger(tmp_path / "s.jsonl", cap=6), threading.Barrier(2), []
    meter = Meter(ledger)

    def server(request):
        slow = b"slow" in request.content
        if not (slow and tried):
            both.wait(timeout=10)       # the two first requests are out together
        if slow and not tried:
            tried.append(1)
            raise httpx2.ReadTimeout("slow")
        return reply(request)
    llm = claude(meter, server)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(llm.invoke, ["slow", "fast"]))
    assert ledger.spent == pytest.approx(0.20 + 2 * 0.012, abs=0.001)
