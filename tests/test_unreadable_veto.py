"""A debate answer whose vetoes cannot be read: asked once more in the same form, and what the verdict makes of it.

No network: the real Claude client talks to a fake server, or the graph to a scripted model.
"""

from __future__ import annotations

import json
import logging

import httpx2
import pytest
from langchain_core.runnables import RunnableLambda

from stockai_config import STOCKAI_CONFIG
from tests.test_input_checks import Model, graph, long_history, yahoo  # noqa: F401 - fixtures
from tests.test_verdict import (
    CONFLICT,
    CONFLICTING,
    DAY,
    DEAL,
    FACT_LIMITS,
    RULES,
    answers,
    facts_of,
    failed,
    levels,
    run,
    veto,
)
from tradingagents.agents import schemas
from tradingagents.agents.debate import debater
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.llm_clients import create_tier_client
from tradingagents.llm_clients.base_client import ReplyCutOff

pytestmark = pytest.mark.unit

# The shape a live answer had: a list written as text, whose last string never ends.
BROKEN = {"argument": "Lost.", "vetoes": '[{"reason": "the input data is wrong", "figures": [{"quote": "| P/E | 82.0x |", "}]}]'}
GOOD = {"argument": "Typed.", "vetoes": [{"reason": "a pending deal pins the price", "claim": "c", "quote": DEAL}]}
PROSE = "In prose."
CUT = "cut off"


def quick_model(replies, requests):
    """StockAI's quick model on a server that gives ``replies`` in turn: a dict fills the form, a text is prose."""
    def answer(request):
        body = json.loads(request.content)
        reply = replies[len(requests)]
        requests.append("form" if body.get("tools") else "text")
        if isinstance(reply, int):
            return httpx2.Response(reply, json={"type": "error", "error": {"type": "api_error", "message": "no"}})
        block = {"type": "text", "text": reply}
        if isinstance(reply, dict):
            block = {"type": "tool_use", "id": "t1", "name": body["tools"][0]["name"], "input": reply}
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": body["model"], "content": [block],
            "stop_reason": "max_tokens" if reply == CUT else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})
    return create_tier_client({**STOCKAI_CONFIG, "llm_max_retries": 0}, "quick", api_key="placeholder",
                              http_client=httpx2.Client(transport=httpx2.MockTransport(answer))).get_llm()


def speak(*replies):
    requests = []
    argument, change = debater(quick_model(replies, requests), "Neutral Analyst", can_veto=True)({}, "Argue.")
    return requests, argument, change["vetoes"]


# --- the retry -----------------------------------------------------------------

def test_a_readable_answer_is_asked_for_once():
    requests, argument, vetoes = speak(GOOD)
    assert requests == ["form"] and argument == "Typed." and vetoes[0]["quote"] == DEAL


@pytest.mark.parametrize("first", [BROKEN, {"vetoes": []}, PROSE])
def test_an_answer_that_does_not_fit_the_form_is_asked_for_once_more_in_the_form(first):
    requests, argument, vetoes = speak(first, GOOD)
    assert requests == ["form", "form"] and argument == "Typed."
    veto_kept, = vetoes
    assert veto_kept["agent"] == "Neutral Analyst" and veto_kept["quote"] == DEAL and "unread" not in veto_kept


def test_only_a_second_misfit_is_answered_in_plain_text_and_the_veto_is_unread():
    requests, argument, vetoes = speak(BROKEN, BROKEN, PROSE)
    assert requests == ["form", "form", "text"] and argument == PROSE
    assert vetoes == [{"agent": "Neutral Analyst", "unread": True}]


def test_a_provider_error_is_no_misfit_and_costs_no_second_try_in_the_form():
    requests, argument, vetoes = speak(400, PROSE)
    assert requests == ["form", "text"] and argument == PROSE and vetoes[0]["unread"]


def test_a_second_try_that_is_cut_off_fails_the_step():
    requests = []
    with pytest.raises(ReplyCutOff):
        debater(quick_model([BROKEN, CUT], requests), "Neutral Analyst", can_veto=True)({}, "Argue.")
    assert requests == ["form", "form"]


def test_the_log_says_what_is_tried_next(caplog):
    with caplog.at_level(logging.WARNING):
        speak(BROKEN, BROKEN, PROSE)
    first, second = (r.getMessage() for r in caplog.records if "structured-output" in r.getMessage())
    assert "in the same form" in first and "free text" not in first
    assert "free text" in second


def test_the_other_agents_still_go_straight_to_plain_text():
    requests = []
    state = {"company_of_interest": "X", "investment_debate_state": {"history": "h", "count": 2}}
    create_research_manager(quick_model([PROSE, PROSE], requests))(state)
    assert requests == ["form", "text"]


@pytest.mark.parametrize("rounds, turns", [(1, 5), (3, 9)])
def test_the_most_a_run_can_add_is_two_calls_for_each_debate_turn(graph, yahoo, monkeypatch, rounds, turns):  # noqa: F811
    class Broken(Model):
        def with_structured_output(self, schema, **kwargs):
            if schema is schemas.DebateTurn:
                return RunnableLambda(lambda _: self._count() or schemas.DebateTurn(**BROKEN))
            return super().with_structured_output(schema, **kwargs)

    yahoo.bars = long_history()
    answers(monkeypatch)
    calls = []
    for kind in (Model, Broken):
        model = kind(structured=True)
        state, _ = graph(model, fact_check=FACT_LIMITS, verdict=RULES, max_debate_rounds=rounds).propagate("OLDCO", "2026-12-24")
        calls.append(len(model.calls))
    assert calls[1] - calls[0] == 2 * turns
    assert [v.get("unread") for v in state["vetoes"]] == [True] * turns


# --- the verdict ---------------------------------------------------------------

UNREAD = {"agent": "Neutral Analyst", "unread": True}
FALLING = facts_of([100 - i / 10 for i in range(300)])
SHORT = facts_of([90 + i / 10 for i in range(100)])         # too few days for the long average
SOON = {"status": "known", "date": DAY.isoformat(), "source": "Yahoo Finance"}
FAILS = [
    ("1 Trend", {"facts": FALLING, "levels": levels(entry=70, stop=67, target=85)}),
    ("2 Stop", {"levels": levels(stop=88, target=140)}),
    ("3 Reward to risk", {"levels": levels(target=105)}),
    ("6 Earnings", {"earnings": SOON}),
]


@pytest.mark.parametrize("rating", ["Buy", "Overweight"])
@pytest.mark.parametrize("rule, changes", FAILS)
def test_one_failed_rule_is_no_trade_even_with_an_unread_veto(rating, rule, changes):
    verdict = run(rating, vetoes=[UNREAD], **changes)
    assert failed(verdict) == [rule] and verdict["verdict"] == "No trade"
    # The rule decided, so it comes first; the lost veto is still told.
    assert verdict["reason"].startswith(f"Rule {rule} failed")
    assert "Whether Neutral Analyst raised a veto could not be read." in verdict["reason"]
    assert verdict["vetoes"][0]["result"] == "could not be read"


@pytest.mark.parametrize("rating", ["Buy", "Overweight"])
@pytest.mark.parametrize("beside", [[], [CONFLICT], [veto("a pending deal pins the price", DEAL)]])
def test_an_unread_veto_is_for_review_when_every_rule_passes(rating, beside):
    verdict = run(rating, vetoes=[UNREAD, *beside], **CONFLICTING)
    assert failed(verdict) == [] and verdict["verdict"] == "REVIEW"
    assert verdict["reason"].startswith("Whether Neutral Analyst raised a veto could not be read.")


@pytest.mark.parametrize("vetoes", [[], [UNREAD]])
def test_a_trend_that_could_not_be_tested_stays_for_review_beside_a_failed_rule(vetoes):
    verdict = run(facts=SHORT, levels=levels(stop=80), vetoes=vetoes)
    assert "2 Stop" in failed(verdict) and verdict["verdict"] == "REVIEW"


def test_a_failed_fact_check_stays_for_review_beside_a_failed_rule_and_an_unread_veto():
    assert run(final="REVIEW", levels=levels(stop=80), vetoes=[UNREAD])["verdict"] == "REVIEW"


@pytest.mark.parametrize("rating", ["Hold", "Underweight", "Sell"])
def test_an_unread_veto_changes_no_other_rating(rating):
    verdict = run(rating, vetoes=[UNREAD], levels=levels(stop=80), facts=FALLING, earnings=SOON)
    assert verdict["verdict"] == rating and verdict["rules"] == [] and verdict["reason"] == ""
