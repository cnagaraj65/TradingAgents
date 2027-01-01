"""One turn of a debate agent: its argument as text, and its vetoes as typed data.

An agent that is not asked for vetoes answers in free text, as before.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tradingagents.agents.schemas import DebateTurn, VetoReason
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, bind_structured, invoke_structured

_ASK = f"""

Give your answer in two fields.
- argument: the full argument asked for above.
- vetoes: normally an empty list. Add an entry only when one of these is true and an analyst report above says so:
  - "{VetoReason.DEAL}": a signed deal, such as a takeover, now fixes what a share will fetch.
  - "{VetoReason.DATA}": the reports give two different numbers for the same measure and the same period. Give both in figures, each with its measure, its period, its number and its own quote. Figures for different periods are not a contradiction, nor is a GAAP figure against an adjusted one. Data that is missing or unverified is not wrong.
  - "{VetoReason.FUNDAMENTALS}": the company's reported results are getting worse.
  Each entry names the reason and says in one sentence what is wrong. Every quote is one whole sentence or one whole table row, copied word for word from an analyst report above. Everything else you object to belongs in the argument.

{NO_EXTERNAL_TOOLS}"""


def debater(llm: Any, agent: str, can_veto: bool) -> Callable[[dict, str], tuple[str, dict]]:
    """``speak(state, prompt)``: the agent's argument, and its change to the run's state besides the debate."""
    typed = bind_structured(llm, DebateTurn, agent) if can_veto else None

    def speak(state: dict, prompt: str) -> tuple[str, dict]:
        if not can_veto:
            return llm.invoke(prompt).content, {}
        # Plain text cannot hold a veto, so an answer that does not fit the form gets a second try in it.
        turn = invoke_structured(typed, prompt + _ASK, agent, tries=2)
        if turn is not None:
            argument, new = turn.argument, [{"agent": agent, **veto.model_dump()} for veto in turn.vetoes]
        else:
            # Whatever veto it had is lost, and that must not pass for "none".
            argument, new = llm.invoke(prompt).content, [{"agent": agent, "unread": True}]
        return argument, {"vetoes": [*(state.get("vetoes") or []), *new]}

    return speak
