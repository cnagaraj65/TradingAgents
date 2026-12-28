"""Trader: turns the Research Manager's investment plan into a concrete transaction proposal."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_portfolio_context_from_state,
    report_or_absent,
)
from tradingagents.agents.schemas import (
    TraderProposal,
    read_last_close,
    render_trader_proposal,
    usable_level,
)
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, bind_structured, invoke_structured


def create_trader(llm):
    structured_llm = bind_structured(llm, TraderProposal, "Trader")

    def trader_node(state):
        company_name = state["company_of_interest"]
        instrument_context = get_instrument_context_from_state(state)
        investment_plan = state["investment_plan"]
        # The research plan digests the debate but loses exact price structure;
        # give the Trader the technical market report so entry/stop levels are
        # grounded in real ATR / support-resistance / current price (#1167). The
        # report is empty when the user did not select the market analyst or it
        # returned nothing; the Trader is told so, or it sets levels from nothing.
        market_report = (state["market_report"] or "").strip()
        portfolio_context = get_portfolio_context_from_state(state)

        if market_report:
            grounding = (
                "Ground concrete price levels (entry, stop-loss, position sizing) in the technical "
                "market report's price structure -- current price, support/resistance, ATR, and "
                "volatility -- and use the research plan for direction and strategy. "
            )
        else:
            grounding = (
                "There is no technical market report in this run, so you do not know the current "
                "price, support, resistance or ATR. Do not invent price levels: give an entry, a "
                "stop-loss or a last close only when the investment plan states that number; "
                "otherwise leave it out and say that the market report is missing. "
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a trading agent analyzing market data to make investment decisions. "
                    "Based on your analysis, provide a specific recommendation to buy, sell, or hold. "
                    + grounding
                    # Entry/stop are numeric price fields. Asking for concrete
                    # levels invites a percentage ("15%"), which is not a price
                    # and fails the structured parse (#1288).
                    + "State entry price and stop-loss as absolute price levels in the "
                    "instrument's quote currency (for example 189.5), never a percentage "
                    "or a range; convert a percentage distance to the price level it "
                    "implies, or omit the field if you cannot state a number. "
                    + NO_EXTERNAL_TOOLS
                    + get_language_instruction()
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Here is the research team's investment plan for {company_name}. "
                    f"{instrument_context}\n\n"
                    f"Technical Market Report:\n{report_or_absent(market_report, 'market')}\n\n"
                    f"{portfolio_context}\n\n"
                    f"Proposed Investment Plan:\n{investment_plan}\n\n"
                    "Make an informed, strategic trading decision.\n\n"
                    "## Output\n\n"
                    "Write these sections, in this order, starting with the action "
                    "on its own line:\n\n"
                    "- **Action**: exactly one of Buy / Hold / Sell. A research "
                    "recommendation of Overweight is a Buy and Underweight is a Sell, "
                    "sized by how strong the case is; conflict alone is not a Hold.\n"
                    "- **Reasoning**: why, against the plan and the price structure\n"
                    "- **Last Close Used**: the last close you based this on, as one number\n"
                    "- **Entry Price**, **Stop Loss**, **Position Sizing**: when you can state them. "
                    "For a Sell, the entry price is where to sell or trim and the stop-loss is where "
                    "to cut any shares kept; for a Hold, where to add and where to cut the shares held"
                ),
            },
        ]

        proposal = invoke_structured(structured_llm, messages, "Trader")
        if proposal is not None:
            trader_plan, last_close = render_trader_proposal(proposal), proposal.last_close_used
            action, sizing = proposal.action.value, proposal.position_sizing
            entry, stop = usable_level(proposal.entry_price), usable_level(proposal.stop_loss)
        else:
            trader_plan = llm.invoke(messages).content
            last_close = read_last_close(trader_plan)
            action = sizing = entry = stop = None      # a level is never read out of prose

        return {
            "messages": [AIMessage(content=trader_plan)],
            "trader_investment_plan": trader_plan,
            "last_close_used": {"Trader": last_close},
            "levels": {"action": action, "sizing": sizing,
                       "entry": {"value": entry, "agent": "Trader"},
                       "stop": {"value": stop, "agent": "Trader"}},
        }

    return trader_node
