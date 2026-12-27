import logging
from collections import Counter
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents import (
    create_aggressive_debator,
    create_bear_researcher,
    create_bull_researcher,
    create_conservative_debator,
    create_fundamentals_analyst,
    create_market_analyst,
    create_neutral_debator,
    create_news_analyst,
    create_portfolio_manager,
    create_research_manager,
    create_sentiment_analyst,
    create_trader,
)
from tradingagents.agents.analysts.turn import WRAP_UP
from tradingagents.agents.fact_check import check_facts, failure_reason
from tradingagents.agents.rating import RATING_REVIEW
from tradingagents.agents.state import AgentState
from tradingagents.agents.tool_markup import retry_invented_tools
from tradingagents.agents.verdict import decide, position_size, verdict_limits
from tradingagents.dataflows.price_facts import holding_close, load_price_facts

from .analyst_execution import build_analyst_execution_plan
from .conditional_logic import ConditionalLogic

logger = logging.getLogger(__name__)

# Every target a shared conditional router can return. Each edge driven by the
# router maps all of them, so a fall-through return (e.g. under prompt/i18n/
# refactor drift in the speaker labels) can never hit a missing path_map entry
# and crash LangGraph mid-run (#1088).
DEBATE_PATH_MAP = {
    "Bull Researcher": "Bull Researcher",
    "Bear Researcher": "Bear Researcher",
    "Research Manager": "Research Manager",
}
RISK_ANALYSIS_PATH_MAP = {
    "Aggressive Analyst": "Aggressive Analyst",
    "Conservative Analyst": "Conservative Analyst",
    "Neutral Analyst": "Neutral Analyst",
    "Portfolio Manager": "Portfolio Manager",
}


def _tools_or_done(state) -> str:
    """Route an analyst's turn: run its tool calls, or finish with its report."""
    return "tools" if state["messages"][-1].tool_calls else END


def _with_verdict(state: dict, result: dict, facts: dict, rules: dict) -> dict:
    """``result`` with Python's verdict as its rating. The Portfolio Manager's text is left as it wrote it."""
    ticker, run_date = state["company_of_interest"], state["trade_date"]
    decided = {**state, **result}
    verdict = decide(decided, facts, rules)
    if verdict["verdict"] in ("Buy", "Overweight"):
        day, close = list(facts["closes"].items())[-1]
        verdict["size"] = position_size(
            decided, close, lambda symbol: holding_close(symbol, run_date, not_before=day), rules)
    if verdict["verdict"] != verdict["start"]:
        logger.warning("%s: rating %s set to %s. %s", ticker, verdict["start"], verdict["verdict"], verdict["reason"])
    return {**result, "final_rating": verdict["verdict"], "verdict": verdict}


def _decide(node, limits: dict | None, rules: dict | None = None):
    """The Portfolio Manager's step, whose rating stands only if the run's facts do and
    Python's rules let it.

    Both belong to the step, so no reader of the run, a stream included, sees
    the rating before them.
    """
    def step(state) -> dict:
        result = node(state)
        facts = load_price_facts(state["company_of_interest"], state["trade_date"]) if limits else None
        rows = check_facts({**state, **result}, facts, limits)
        result = {**result, "original_rating": result["final_rating"], "fact_check": rows,
                  "facts_checked": "closes" in (facts or {})}
        if reason := failure_reason(rows):
            logger.warning("%s: rating %s set to REVIEW. %s",
                           state["company_of_interest"], result["original_rating"], reason)
            result = {**result, "final_rating": RATING_REVIEW, "review_reason": reason,
                      "final_trade_decision": f"**Rating**: {RATING_REVIEW}\n\n{reason}\n\n---\n\n"
                                              "The Portfolio Manager's text, which is not a rating to act on:\n\n"
                                              f"{result['final_trade_decision']}"}
        return _with_verdict(state, result, facts, rules) if rules else result
    return step


def _analyst_graph(spec, agent, max_tool_rounds: int):
    """One analyst as a graph of its own: the model and its tools, on a private message history.

    It returns only its report, so analysts running side by side never write the
    same key, and its tool calls never reach the other analysts' messages. After
    ``max_tool_rounds`` rounds of tool calls it is told to write its report, and
    that turn ends it whatever it answers, so a model that keeps calling tools
    cannot run the graph into its recursion limit (#1420).
    """
    output = TypedDict(f"{spec.key.capitalize()}Report", {spec.report_key: str})
    graph = StateGraph(AgentState, output_schema=output)
    graph.add_node("agent", agent if spec.tools else retry_invented_tools(spec.agent_node, agent))
    graph.add_edge(START, "agent")
    if not spec.tools:
        graph.add_edge("agent", END)
        return graph.compile()

    def calls(messages):
        return [call["name"] for m in messages for call in (getattr(m, "tool_calls", None) or [])]

    def rounds(messages) -> int:
        return sum(1 for m in messages if getattr(m, "tool_calls", None))

    def more_or_wrap_up(state) -> str:
        return "wrap_up" if rounds(state["messages"]) >= max_tool_rounds else "agent"

    def wrap_up(state):
        repeated = ", ".join(f"{name} x{n}" for name, n in Counter(calls(state["messages"])).most_common())
        logger.warning("%s used its %d tool rounds (%s); asking for its report",
                       spec.agent_node, max_tool_rounds, repeated)
        return agent({**state, "messages": [*state["messages"], HumanMessage(WRAP_UP)]})

    graph.add_node("tools", ToolNode(list(spec.tools)))
    graph.add_node("wrap_up", wrap_up)
    graph.add_conditional_edges("agent", _tools_or_done, ["tools", END])
    graph.add_conditional_edges("tools", more_or_wrap_up, ["agent", "wrap_up"])
    graph.add_edge("wrap_up", END)
    return graph.compile()


class GraphSetup:
    """Handles the setup and configuration of the agent graph."""

    def __init__(
        self,
        quick_thinking_llm: Any,
        deep_thinking_llm: Any,
        conditional_logic: ConditionalLogic,
        max_tool_rounds: int,
        fact_check: dict | None = None,
        verdict: dict | None = None,
    ):
        """Initialize with required components. ``fact_check`` holds the fact checker's limits
        and ``verdict`` those of the verdict rules."""
        self.quick_thinking_llm = quick_thinking_llm
        self.deep_thinking_llm = deep_thinking_llm
        self.conditional_logic = conditional_logic
        self.max_tool_rounds = max_tool_rounds
        self.fact_check = fact_check
        self.rules = verdict_limits(verdict, fact_check)

    def setup_graph(
        self, selected_analysts=("market", "social", "news", "fundamentals"), memory_node=None,
        price_node=None,
    ):
        """Set up and compile the agent workflow graph.

        Args:
            selected_analysts (list): List of analyst types to include. Options are:
                - "market": Market analyst
                - "social": Sentiment analyst
                - "news": News analyst
                - "fundamentals": Fundamentals analyst
            memory_node: Node that settles past decisions and returns the run's
                ``past_context``. It runs alongside the analysts.
            price_node: Node that checks the run's prices before anything else. The
                run ends there when it sets a ``final_rating``.
        """
        plan = build_analyst_execution_plan(selected_analysts)

        analyst_factories = {
            "market": lambda: create_market_analyst(self.quick_thinking_llm),
            "social": lambda: create_sentiment_analyst(self.quick_thinking_llm),
            "news": lambda: create_news_analyst(self.quick_thinking_llm),
            "fundamentals": lambda: create_fundamentals_analyst(self.quick_thinking_llm),
        }

        can_veto = self.rules is not None       # nobody would read a veto otherwise
        bull_researcher_node = create_bull_researcher(self.quick_thinking_llm, can_veto)
        bear_researcher_node = create_bear_researcher(self.quick_thinking_llm, can_veto)
        research_manager_node = create_research_manager(self.deep_thinking_llm)
        trader_node = create_trader(self.quick_thinking_llm)

        aggressive_analyst = create_aggressive_debator(self.quick_thinking_llm, can_veto)
        neutral_analyst = create_neutral_debator(self.quick_thinking_llm, can_veto)
        conservative_analyst = create_conservative_debator(self.quick_thinking_llm, can_veto)
        portfolio_manager_node = create_portfolio_manager(self.deep_thinking_llm)

        workflow = StateGraph(AgentState)

        for spec in plan.specs:
            workflow.add_node(spec.agent_node,
                              _analyst_graph(spec, analyst_factories[spec.key](), self.max_tool_rounds))

        workflow.add_node("Bull Researcher", retry_invented_tools("Bull Researcher", bull_researcher_node))
        workflow.add_node("Bear Researcher", retry_invented_tools("Bear Researcher", bear_researcher_node))
        workflow.add_node("Research Manager", retry_invented_tools("Research Manager", research_manager_node))
        workflow.add_node("Trader", retry_invented_tools("Trader", trader_node))
        workflow.add_node("Aggressive Analyst", retry_invented_tools("Aggressive Analyst", aggressive_analyst))
        workflow.add_node("Neutral Analyst", retry_invented_tools("Neutral Analyst", neutral_analyst))
        workflow.add_node("Conservative Analyst", retry_invented_tools("Conservative Analyst", conservative_analyst))
        workflow.add_node("Portfolio Manager",
                          _decide(retry_invented_tools("Portfolio Manager", portfolio_manager_node), self.fact_check, self.rules))

        # The analysts work at the same time; the research debate starts once
        # every one of them has filed its report. The memory log settles past
        # decisions alongside them: only the Portfolio Manager reads its lessons.
        first_steps = [spec.agent_node for spec in plan.specs]
        if memory_node is not None:
            workflow.add_node("Memory Log", memory_node)
            first_steps.append("Memory Log")
        if price_node is None:
            for node in first_steps:
                workflow.add_edge(START, node)
        else:
            workflow.add_node("Price Check", price_node)
            workflow.add_edge(START, "Price Check")
            workflow.add_conditional_edges(
                "Price Check",
                lambda state: END if state.get("final_rating") else first_steps,
                [*first_steps, END],
            )
        workflow.add_edge(first_steps, "Bull Researcher")

        # Both research-debate edges share the complete DEBATE_PATH_MAP (#1088).
        for debate_node in ("Bull Researcher", "Bear Researcher"):
            workflow.add_conditional_edges(
                debate_node,
                self.conditional_logic.should_continue_debate,
                DEBATE_PATH_MAP,
            )
        workflow.add_edge("Research Manager", "Trader")
        workflow.add_edge("Trader", "Aggressive Analyst")
        # All three risk edges share the complete RISK_ANALYSIS_PATH_MAP (#1088).
        for risk_node in ("Aggressive Analyst", "Conservative Analyst", "Neutral Analyst"):
            workflow.add_conditional_edges(
                risk_node,
                self.conditional_logic.should_continue_risk_analysis,
                RISK_ANALYSIS_PATH_MAP,
            )

        workflow.add_edge("Portfolio Manager", END)

        return workflow
