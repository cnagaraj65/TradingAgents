from typing import Annotated

from langgraph.graph import MessagesState
from typing_extensions import TypedDict


# Researcher team state
class InvestDebateState(TypedDict):
    bull_history: Annotated[
        str, "Bullish Conversation history"
    ]
    bear_history: Annotated[
        str, "Bearish Conversation history"
    ]
    history: Annotated[str, "Conversation history"]
    current_response: Annotated[str, "Latest response"]
    count: Annotated[int, "Length of the current conversation"]


# Risk management team state
class RiskDebateState(TypedDict):
    aggressive_history: Annotated[
        str, "Aggressive Agent's Conversation history"
    ]
    conservative_history: Annotated[
        str, "Conservative Agent's Conversation history"
    ]
    neutral_history: Annotated[
        str, "Neutral Agent's Conversation history"
    ]
    history: Annotated[str, "Conversation history"]
    latest_speaker: Annotated[str, "Analyst that spoke last"]
    current_aggressive_response: Annotated[
        str, "Latest response by the aggressive analyst"
    ]
    current_conservative_response: Annotated[
        str, "Latest response by the conservative analyst"
    ]
    current_neutral_response: Annotated[
        str, "Latest response by the neutral analyst"
    ]
    count: Annotated[int, "Length of the current conversation"]


class AgentState(MessagesState):
    company_of_interest: Annotated[str, "Company that we are interested in trading"]
    asset_type: Annotated[str, "Asset type under analysis such as stock or crypto"]
    instrument_context: Annotated[str, "Deterministic ticker identity resolved at run start"]
    trade_date: Annotated[str, "The analysis date; data is served as of it"]
    price_check: Annotated[dict, "The run date, the price date and the state of the prices (see price_check), written by the Price Check step"]

    # research step
    market_report: Annotated[str, "Report from the Market Analyst"]
    sentiment_report: Annotated[str, "Report from the Sentiment Analyst"]
    news_report: Annotated[str, "Report from the News Analyst on company and world news"]
    fundamentals_report: Annotated[str, "Report from the Fundamentals Analyst"]

    # researcher team discussion step
    investment_debate_state: Annotated[
        InvestDebateState, "Current state of the debate on if to invest or not"
    ]
    investment_plan: Annotated[str, "Investment plan from the Research Manager"]

    trader_investment_plan: Annotated[str, "Transaction proposal from the Trader"]

    # risk management team discussion step
    risk_debate_state: Annotated[
        RiskDebateState, "Current state of the debate on evaluating risk"
    ]
    final_trade_decision: Annotated[str, "Final decision from the Portfolio Manager"]
    final_rating: Annotated[str, "The run's rating: the Portfolio Manager's 5-tier one, REVIEW, or the 'No trade' of the verdict rules"]
    last_close_used: Annotated[dict, "The last close the Trader and the Portfolio Manager each say they used, by agent; None where one gave none"]
    levels: Annotated[dict, "The Trader's action, sizing, entry and stop and the Portfolio Manager's target from their typed fields, each level with the agent who gave it"]
    vetoes: Annotated[list, "What the debate agents gave as vetoes, in the order they spoke; absent when they are not asked"]
    earnings: Annotated[dict, "The next earnings date, or why it is not known; absent when the verdict rules are off"]
    verdict: Annotated[dict, "Python's verdict on the rating with every rule, veto and level behind it (see agents/verdict.py). No agent reads it"]
    original_rating: Annotated[str, "The Portfolio Manager's rating before the fact check and the verdict rules, which may change final_rating"]
    fact_check: Annotated[list, "Every claim the fact checker compared with the run's own data (see fact_check)"]
    facts_checked: Annotated[bool, "Whether the stated prices, levels and holdings were compared with the run's own data"]
    review_reason: Annotated[str, "Why Python set the rating to REVIEW; absent when it did not"]
    past_context: Annotated[str, "Memory log context for the Portfolio Manager (same-ticker decisions + cross-ticker lessons), written by the Memory Log step"]
    memory_note: Annotated[str, "What the Memory Log step could not settle or read this run, for the report; empty when all went well"]
    portfolio_context: Annotated[str, "Caller-supplied holdings and cash, rendered at run start; empty when not provided"]
    portfolio: Annotated[dict | None, "The same holdings and cash as the fields of PortfolioContext, for the fact checker; None when not provided"]
