"""StockAI's run settings: the package's DEFAULT_CONFIG with this project's choices.

    from stockai_config import STOCKAI_CONFIG
    graph = TradingAgentsGraph(config=STOCKAI_CONFIG)
"""

from copy import deepcopy
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR.parent / ".env"

# Before the package import, which reads the environment into DEFAULT_CONFIG.
# This file's keys win over older ones left in the shell or another .env.
load_dotenv(ENV_FILE, override=True)

from tradingagents.default_config import DEFAULT_CONFIG  # noqa: E402

STOCKAI_CONFIG = deepcopy(DEFAULT_CONFIG)
# Temperature stays unset: current Claude models reject it.
STOCKAI_CONFIG.update({
    "llm_provider": "anthropic",
    "deep_think_llm": "claude-sonnet-5-6",
    "quick_think_llm": "claude-haiku-5-5",
    "results_dir": str(PROJECT_DIR / "results"),
    "memory_log_path": str(PROJECT_DIR / "memory" / "trading_memory.md"),
    "data_cache_dir": str(PROJECT_DIR / "data_cache"),
    "checkpoint_enabled": True,
    # The longest reply, thinking included, in normal and evaluation runs alike. One cut off
    # here is a failed step. The evaluation's spending cap sets aside this much for each call.
    "max_tokens": 16_000,
    # Reddit shut down the RSS feeds this version reads (404 since November 2026).
    "reddit_enabled": False,
    # The fact checker (tradingagents/agents/fact_check.py), all in percent.
    "fact_check": {
        "price_pct": 2.0,           # a stated current price from the last close: FAIL beyond it
        "indicator_pct": 1.0,       # a quoted indicator from the verified snapshot: WARN
        "entry_pct": 20.0,          # an entry from the last close: WARN
        "stop_pct": 40.0,           # a stop from the last close: WARN
        "same_level_pct": 1.0,      # the Trader's reasoning from its own fields: WARN
        "portfolio_pct": 1.0,       # stated cash, shares or average cost from the portfolio file: FAIL
    },
    # The rules a Buy or Overweight must pass (tradingagents/agents/verdict.py). A failed one
    # makes it "No trade". The entry's distance from the last close is entry_pct above.
    # No agent is told any of these.
    "verdict": {
        "fast_average_days": 50,    # rule 1: the last close is above both averages
        "slow_average_days": 200,
        "month_days": 21,           # rule 1: trading days in the month the slow average may not fall over
        "max_stop_pct": 8.0,        # rule 2: how far the stop may be below the entry
        "min_reward_risk": 2.5,     # rule 3: (target - entry) / (entry - stop)
        "risk_per_trade_pct": 0.75,     # rule 4: of the account value, lost if the stop is hit
        "max_position_pct": 12.5,   # rule 5: of the account value, with the shares held
        "earnings_days": 7,         # rule 6: no report this many calendar days ahead
        "year_days": 252,           # trading days behind the 52-week high, which is only shown
    },
})
STOCKAI_CONFIG["data_vendors"].update({
    "core_stock_apis": "polygon,yfinance",
    "technical_indicators": "polygon,yfinance",
    "news_data": "polygon,yfinance",    # global news and insider trades stay on Yahoo
    "fundamental_data": "sec_edgar,yfinance",
})
