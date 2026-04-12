from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

import os
from dotenv import load_dotenv

# Load environment variables from parent project .env (has valid API keys)
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# Create a custom config
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "anthropic"
config["backend_url"] = None  # Clear OpenAI default URL so Anthropic uses its own endpoint
config["deep_think_llm"] = "claude-sonnet-4-6"         # Complex reasoning (analysts, researchers)
config["quick_think_llm"] = "claude-haiku-4-5-20251001"  # Fast tasks (routing, summaries)
config["max_debate_rounds"] = 1

# Configure data vendors (yfinance = free, no extra API keys needed)
config["data_vendors"] = {
    "core_stock_apis": "yfinance",
    "technical_indicators": "yfinance",
    "fundamental_data": "yfinance",
    "news_data": "yfinance",
}

# Initialize with custom config
ta = TradingAgentsGraph(debug=True, config=config)

# forward propagate
_, decision = ta.propagate("NVDA", "2024-05-10")
print(decision)

# Memorize mistakes and reflect
# ta.reflect_and_remember(1000) # parameter is the position returns
