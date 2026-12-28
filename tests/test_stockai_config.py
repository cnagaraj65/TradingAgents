"""The local StockAI settings: what they set, and what they leave to the package."""

import subprocess
from pathlib import Path

import pytest

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients.factory import build_llm_kwargs

PROJECT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture
def stockai():
    import stockai_config
    return stockai_config


def test_models_and_checkpointing(stockai):
    config = stockai.STOCKAI_CONFIG
    assert config["llm_provider"] == "anthropic"
    assert config["deep_think_llm"] == "claude-sonnet-5-6"
    assert config["quick_think_llm"] == "claude-haiku-5-5"
    assert config["checkpoint_enabled"] is True


def test_statements_come_from_sec_edgar_then_yahoo(stockai):
    vendors = stockai.STOCKAI_CONFIG["data_vendors"]
    assert vendors["fundamental_data"] == "sec_edgar,yfinance"
    # The other categories keep the package's vendors.
    assert set(vendors) == set(DEFAULT_CONFIG["data_vendors"])


def test_prices_indicators_and_news_come_from_polygon_then_yahoo(stockai):
    vendors = stockai.STOCKAI_CONFIG["data_vendors"]
    for category in ("core_stock_apis", "technical_indicators", "news_data"):
        assert vendors[category] == "polygon,yfinance"
        assert DEFAULT_CONFIG["data_vendors"][category] == "yfinance"


def test_reddit_is_off(stockai):
    # Reddit shut down the feeds this version reads.
    assert stockai.STOCKAI_CONFIG["reddit_enabled"] is False


def test_temperature_is_never_sent(stockai):
    # Current Claude models reject it.
    assert "temperature" not in build_llm_kwargs(stockai.STOCKAI_CONFIG)


def test_replies_are_limited_to_16000_tokens(stockai):
    # Normal runs and the evaluation share this setting, so the test measures the system in use.
    assert stockai.STOCKAI_CONFIG["max_tokens"] == 16_000
    assert build_llm_kwargs(stockai.STOCKAI_CONFIG)["max_tokens"] == 16_000


def test_results_stay_in_this_project_and_out_of_git(stockai):
    results = Path(stockai.STOCKAI_CONFIG["results_dir"])
    assert results == PROJECT_DIR / "results"
    log = results / "MDU" / "TradingAgentsStrategy_logs" / "full_states_log_2026-05-07.json"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(log)], cwd=PROJECT_DIR)
    assert ignored.returncode == 0


def test_memory_log_and_cache_stay_in_this_project_and_out_of_git(stockai):
    memory_log = Path(stockai.STOCKAI_CONFIG["memory_log_path"])
    cache = Path(stockai.STOCKAI_CONFIG["data_cache_dir"])
    assert memory_log == PROJECT_DIR / "memory" / "trading_memory.md"
    assert cache == PROJECT_DIR / "data_cache"
    # The log is written with lock files beside it; the cache holds the checkpoints.
    for path in (memory_log, Path(f"{memory_log}.settle.lock"), cache / "checkpoints" / "DELL.db"):
        assert subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=PROJECT_DIR).returncode == 0


def test_keys_are_read_from_the_stockai_env_file(stockai):
    env_file = stockai.ENV_FILE
    assert env_file == PROJECT_DIR.parent / ".env"


def test_the_package_defaults_are_not_changed(stockai):
    assert stockai.STOCKAI_CONFIG["data_vendors"] is not DEFAULT_CONFIG["data_vendors"]
    assert DEFAULT_CONFIG["llm_provider"] == "openai"
    assert DEFAULT_CONFIG["checkpoint_enabled"] is False
