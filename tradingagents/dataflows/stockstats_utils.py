import time
import logging
import os

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError
from stockstats import wrap
from typing import Annotated
from .config import get_config

logger = logging.getLogger(__name__)


def yf_retry(func, max_retries=3, base_delay=2.0):
    """Execute a yfinance call with exponential backoff on rate limits.

    yfinance raises YFRateLimitError on HTTP 429 responses but does not
    retry them internally. This wrapper adds retry logic specifically
    for rate limits. Other exceptions propagate immediately.
    """
    for attempt in range(max_retries + 1):
        try:
            return func()
        except YFRateLimitError:
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                logger.warning(f"Yahoo Finance rate limited, retrying in {delay:.0f}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(delay)
            else:
                raise


def _clean_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize a stock DataFrame for stockstats: parse dates, drop invalid rows, fill price gaps."""
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"]).copy()

    price_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
    data[price_cols] = data[price_cols].apply(pd.to_numeric, errors="coerce")
    data = data.dropna(subset=["Close"]).copy()
    data[price_cols] = data[price_cols].ffill().bfill()

    return data


def _ensure_polygon_cache(symbol: str, curr_date: str) -> str | None:
    """
    Download 5 years of daily bars from Polygon.io and save to the data cache.

    Returns the cache file path on success, or None if Polygon is unavailable.
    Called by polygon_stock.py before indicator calculations so that
    load_ohlcv picks up the Polygon data instead of fetching from yfinance.
    """
    try:
        from polygon import RESTClient
    except ImportError:
        return None

    polygon_key = os.getenv("POLYGON_API_KEY", "")
    if not polygon_key or polygon_key == "your_polygon_key_here":
        return None

    config = get_config()
    today_date = pd.Timestamp.today()
    start_date = today_date - pd.DateOffset(years=5)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = today_date.strftime("%Y-%m-%d")

    os.makedirs(config["data_cache_dir"], exist_ok=True)
    data_file = os.path.join(
        config["data_cache_dir"],
        f"{symbol}-Polygon-data-{start_str}-{end_str}.csv",
    )

    if os.path.exists(data_file):
        return data_file  # already cached

    client = RESTClient(api_key=polygon_key)
    delay = 5
    rows: list[dict] = []

    for attempt in range(3):
        try:
            bars = client.list_aggs(
                ticker=symbol.upper(),
                multiplier=1,
                timespan="day",
                from_=start_str,
                to=end_str,
                adjusted=True,
                sort="asc",
                limit=50_000,
            )
            rows = [
                {
                    "Date": pd.Timestamp(b.timestamp, unit="ms", tz="UTC")
                    .tz_localize(None)
                    .normalize(),
                    "Open": b.open,
                    "High": b.high,
                    "Low": b.low,
                    "Close": b.close,
                    "Volume": b.volume,
                }
                for b in bars
            ]
            break
        except Exception as exc:
            if "429" in str(exc) and attempt < 2:
                logger.warning(
                    f"Polygon rate limit — waiting {delay}s (attempt {attempt + 1}/3)"
                )
                time.sleep(delay)
                delay *= 2
            else:
                raise

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df.to_csv(data_file, index=False)
    return data_file


def load_ohlcv(symbol: str, curr_date: str) -> pd.DataFrame:
    """Fetch OHLCV data with caching, filtered to prevent look-ahead bias.

    Uses Polygon.io when POLYGON_API_KEY is set in the environment;
    falls back to yfinance otherwise.  On subsequent calls the cache
    is reused.  Rows after curr_date are filtered out so backtests
    never see future prices.
    """
    config = get_config()
    curr_date_dt = pd.to_datetime(curr_date)

    today_date = pd.Timestamp.today()
    start_date = today_date - pd.DateOffset(years=5)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = today_date.strftime("%Y-%m-%d")

    os.makedirs(config["data_cache_dir"], exist_ok=True)

    # Prefer Polygon when a valid API key is present
    polygon_key = os.getenv("POLYGON_API_KEY", "")
    use_polygon = bool(polygon_key and polygon_key != "your_polygon_key_here")

    if use_polygon:
        data_file = os.path.join(
            config["data_cache_dir"],
            f"{symbol}-Polygon-data-{start_str}-{end_str}.csv",
        )
    else:
        data_file = os.path.join(
            config["data_cache_dir"],
            f"{symbol}-YFin-data-{start_str}-{end_str}.csv",
        )

    if os.path.exists(data_file):
        data = pd.read_csv(data_file, on_bad_lines="skip")
    elif use_polygon:
        polygon_file = _ensure_polygon_cache(symbol, curr_date)
        if polygon_file and os.path.exists(polygon_file):
            data = pd.read_csv(polygon_file, on_bad_lines="skip")
        else:
            # Polygon failed — fall back to yfinance silently
            logger.warning(
                f"[load_ohlcv] Polygon fetch failed for {symbol}; "
                "falling back to yfinance."
            )
            data = yf_retry(lambda: yf.download(
                symbol,
                start=start_str,
                end=end_str,
                multi_level_index=False,
                progress=False,
                auto_adjust=True,
            ))
            data = data.reset_index()
            data.to_csv(data_file, index=False)
    else:
        data = yf_retry(lambda: yf.download(
            symbol,
            start=start_str,
            end=end_str,
            multi_level_index=False,
            progress=False,
            auto_adjust=True,
        ))
        data = data.reset_index()
        data.to_csv(data_file, index=False)

    data = _clean_dataframe(data)

    # Filter to curr_date to prevent look-ahead bias in backtesting
    data = data[data["Date"] <= curr_date_dt]

    return data


def filter_financials_by_date(data: pd.DataFrame, curr_date: str) -> pd.DataFrame:
    """Drop financial statement columns (fiscal period timestamps) after curr_date.

    yfinance financial statements use fiscal period end dates as columns.
    Columns after curr_date represent future data and are removed to
    prevent look-ahead bias.
    """
    if not curr_date or data.empty:
        return data
    cutoff = pd.Timestamp(curr_date)
    mask = pd.to_datetime(data.columns, errors="coerce") <= cutoff
    return data.loc[:, mask]


class StockstatsUtils:
    @staticmethod
    def get_stock_stats(
        symbol: Annotated[str, "ticker symbol for the company"],
        indicator: Annotated[
            str, "quantitative indicators based off of the stock data for the company"
        ],
        curr_date: Annotated[
            str, "curr date for retrieving stock price data, YYYY-mm-dd"
        ],
    ):
        data = load_ohlcv(symbol, curr_date)
        df = wrap(data)
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
        curr_date_str = pd.to_datetime(curr_date).strftime("%Y-%m-%d")

        df[indicator]  # trigger stockstats to calculate the indicator
        matching_rows = df[df["Date"].str.startswith(curr_date_str)]

        if not matching_rows.empty:
            indicator_value = matching_rows[indicator].values[0]
            return indicator_value
        else:
            return "N/A: Not a trading day (weekend or holiday)"
