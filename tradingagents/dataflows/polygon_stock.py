"""
polygon_stock.py
────────────────
Polygon.io data vendor for TradingAgents (paid account).

Implements vendor functions for all four data categories:

  get_polygon_data_online       →  core_stock_apis / get_stock_data
  get_polygon_indicators_window →  technical_indicators / get_indicators
  get_polygon_news              →  news_data / get_news
  get_polygon_global_news       →  news_data / get_global_news
  get_polygon_fundamentals      →  fundamental_data / get_fundamentals
                                   (Polygon company details + Finviz for
                                    Forward P/E and PEG ratio)
  get_polygon_balance_sheet     →  fundamental_data / get_balance_sheet
  get_polygon_cashflow          →  fundamental_data / get_cashflow
  get_polygon_income_statement  →  fundamental_data / get_income_statement

Insider transactions remain on yfinance (Polygon does not expose this).
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from typing import Annotated

import pandas as pd


def _polygon_client():
    """Return an authenticated Polygon RESTClient, raising clearly on misconfiguration."""
    try:
        from polygon import RESTClient
    except ImportError as exc:
        raise ImportError(
            "polygon-api-client is required. Install it with: pip install polygon-api-client"
        ) from exc
    api_key = os.getenv("POLYGON_API_KEY", "")
    if not api_key or api_key == "your_polygon_key_here":
        raise RuntimeError(
            "POLYGON_API_KEY is not set in your .env file. Cannot use Polygon data vendor."
        )
    return RESTClient(api_key=api_key)


def _fetch_daily_bars(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch adjusted daily OHLCV bars from Polygon.io.

    Returns a DataFrame indexed by Date with columns [Open, High, Low, Close, Volume].
    """
    client = _polygon_client()
    rows: list[dict] = []
    delay = 5  # paid accounts have high rate limits; short retry gap is fine

    for attempt in range(3):
        try:
            bars = client.list_aggs(
                ticker=symbol.upper(),
                multiplier=1,
                timespan="day",
                from_=start_date,
                to=end_date,
                adjusted=True,
                sort="asc",
                limit=50_000,
            )
            rows = [
                {
                    "Date": pd.Timestamp(b.timestamp, unit="ms", tz="UTC")
                    .tz_localize(None)
                    .normalize(),
                    "Open": round(b.open, 2),
                    "High": round(b.high, 2),
                    "Low": round(b.low, 2),
                    "Close": round(b.close, 2),
                    "Volume": b.volume,
                }
                for b in bars
            ]
            break
        except Exception as exc:
            if "429" in str(exc) and attempt < 2:
                print(f"[polygon_stock] Rate limit hit — waiting {delay}s (attempt {attempt + 1}/3) …")
                time.sleep(delay)
                delay *= 2
            else:
                raise

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    df.index.name = "Date"
    return df


# ── core_stock_apis ───────────────────────────────────────────────────────────

def get_polygon_data_online(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Fetch daily OHLCV from Polygon.io and return as a CSV string."""
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    df = _fetch_daily_bars(symbol, start_date, end_date)

    if df.empty:
        return f"No data found for symbol '{symbol}' between {start_date} and {end_date}"

    header = (
        f"# Stock data for {symbol.upper()} from {start_date} to {end_date}\n"
        f"# Source: Polygon.io\n"
        f"# Total records: {len(df)}\n"
        f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )
    return header + df.to_csv()


# ── technical_indicators ──────────────────────────────────────────────────────

def get_polygon_indicators_window(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to compute"],
    curr_date: Annotated[str, "The current trading date, YYYY-mm-dd"],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    """
    Calculate stockstats technical indicators sourced from Polygon OHLCV data.

    Pre-populates the Polygon cache so that the shared load_ohlcv utility
    picks it up, then delegates indicator maths to the existing stockstats
    pipeline.  Falls back to yfinance indicators if Polygon is unavailable.
    """
    from .y_finance import get_stock_stats_indicators_window

    try:
        from .stockstats_utils import _ensure_polygon_cache
        _ensure_polygon_cache(symbol, curr_date)
    except Exception as exc:
        print(
            f"[polygon_stock] Could not pre-populate Polygon cache for "
            f"{symbol}: {exc}. Falling back to yfinance indicators."
        )

    return get_stock_stats_indicators_window(symbol, indicator, curr_date, look_back_days)


# ── news_data ─────────────────────────────────────────────────────────────────

def get_polygon_news(
    ticker: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """
    Fetch ticker-specific news from Polygon.io's news API.

    Returns articles published between start_date and end_date, formatted
    the same way as get_news_yfinance so the News Analyst agent sees a
    consistent input regardless of vendor.
    """
    try:
        client = _polygon_client()

        # end_date inclusive: advance by one day for the gte/lte filter
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

        articles = list(client.list_ticker_news(
            ticker=ticker.upper(),
            published_utc_gte=start_date,
            published_utc_lte=end_dt.strftime("%Y-%m-%d"),
            order="desc",
            limit=50,
        ))

        if not articles:
            return f"No news found for {ticker} between {start_date} and {end_date}"

        news_str = ""
        for a in articles:
            title = getattr(a, "title", "No title")
            publisher = ""
            pub = getattr(a, "publisher", None)
            if pub:
                publisher = getattr(pub, "name", "") or getattr(pub, "homepage_url", "")
            description = getattr(a, "description", "") or ""
            url = getattr(a, "article_url", "")
            pub_date = getattr(a, "published_utc", "")

            news_str += f"### {title}"
            if publisher:
                news_str += f" (source: {publisher})"
            if pub_date:
                news_str += f"  [{pub_date[:10]}]"
            news_str += "\n"
            if description:
                news_str += f"{description}\n"
            if url:
                news_str += f"Link: {url}\n"
            news_str += "\n"

        return f"## {ticker} News, from {start_date} to {end_date}:\n\n{news_str}"

    except Exception as exc:
        return f"Error fetching Polygon news for {ticker}: {exc}"


def get_polygon_global_news(
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "Number of days to look back"] = 7,
    limit: Annotated[int, "Maximum number of articles to return"] = 10,
) -> str:
    """
    Fetch broad market / macro news from Polygon.io (no ticker filter).

    Uses major market ETF tickers as proxies for market-wide news since
    Polygon's news endpoint requires a ticker.  Deduplicates by title.
    """
    try:
        client = _polygon_client()

        curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
        start_dt = curr_dt - timedelta(days=look_back_days)
        start_date = start_dt.strftime("%Y-%m-%d")

        # Broad-market proxies for macro/global news
        market_tickers = ["SPY", "QQQ", "IWM", "DIA", "VIX"]

        seen_titles: set[str] = set()
        all_articles: list = []

        for proxy in market_tickers:
            if len(all_articles) >= limit * 2:
                break
            try:
                batch = list(client.list_ticker_news(
                    ticker=proxy,
                    published_utc_gte=start_date,
                    published_utc_lte=curr_date,
                    order="desc",
                    limit=20,
                ))
                for a in batch:
                    title = getattr(a, "title", "")
                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        all_articles.append(a)
            except Exception:
                continue

        if not all_articles:
            return f"No global market news found for {curr_date}"

        # Sort by published date descending and cap
        all_articles.sort(
            key=lambda a: getattr(a, "published_utc", ""),
            reverse=True,
        )
        all_articles = all_articles[:limit]

        news_str = ""
        for a in all_articles:
            title = getattr(a, "title", "No title")
            publisher = ""
            pub = getattr(a, "publisher", None)
            if pub:
                publisher = getattr(pub, "name", "") or getattr(pub, "homepage_url", "")
            description = getattr(a, "description", "") or ""
            url = getattr(a, "article_url", "")
            pub_date = getattr(a, "published_utc", "")

            news_str += f"### {title}"
            if publisher:
                news_str += f" (source: {publisher})"
            if pub_date:
                news_str += f"  [{pub_date[:10]}]"
            news_str += "\n"
            if description:
                news_str += f"{description}\n"
            if url:
                news_str += f"Link: {url}\n"
            news_str += "\n"

        return f"## Global Market News, from {start_date} to {curr_date}:\n\n{news_str}"

    except Exception as exc:
        return f"Error fetching Polygon global news: {exc}"


# ── fundamental_data helpers ──────────────────────────────────────────────────

def _fetch_finviz_valuation(ticker: str) -> dict:
    """
    Fetch Forward P/E and PEG ratio from Finviz.
    Returns an empty dict if finvizfinance is not installed or the call fails.
    """
    try:
        from finvizfinance.quote import finvizfinance
        fvf = finvizfinance(ticker.upper())
        # Method name varies across package versions
        if hasattr(fvf, "ticker_fundament"):
            data = fvf.ticker_fundament()
        elif hasattr(fvf, "ticker_fundaments"):
            data = fvf.ticker_fundaments()
        elif hasattr(fvf, "ticker_fundamentals"):
            data = fvf.ticker_fundamentals()
        else:
            raise AttributeError(f"Cannot find fundamentals method on finvizfinance object. Available: {[m for m in dir(fvf) if not m.startswith('_')]}")
        result = {}
        fwd_pe = data.get("Forward P/E")
        peg = data.get("PEG")
        if fwd_pe and fwd_pe != "-":
            result["Forward P/E"] = fwd_pe
        if peg and peg != "-":
            result["PEG Ratio"] = peg
        return result
    except Exception as exc:
        print(f"[polygon_stock] Finviz valuation fetch failed for {ticker}: {exc}")
        return {}


def _fetch_polygon_financials(
    ticker: str,
    statement_key: str,
    freq: str,
    curr_date: str | None,
) -> str:
    """
    Fetch a financial statement (income_statement / balance_sheet /
    cash_flow_statement) from Polygon's vX/reference/financials endpoint.

    Returns a CSV-formatted string suitable for LLM consumption.
    """
    client = _polygon_client()
    timeframe = "quarterly" if freq.lower() == "quarterly" else "annual"
    limit = 8 if timeframe == "quarterly" else 4

    kwargs: dict = {
        "ticker": ticker.upper(),
        "timeframe": timeframe,
        "order": "desc",
        "limit": limit,
    }
    if curr_date:
        kwargs["period_of_report_date_lte"] = curr_date

    try:
        results = list(client.vx.list_stock_financials(**kwargs))
    except Exception as exc:
        return f"Error fetching Polygon financials for {ticker}: {exc}"

    if not results:
        return f"No {statement_key.replace('_', ' ')} data found for {ticker}"

    # Collect ordered line items and per-period values
    periods: list[str] = []
    item_order: dict[str, int] = {}   # label -> sort order
    matrix: dict[str, dict[str, str]] = {}  # label -> {period -> value}

    for r in results:
        period_label = f"{getattr(r, 'fiscal_year', '?')} {getattr(r, 'fiscal_period', '?')}"
        periods.append(period_label)

        financials = getattr(r, "financials", None)
        if financials is None:
            continue
        stmt = getattr(financials, statement_key, None)
        if stmt is None:
            continue
        # Polygon returns statement objects (BalanceSheet, IncomeStatement, etc.)
        # with named attributes — use vars() to iterate over their fields.
        stmt_dict = vars(stmt) if not isinstance(stmt, dict) else stmt

        for _key, item in stmt_dict.items():
            label = getattr(item, "label", _key)
            value = getattr(item, "value", None)
            order = getattr(item, "order", 999)

            item_order.setdefault(label, order if order is not None else 999)
            matrix.setdefault(label, {})[period_label] = (
                f"{value:,.0f}" if isinstance(value, (int, float)) else str(value or "")
            )

    header = (
        f"# {statement_key.replace('_', ' ').title()} for {ticker.upper()} ({timeframe})\n"
        f"# Source: Polygon.io\n"
        f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )

    rows = ["Item," + ",".join(periods)]
    for label in sorted(matrix, key=lambda l: item_order.get(l) or 999):
        vals = [matrix[label].get(p, "") for p in periods]
        rows.append(f"{label}," + ",".join(vals))

    return header + "\n".join(rows)


# ── fundamental_data vendor functions ────────────────────────────────────────

def get_polygon_fundamentals(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (not used for overview)"] = None,
) -> str:
    """
    Company overview from Polygon.io with Forward P/E and PEG from Finviz.
    """
    try:
        client = _polygon_client()
        details = client.get_ticker_details(ticker.upper())
    except Exception as exc:
        return f"Error fetching Polygon ticker details for {ticker}: {exc}"

    lines = [
        f"# Company Fundamentals for {ticker.upper()}",
        f"# Sources: Polygon.io (company data) + Finviz (valuation ratios)",
        f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    if details:
        fields = [
            ("Name",                  getattr(details, "name", None)),
            ("Description",           getattr(details, "description", None)),
            ("Sector / SIC",          getattr(details, "sic_description", None)),
            ("SIC Code",              getattr(details, "sic_code", None)),
            ("Market Cap",            getattr(details, "market_cap", None)),
            ("Shares Outstanding",    getattr(details, "share_class_shares_outstanding", None)),
            ("Weighted Shares Out.",  getattr(details, "weighted_shares_outstanding", None)),
            ("Total Employees",       getattr(details, "total_employees", None)),
            ("Primary Exchange",      getattr(details, "primary_exchange", None)),
            ("List Date",             getattr(details, "list_date", None)),
            ("Currency",              getattr(details, "currency_name", None)),
            ("Homepage",              getattr(details, "homepage_url", None)),
        ]
        for label, value in fields:
            if value is not None:
                # Format large numbers with commas
                if isinstance(value, (int, float)) and abs(value) > 1000:
                    value = f"{value:,.0f}"
                lines.append(f"{label}: {value}")

    # Forward P/E and PEG from Finviz
    ratios = _fetch_finviz_valuation(ticker)
    if ratios:
        lines.append("")
        lines.append("## Valuation Ratios (Finviz)")
        for k, v in ratios.items():
            lines.append(f"{k}: {v}")
    else:
        lines.append("\n(Forward P/E and PEG ratio unavailable — Finviz not reachable)")

    return "\n".join(lines)


def get_polygon_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None,
) -> str:
    """Fetch balance sheet from Polygon.io's financial statements API."""
    return _fetch_polygon_financials(ticker, "balance_sheet", freq, curr_date)


def get_polygon_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None,
) -> str:
    """Fetch cash flow statement from Polygon.io's financial statements API."""
    return _fetch_polygon_financials(ticker, "cash_flow_statement", freq, curr_date)


def get_polygon_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None,
) -> str:
    """Fetch income statement from Polygon.io's financial statements API."""
    return _fetch_polygon_financials(ticker, "income_statement", freq, curr_date)
