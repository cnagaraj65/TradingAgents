"""Polygon.io, renamed Massive: daily prices and company news for US stocks and ETFs.

The vendor keeps the name ``polygon`` and the key ``POLYGON_API_KEY``; requests go
through ``massive``, the renamed official client (``pip install ".[polygon]"``).

Two limits of its prices, which hold for Yahoo's as well except where noted:

- They are restated for every split up to the download; ``prices`` takes out the
  splits after the run's date. Unlike Yahoo's, they are not restated for dividends.
- A bar belongs to a ticker, not to a company. When a ticker has been reused, one
  series holds bars of two securities; ``prices`` drops the older one's (``ownership``).
"""

import contextlib
import json
import os
import re
from collections.abc import Callable
from datetime import datetime, timedelta

import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import in_window
from tradingagents.dataflows.errors import (
    NoMarketDataError,
    VendorError,
    VendorNotConfiguredError,
    VendorUnavailableError,
)
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.news import _format_articles
from tradingagents.dataflows.vendors.yahoo.ohlcv import cached_ohlcv

SOURCE = {"source": "Polygon (Massive)", "adjustment": "adjusted for splits, not dividends"}

# A US ticker, with at most a one-letter share class. Yahoo writes the class with a
# dash and Polygon with a dot; a dotted symbol is a foreign listing (BP.L).
_US_TICKER = re.compile(r"[A-Z]{1,5}(-[A-Z])?")


# A daily bar is stamped at the start of its trading day in New York: midnight up
# to 2026-12-04, and since 2026-12-07 at 21:00 on the evening before.
_DAY_STARTS_BEFORE_MIDNIGHT = pd.Timedelta(hours=3)


def _trading_dates(stamps: list[int]) -> pd.DatetimeIndex:
    """Each bar's trading date, as midnight in New York.

    Refused when a date falls on a weekend or does not follow the one before it:
    the stamps have then changed again, and every price would sit under a wrong day.
    """
    starts = pd.to_datetime(stamps, unit="ms", utc=True).tz_convert("America/New_York")
    dates = (starts + _DAY_STARTS_BEFORE_MIDNIGHT).normalize()
    if (dates.dayofweek > 4).any() or not (dates.is_monotonic_increasing and dates.is_unique):
        raise VendorUnavailableError("Polygon's bars could not be matched to a trading date")
    return dates


class _StrictJson:
    """JSON for the client that raises where the client would stop quietly.

    The client logs a page it cannot read and ends there, so a broken answer
    would pass for an empty or a complete one.
    """

    @staticmethod
    def loads(text: str):
        try:
            answer = json.loads(text)
        except ValueError:
            answer = None
        if not isinstance(answer, dict) or answer.get("status") == "ERROR":
            raise VendorUnavailableError("Polygon sent an answer that could not be read")
        return answer


def _api_key() -> str:
    key = os.environ.get("POLYGON_API_KEY", "").strip()
    if not key:
        raise VendorNotConfiguredError("POLYGON_API_KEY is not set")
    return key


def _ask(read: Callable):
    """``read(client)``, with every failure raised as a VendorError.

    ``read`` must exhaust what it needs from the client's iterators: they make
    their requests as they are read. An error is raised with the key removed and
    nothing chained to it, for the reasons in ``net.get_scrubbed``.
    """
    key = _api_key()
    try:
        from massive import RESTClient
    except ImportError:
        raise VendorNotConfiguredError(
            'the Polygon client is not installed; pip install ".[polygon]"') from None
    try:
        return read(RESTClient(api_key=key, custom_json=_StrictJson))
    except VendorError:
        raise
    except Exception as exc:
        reason = str(exc).replace(key, "***")[:200]
        error = VendorUnavailableError(f"Polygon request failed: {type(exc).__name__}: {reason}")
    raise error


def _us_ticker(symbol: str, canonical: str) -> str:
    if not _US_TICKER.fullmatch(canonical):
        raise NoMarketDataError(symbol, canonical, "Polygon is asked for US stocks and ETFs only")
    return canonical.replace("-", ".")


def load_ohlcv(symbol: str, as_of_date: str, fill_gaps: bool = True) -> pd.DataFrame:
    """Daily bars up to ``as_of_date``, under the rules of ``cached_ohlcv``."""
    canonical = normalize_symbol(symbol)
    ticker = _us_ticker(symbol, canonical)
    _api_key()      # a cached file does not stand in for a vendor that is switched off

    def download(start: str, end: str) -> pd.DataFrame:
        bars = _ask(lambda client: list(client.list_aggs(
            ticker=ticker, multiplier=1, timespan="day", from_=start, to=end,
            adjusted=True, sort="asc", limit=50_000,
        )))
        if not bars:
            raise NoMarketDataError(symbol, canonical, "no price rows")
        return pd.DataFrame({
            "Date": _trading_dates([b.timestamp for b in bars]),
            "Open": [b.open for b in bars],
            "High": [b.high for b in bars],
            "Low": [b.low for b in bars],
            "Close": [b.close for b in bars],
            "Volume": [b.volume for b in bars],
        })

    return cached_ohlcv(symbol, canonical, as_of_date, "Polygon", download, fill_gaps)


def load_splits(symbol: str) -> list[list]:
    """Every split on record as [first day on the new shares, new shares for one old]; may hold coming ones."""
    ticker = _us_ticker(symbol, normalize_symbol(symbol))
    return _ask(lambda client: [[s.execution_date, s.split_to / s.split_from]
                                for s in client.list_splits(ticker=ticker, limit=1000)])


def security(symbol: str, day: str | None = None) -> dict:
    """What ``symbol`` names today, or named on ``day``: ``name``, ``figi``, ``list_date`` and ``cik``, None when not given."""
    ticker = _us_ticker(symbol, normalize_symbol(symbol))
    found = _ask(lambda client: client.get_ticker_details(ticker, date=day))
    return {"name": found.name, "figi": found.composite_figi, "list_date": found.list_date, "cik": found.cik}


def _published(article) -> datetime | None:
    with contextlib.suppress(ValueError, AttributeError):
        return datetime.fromisoformat(article.published_utc.replace("Z", "+00:00"))
    return None


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    """The newest ``news_article_limit`` articles about ``ticker`` in the window."""
    canonical = normalize_symbol(ticker)
    polygon_ticker = _us_ticker(ticker, canonical)
    limit = get_config()["news_article_limit"]
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    def read(client) -> list:
        # ``limit`` is the client's page size: it asks for the next page for as
        # long as it is read, so the reading stops here.
        found = []
        for article in client.list_ticker_news(
            ticker=polygon_ticker, published_utc_gte=start_date,
            published_utc_lt=f"{end_dt + timedelta(days=1):%Y-%m-%d}",
            sort="published_utc", order="desc", limit=min(limit, 1000),
        ):
            if in_window(_published(article), start_dt, end_dt):
                found.append(article)
            if len(found) >= limit:
                break
        return found

    articles = _ask(read)
    if not articles:
        raise NoMarketDataError(ticker, canonical, f"no news between {start_date} and {end_date}")
    return (f"## {ticker} News, from {start_date} to {end_date}:\n"
            f"News source: {SOURCE['source']}\n\n" + _format_articles([{
                "title": a.title or "No title",
                "summary": a.description or "",
                "publisher": getattr(a.publisher, "name", None) or "Unknown",
                "link": a.article_url or "",
            } for a in articles]))


# --- the whole market on a date, and what a stock returned later (stockai_eval) ---


def common_stocks(day: str) -> list[dict]:
    """US common stocks listed on ``day``: ``ticker`` as Polygon writes it, and the company's ``cik``."""
    found = _ask(lambda client: list(client.list_tickers(
        market="stocks", type="CS", active=True, date=day, limit=1000)))
    if not found:
        raise NoMarketDataError("US stocks", detail=f"no listed stocks for {day}")
    return [{"ticker": t.ticker, "cik": t.cik} for t in found]


def figis(day: str) -> dict[str, str | None]:
    """The FIGI of every US stock and fund listed on ``day``, by ticker; None where Polygon has none."""
    found = _ask(lambda client: list(client.list_tickers(market="stocks", active=True, date=day, limit=1000)))
    if not found:
        raise NoMarketDataError("US stocks", detail=f"no listed stocks for {day}")
    return {t.ticker: t.composite_figi for t in found}


def market_day(day: str) -> dict[str, tuple[float, float]]:
    """The close and volume of every US stock that traded on ``day``."""
    bars = _ask(lambda client: client.get_grouped_daily_aggs(day, adjusted=True))
    found = {b.ticker: (b.close, b.volume) for b in bars or [] if b.close is not None and b.volume is not None}
    if not found:
        raise NoMarketDataError("US stocks", detail=f"no prices for {day}")
    return found


def outcome_data(symbol: str, start: str, end: str) -> dict:
    """What a holder of ``symbol`` got between two dates, as traded and not restated.

    ``closes`` by date, cash ``dividends`` by ex-date, ``splits`` as new shares per old one by
    date, and the date it was ``delisted`` in the period, or None.
    """
    ticker = _us_ticker(symbol, normalize_symbol(symbol))
    bars = _ask(lambda c: list(c.list_aggs(ticker=ticker, multiplier=1, timespan="day", from_=start, to=end,
                                           adjusted=False, sort="asc", limit=50_000)))
    if not bars:
        raise NoMarketDataError(symbol, ticker, f"no prices from {start} to {end}")
    paid = _ask(lambda c: list(c.list_dividends(ticker=ticker, ex_dividend_date_gte=start,
                                                ex_dividend_date_lte=end, limit=1000)))
    if foreign := {d.currency for d in paid} - {"USD", None}:
        raise VendorUnavailableError(f"{symbol} has a dividend in {', '.join(sorted(foreign))}, not in US dollars")
    split = _ask(lambda c: list(c.list_splits(ticker=ticker, execution_date_gte=start,
                                              execution_date_lte=end, limit=1000)))
    gone = _ask(lambda c: list(c.list_tickers(ticker=ticker, market="stocks", active=False, limit=100)))
    left = sorted(t.delisted_utc[:10] for t in gone if t.delisted_utc and start <= t.delisted_utc[:10] <= end)
    dividends: dict[str, float] = {}
    for d in paid:
        dividends[d.ex_dividend_date] = dividends.get(d.ex_dividend_date, 0.0) + d.cash_amount
    return {
        "closes": {f"{day:%Y-%m-%d}": b.close for day, b in
                   zip(_trading_dates([b.timestamp for b in bars]), bars, strict=True)},
        "dividends": dividends,
        "splits": {s.execution_date: s.split_to / s.split_from for s in split},
        "delisted": left[-1] if left else None,
    }
