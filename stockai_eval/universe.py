"""The tickers of a date: a reproducible draw from the 200 most traded US common stocks."""

from __future__ import annotations

import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import pandas as pd

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.ownership import own_history
from tradingagents.dataflows.sessions import last_session
from tradingagents.dataflows.splits import Split
from tradingagents.dataflows.vendors import polygon

SESSIONS = 300          # read back this far, to count a stock's bars
MIN_BARS = 221          # what the trend rule needs
MIN_CLOSE = 5.0
VOLUME_SESSIONS = 60
MOST_TRADED = 200


def rank(date: str, listed: list[dict], days: dict[str, dict]) -> list[dict]:
    """The most traded stocks that pass the rules, most traded first, one per company."""
    order = sorted(day for day in days if day <= date)
    for day in order:
        if not days[day]:
            raise NoMarketDataError("US stocks", detail=f"no prices for {day}")
    recent, rows = order[-VOLUME_SESSIONS:], []
    for stock in listed:
        ticker = stock["ticker"]
        traded = [days[day][ticker] for day in recent if ticker in days[day]]
        if len(traded) < VOLUME_SESSIONS or traded[-1][0] < MIN_CLOSE:
            continue
        if sum(ticker in days[day] for day in order) >= MIN_BARS:
            rows.append({**stock, "dollar_volume": median(close * volume for close, volume in traded)})
    rows.sort(key=lambda row: (-row["dollar_volume"], row["ticker"]))
    companies, ranked = set(), []
    for row in rows:
        if row["cik"] is None or row["cik"] not in companies:
            companies.add(row["cik"])
            ranked.append({**row, "rank": len(ranked) + 1})
    return ranked[:MOST_TRADED]


def choose(date: str, listed: list[dict], days: dict[str, dict], count: int) -> list[dict]:
    """The first ``count`` of the ranked stocks in the order of their hash with the date."""
    ranked = rank(date, listed, days)
    ranked.sort(key=lambda row: hashlib.sha256(f"{date}|{row['ticker']}".encode()).hexdigest())
    # Polygon writes a share class with a dot, the system with a dash.
    return [{**row, "symbol": row["ticker"].replace(".", "-")} for row in ranked[:count]]


def _market_day(folder: Path, day: str) -> dict:
    path = folder / f"{day}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    bars = polygon.market_day(day)
    replace_file(path, lambda temp: Path(temp).write_bytes(gzip.compress(json.dumps(bars).encode())))
    return bars


def _drop_other_securities(date: str, listed: list[dict], days: dict[str, dict]) -> None:
    """Take out of ``days`` the bars a ticker has from another security, by the rule of a run's prices
    (``dataflows.ownership``). Only stocks that could be drawn are looked at, until all of those are."""
    order = sorted(days)
    now, then = polygon.figis(date), polygon.figis(order[0])
    seen: set[str] = set()
    while new := [row["ticker"] for row in rank(date, listed, days) if row["ticker"] not in seen]:
        for ticker in new:
            def security(day: str, ticker: str = ticker) -> dict:
                # The list date cuts nothing from a stock that kept its FIGI, so it need not be asked for.
                if not day and not (now.get(ticker) and then.get(ticker) and now[ticker] != then[ticker]):
                    return {}
                return polygon.security(ticker, day or None)

            bars = [(day, days[day][ticker][0]) for day in order if ticker in days[day]]
            found = own_history(ticker, bars, security,
                                lambda ticker=ticker: [Split(*split) for split in polygon.load_splits(ticker)])
            for day in order:
                if day < found.get("own_from", ""):
                    days[day].pop(ticker, None)
        seen.update(new)


def draw(folder: Path, date: str, count: int) -> list[dict]:
    """The draw for ``date`` from Polygon. ``folder`` keeps the market days already downloaded."""
    folder.mkdir(parents=True, exist_ok=True)
    wanted, day = [], pd.Timestamp(date)
    while len(wanted) < SESSIONS:
        day = last_session(day)
        wanted.append(f"{day:%Y-%m-%d}")
        day -= pd.Timedelta(days=1)
    with ThreadPoolExecutor(6) as pool:
        days = dict(zip(wanted, pool.map(lambda d: _market_day(folder, d), wanted), strict=True))
    listed = polygon.common_stocks(date)
    _drop_other_securities(date, listed, days)
    return choose(date, listed, days, count)
