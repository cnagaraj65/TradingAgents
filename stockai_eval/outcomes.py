"""What a stock returned over SPY after a decision date, from prices as they were traded."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as day_of

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors import polygon

# Polygon dates a delisting up to a few days after the last trade.
DELISTING_LAG_DAYS = 7


class MissingPrice(RuntimeError):
    """A price the outcome needs does not exist; the case is dropped, never filled in."""


class NotClosed(RuntimeError):
    """The window has not traded through yet."""


@dataclass
class Prices:
    closes: dict[str, float]
    dividends: dict[str, float] = field(default_factory=dict)   # cash a share, by ex-date
    splits: dict[str, float] = field(default_factory=dict)      # new shares for an old one, by date
    delisted: str | None = None


def fetch(ticker: str, start: str, end: str) -> Prices:
    """A vendor that cannot answer raises its own error: an outage is not a missing price."""
    try:
        return Prices(**polygon.outcome_data(ticker, start, end))
    except NoMarketDataError as exc:
        raise MissingPrice(exc.detail or str(exc)) from exc


def growth(prices: Prices, entry: str, last: str) -> float:
    """What one dollar became from the close of ``entry`` to that of ``last``, dividends reinvested."""
    shares, waiting = 1.0, 0.0
    days = sorted(d for d in {*prices.closes, *prices.dividends, *prices.splits} if entry < d <= last)
    for day in days:
        shares *= prices.splits.get(day, 1.0)
        waiting += shares * prices.dividends.get(day, 0.0)
        if waiting and day in prices.closes:
            shares, waiting = shares + waiting / prices.closes[day], 0.0
    return (shares * prices.closes[last] + waiting) / prices.closes[entry]


def _days_between(first: str, second: str) -> int:
    return (day_of.fromisoformat(second) - day_of.fromisoformat(first)).days


def excess(stock: Prices, spy: Prices, date: str, days: int) -> tuple[float, str]:
    """The stock's return less SPY's over ``days`` sessions from the first close after ``date``, and a note.

    A stock delisted in the window is sold at its last close and the money goes back to SPY.
    """
    sessions = sorted(day for day in spy.closes if day > date)
    if len(sessions) <= days:
        raise NotClosed(f"only {len(sessions)} sessions after {date}")
    entry, last, note = sessions[0], sessions[days], ""
    if entry not in stock.closes:
        raise MissingPrice(f"no entry price on {entry}")
    leave = last
    if last not in stock.closes:
        if not stock.delisted or _days_between(last, stock.delisted) > DELISTING_LAG_DAYS:
            raise MissingPrice(f"no exit price on {last}")
        leave = max(day for day in stock.closes if entry <= day <= last)
        note = f"delisted {stock.delisted}, sold at the {leave} close"
    return growth(stock, entry, leave) * growth(spy, leave, last) - growth(spy, entry, last), note
