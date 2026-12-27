"""How much price history there is, and how much an indicator needs.

stockstats averages whatever bars it is given: its 200-day average of a stock with
25 bars is the average of those 25. Whether an indicator exists on a date is
decided here, from the number of bars up to that date.
"""

import pandas as pd

# Daily bars each indicator needs before its first value means what its name says.
MIN_BARS = {
    "close_10_ema": 10, "close_50_sma": 50, "close_200_sma": 200,
    "boll": 20, "boll_ub": 20, "boll_lb": 20,
    "rsi": 15, "atr": 15,
    "macd": 26, "macds": 34, "macdh": 34,
    "vwma": 14, "mfi": 14,
}

# A first bar this close to the start of the period asked for is where the reading
# started, not where the trading did; the days between may be a holiday.
_CUT_WITHIN = pd.Timedelta(days=10)


def is_cut(data: pd.DataFrame) -> bool:
    """Whether ``data`` starts where the loader began to read, so older bars may exist."""
    read_from = data.attrs.get("read_from")
    return read_from is not None and data["Date"].iloc[0] <= pd.Timestamp(read_from) + _CUT_WITHIN


def too_few_bars(indicator: str, bars: int, cut: bool = False) -> str | None:
    """What to print instead of ``indicator`` on a date with ``bars`` bars up to it, or None if it is enough."""
    needed = MIN_BARS.get(indicator, 1)
    if bars >= needed:
        return None
    held = f"only {bars} are in the five years read" if cut else f"only {bars} exist"
    return f"N/A: needs {needed} daily bars, {held}"
