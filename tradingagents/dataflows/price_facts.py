"""The prices a run's text is checked against: the ones the run itself loaded, in Python."""

import pandas as pd

from tradingagents.dataflows.errors import VendorError
from tradingagents.dataflows.prices import load_ohlcv, loaded_ohlcv, price_run
from tradingagents.dataflows.vendors.yahoo.snapshot import latest_indicators


def load_price_facts(symbol: str, run_date: str) -> dict:
    """The closes and highs up to ``run_date`` by date, and the indicators of the verified snapshot.

    ``live`` is the last bar when its session had not closed: a price, not a close.
    The run's source is asked again only when no bars of this run are in memory, as after
    a resume. Without prices the only key is ``problem``, which says why.
    """
    data = loaded_ohlcv(symbol, run_date)
    if data is None:
        try:
            data = load_ohlcv(symbol, run_date, fill_gaps=False)
        except VendorError as exc:
            return {"problem": str(exc)}
    served = data.attrs.get("prices", {})
    bars = data.dropna(subset=["Close"])
    closes = {f"{day:%Y-%m-%d}": float(close) for day, close in zip(bars["Date"], bars["Close"], strict=True)}
    highs = {f"{day:%Y-%m-%d}": float(high) for day, high in zip(bars["Date"], bars["High"], strict=True)
             if pd.notna(high)}
    live = None
    if closes and not served.get("last_bar_final", True) and pd.notna(data["Close"].iloc[-1]):
        day, price = closes.popitem()
        live = {"date": day, "price": price}
        highs.pop(day, None)
    if not closes:
        return {"problem": f"{symbol} has no completed trading day on or before {run_date}"}
    indicators = {name: value if isinstance(value, str) else float(value) if pd.notna(value) else "N/A"
                  for name, value in latest_indicators(data).items()}
    return {"source": served.get("source", "price source not recorded"), "closes": closes, "highs": highs,
            "live": live, "indicators": indicators}


def holding_close(symbol: str, run_date: str, not_before: str) -> float | None:
    """A holding's last close, or None when there is none as recent as ``not_before``.

    It has a price source of its own, so that the run's record names only what the agents read.
    """
    with price_run():
        closes = load_price_facts(symbol, run_date).get("closes") or {}
    day = max(closes, default="")
    return closes[day] if day and day >= not_before else None
