"""The prices a run's text is checked against: the ones the run itself loaded, in Python."""

import pandas as pd

from tradingagents.dataflows.errors import VendorError
from tradingagents.dataflows.prices import load_ohlcv, loaded_ohlcv
from tradingagents.dataflows.vendors.yahoo.snapshot import latest_indicators


def load_price_facts(symbol: str, run_date: str) -> dict:
    """The closes up to ``run_date`` by date, and the indicators of the verified snapshot.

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
    live = None
    if closes and not served.get("last_bar_final", True) and pd.notna(data["Close"].iloc[-1]):
        day, price = closes.popitem()
        live = {"date": day, "price": price}
    if not closes:
        return {"problem": f"{symbol} has no completed trading day on or before {run_date}"}
    indicators = {name: value if isinstance(value, str) else float(value) if pd.notna(value) else "N/A"
                  for name, value in latest_indicators(data).items()}
    return {"source": served.get("source", "price source not recorded"), "closes": closes, "live": live,
            "indicators": indicators}
