"""The one price source of a run: prices, indicators and the snapshot all read it here.

Vendors adjust prices differently (Yahoo for splits and dividends, Polygon for
splits only), so a report that mixed two would contradict itself. The first vendor
in the ``core_stock_apis`` order to serve a symbol is kept for the rest of the run.
If it fails later the prices are unavailable; no other vendor takes over.

The choice belongs to a run, never to a graph: a graph is reused for many tickers
and dates. ``price_run`` opens one, and LangGraph carries it into tool calls.
"""

import json
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import (
    NoMarketDataError,
    VendorNotConfiguredError,
    VendorUnavailableError,
)
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.symbols import normalize_symbol, safe_ticker_component
from tradingagents.dataflows.vendors import polygon
from tradingagents.dataflows.vendors.yahoo import ohlcv as yahoo
from tradingagents.dataflows.vendors.yahoo.common import price_text, volume_text

logger = logging.getLogger(__name__)

# Alpha Vantage serves its own price and indicator tools and has no loader here.
_VENDORS = {"yfinance": yahoo, "polygon": polygon}


class PriceRun:
    """Which vendor served each symbol in one run, and what it served.

    With a ``path`` the choice is also kept on disk, for the run to resume with.
    """

    def __init__(self, path: Path | None = None):
        self.path = path
        self.choosing = threading.Lock()    # held while a symbol has no vendor yet
        self.records: dict[str, dict] = {}
        self.loaded: dict[tuple[str, str], pd.DataFrame] = {}   # (symbol, date): the latest bars served, as reported
        if path is not None and path.exists():
            self.records = json.loads(path.read_text(encoding="utf-8"))

    def vendor(self, canonical: str) -> str | None:
        return self.records.get(canonical, {}).get("vendor")

    def record(self, canonical: str, served: dict) -> None:
        known = self.records.get(canonical)
        # A tool may read an earlier date; the record holds the latest bar served.
        if known == served or (known and served["last_bar"] < known["last_bar"]):
            return
        self.records = {**self.records, canonical: dict(served)}
        if self.path is not None:
            text = json.dumps(self.records)
            replace_file(self.path, lambda temp: Path(temp).write_text(text, encoding="utf-8"))


_run: ContextVar[PriceRun | None] = ContextVar("tradingagents_price_run", default=None)


def enter_price_run(run: PriceRun) -> None:
    """Make ``run`` the current one for the rest of this context."""
    _run.set(run)


@contextmanager
def price_run(path: Path | None = None) -> Iterator[PriceRun]:
    """One run's price source, chosen inside the block and forgotten after it."""
    run = PriceRun(path)
    token = _run.set(run)
    try:
        yield run
    finally:
        _run.reset(token)


def _chain() -> list[str]:
    """The configured price vendors that load through here, in order."""
    config = get_config()
    configured = (config.get("tool_vendors", {}).get("get_stock_data")
                  or config.get("data_vendors", {}).get("core_stock_apis", "default"))
    names = [v.strip() for v in configured.split(",")]
    if "default" in names:
        return list(_VENDORS)
    # With only Alpha Vantage configured, indicators and the snapshot stay on Yahoo.
    return [v for v in names if v in _VENDORS] or ["yfinance"]


def _load(vendors: list[str], symbol: str, canonical: str, as_of_date: str, fill_gaps: bool) -> pd.DataFrame:
    """Rows from the first vendor to serve them.

    When none does, the errors rank as they do in ``router.route_to_vendor``: a
    vendor that could not answer outranks another's "no data".
    """
    unavailable, no_data, not_configured = [], None, None
    for name in vendors:
        vendor = _VENDORS[name]
        try:
            data = vendor.load_ohlcv(symbol, as_of_date, fill_gaps=fill_gaps)
            if data.empty:
                raise NoMarketDataError(symbol, canonical, f"no price rows on or before {as_of_date} "
                                                           "in the five years of history read")
        except NoMarketDataError as exc:
            no_data = exc
        except VendorNotConfiguredError as exc:
            logger.warning("Price vendor %r is not configured: %s", name, exc)
            not_configured = exc
        except Exception as exc:
            logger.warning("Price vendor %r failed for %s: %s", name, canonical, exc)
            unavailable.append(str(exc) if isinstance(exc, VendorUnavailableError)
                               else f"{vendor.SOURCE['source']} failed: {type(exc).__name__}")
        else:
            data.attrs["prices"] = {
                "vendor": name, **vendor.SOURCE,
                "last_bar": f"{data['Date'].iloc[-1]:%Y-%m-%d}",
                "last_bar_final": data.attrs.pop("last_bar_final"),
            }
            return data
    if unavailable:
        raise VendorUnavailableError("; ".join(unavailable))
    raise no_data or not_configured


def load_ohlcv(symbol: str, as_of_date: str, fill_gaps: bool = True) -> pd.DataFrame:
    """Daily prices up to ``as_of_date`` from the run's source; see ``cached_ohlcv``.

    ``attrs["prices"]`` on the frame says who served it, for ``source_lines``.
    Outside a run every call chooses by itself.
    """
    canonical = safe_ticker_component(normalize_symbol(symbol))
    run = _run.get()
    if run is None:
        return _load(_chain(), symbol, canonical, as_of_date, fill_gaps)
    data = _load_in_run(run, symbol, canonical, as_of_date, fill_gaps)
    if not fill_gaps:
        run.loaded[canonical, as_of_date] = data.copy()
    return data


def loaded_ohlcv(symbol: str, as_of_date: str) -> pd.DataFrame | None:
    """The bars up to ``as_of_date`` this run last loaded, gaps as reported; None when it has none in memory."""
    run = _run.get()
    data = run.loaded.get((safe_ticker_component(normalize_symbol(symbol)), as_of_date)) if run else None
    return None if data is None else data.copy()


def _load_in_run(run: PriceRun, symbol: str, canonical: str, as_of_date: str, fill_gaps: bool) -> pd.DataFrame:
    if run.vendor(canonical) is None:
        # Tool calls run in parallel: one chooses and the others wait for it.
        with run.choosing:
            if run.vendor(canonical) is None:
                data = _load(_chain(), symbol, canonical, as_of_date, fill_gaps)
                run.record(canonical, data.attrs["prices"])
                return data
    try:
        data = _load([run.vendor(canonical)], symbol, canonical, as_of_date, fill_gaps)
    except VendorUnavailableError as exc:
        raise VendorUnavailableError(
            f"{run.records[canonical]['source']} served this run's prices and is kept for all of it, "
            f"but is unavailable now: {exc}"
        ) from exc
    with run.choosing:
        run.record(canonical, data.attrs["prices"])
    return data


def source_lines(data: pd.DataFrame) -> list[str]:
    """Who served ``data``, how it is adjusted, and whether its last bar is final."""
    served = data.attrs.get("prices")
    if served is None:
        return ["Price source: not recorded"]
    lines = [f"Price source: {served['source']}, {served['adjustment']}"]
    if not served["last_bar_final"]:
        lines.append(f"The {served['last_bar']} bar is NOT FINAL: its session had not closed when it was "
                     "downloaded. Its close is the latest price, not a closing price, and will change.")
    return lines


def get_stock_data(symbol: str, start_date: str, end_date: str) -> str:
    """Daily prices from ``start_date`` through ``end_date`` as CSV, as the source reported them."""
    start = pd.Timestamp(datetime.strptime(start_date, "%Y-%m-%d"))
    datetime.strptime(end_date, "%Y-%m-%d")
    canonical = normalize_symbol(symbol)
    data = load_ohlcv(symbol, end_date, fill_gaps=False)
    rows = data[data["Date"] >= start]
    if rows.empty:
        raise NoMarketDataError(symbol, canonical, f"no price rows between {start_date} and {end_date}")

    notes = source_lines(data)
    first = data["Date"].iloc[0]
    if start < first:
        notes.append(f"Prices start at {first:%Y-%m-%d}: at most five years of history are read, "
                     "so earlier rows are missing here, not absent from the market")

    table = pd.DataFrame({"Date": rows["Date"].dt.strftime("%Y-%m-%d")})
    for column in ("Open", "High", "Low", "Close"):
        table[column] = rows[column].map(price_text, na_action="ignore")
    table["Volume"] = rows["Volume"].map(volume_text, na_action="ignore")

    # Name the resolved symbol when it differs, so the reader sees which
    # instrument was priced.
    label = canonical if canonical == symbol.upper() else f"{canonical} (from {symbol})"
    header = [f"Stock data for {label} from {start_date} to {end_date}", f"Total records: {len(table)}", *notes]
    return "".join(f"# {line}\n" for line in header) + "\n" + table.to_csv(index=False, lineterminator="\n")
