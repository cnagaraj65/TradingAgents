"""The one price source of a run: prices, indicators and the snapshot all read it here.

Vendors adjust prices differently (Yahoo for splits and dividends, Polygon for
splits only), so a report that mixed two would contradict itself. The first vendor
in the ``core_stock_apis`` order to serve a symbol is kept for the rest of the run.
If it fails later the prices are unavailable; no other vendor takes over.

Every price is on the shares of the run's date. Vendors restate past prices for each split up to
the download, so the splits after that date are taken out again (``split_basis``).

A vendor's bars belong to a ticker. Those of another security that had it before are dropped here,
so that everything a run computes is about one security (``_own_history``).

The choice belongs to a run, never to a graph: a graph is reused for many tickers
and dates. ``price_run`` opens one, and LangGraph carries it into tool calls.
"""

import json
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import (
    NoMarketDataError,
    VendorError,
    VendorNotConfiguredError,
    VendorUnavailableError,
)
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.recording import fetch
from tradingagents.dataflows.splits import Split, new_for_old
from tradingagents.dataflows.symbols import normalize_symbol, safe_ticker_component
from tradingagents.dataflows.vendors import polygon
from tradingagents.dataflows.vendors.yahoo import ohlcv as yahoo
from tradingagents.dataflows.vendors.yahoo.common import price_text, volume_text

logger = logging.getLogger(__name__)

# Alpha Vantage serves its own price and indicator tools and has no loader here.
_VENDORS = {"yfinance": yahoo, "polygon": polygon}

# A close more than this many times the one before it, or less than one part in it, is a jump.
_JUMP = 3


class PriceRun:
    """Which vendor served each symbol in one run, and what it served.

    With a ``path`` the choice is also kept on disk, for the run to resume with.
    ``as_of`` is the run's date, whose shares every price and per-share figure is on.
    """

    def __init__(self, path: Path | None = None, as_of: str | None = None):
        self.path = path
        self.as_of = as_of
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
def price_run(path: Path | None = None, as_of: str | None = None) -> Iterator[PriceRun]:
    """One run's price source, chosen inside the block and forgotten after it."""
    run = PriceRun(path, as_of)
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


def split_basis(as_of_date: str) -> str:
    """The date whose shares a read up to ``as_of_date`` is on: the run's, else the read's own.

    A tool may read an earlier window than the run's; its prices must still agree with the rest.
    """
    run = _run.get()
    return (run.as_of if run else None) or as_of_date


def split_history(symbol: str) -> list[Split]:
    """Every split on record for ``symbol``, from the vendor of the run's prices, oldest first.

    Raises VendorError when there is none to be had. A run whose prices could not be put on its
    date's shares gets none later either: per-share figures would then be on others than the prices.
    """
    canonical = safe_ticker_component(normalize_symbol(symbol))
    run = _run.get()
    served = run.records.get(canonical, {}) if run else {}
    if problem := served.get("split_problem"):
        raise VendorUnavailableError(problem)
    failure = None
    for name in [served["vendor"]] if served else _chain():
        try:
            found = _splits(name, symbol, canonical)
        except VendorError as exc:
            # A vendor that could not answer outranks another's "no data", as in ``_load``.
            if failure is None or isinstance(exc, VendorUnavailableError):
                failure = exc
        else:
            return _settled(found)
    raise failure


def _once_a_day(filename: str, kind: str, request: list, ask: Callable):
    """The answer to ``ask()``, kept in the cache folder for the rest of the day."""
    today = f"{pd.Timestamp.today():%Y-%m-%d}"
    path = Path(get_config()["data_cache_dir"]) / filename
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = {}
    if kept.get("asked") != today:
        kept = {"asked": today, kind: fetch(kind, [*request, today], ask)}
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_file(path, lambda temp: Path(temp).write_text(json.dumps(kept), encoding="utf-8"))
    return kept[kind]


def _splits(name: str, symbol: str, canonical: str) -> list[Split]:
    found = _once_a_day(f"{canonical}-{name}-splits.json", "splits", [name, canonical],
                        lambda: _VENDORS[name].load_splits(symbol))
    return sorted((Split(day, ratio) for day, ratio in found), key=lambda s: s.day)


def _security(symbol: str, canonical: str, day: str = "") -> dict:
    """What the ticker names today, or named on ``day``; see ``polygon.security``."""
    return _once_a_day(f"{canonical}-polygon-security{day and '-' + day}.json", "security", [canonical, day],
                       lambda: polygon.security(symbol, day or None))


def _own_history(data: pd.DataFrame, symbol: str, canonical: str, known: dict | None) -> pd.DataFrame:
    """``data`` without the bars of another security that had the ticker before.

    ``history_note`` in the price record says what was dropped, or that bars were kept which may
    not belong; ``own_from`` is the first day that counts. ``known`` is what the run served
    before: its history does not change on the way.
    """
    served = data.attrs["prices"]
    found = _other_security(data, served["vendor"], symbol, canonical) if known is None else {
        key: known[key] for key in ("own_from", "history_note") if key in known}
    served.update(found)
    if "own_from" not in found:
        return data
    data = data[data["Date"] >= pd.Timestamp(found["own_from"])].copy()
    if data.empty:
        raise NoMarketDataError(symbol, canonical, f"{canonical} is listed since {found['own_from']}. "
                                                   + found["history_note"])
    return data


def _other_security(data: pd.DataFrame, vendor: str, symbol: str, canonical: str) -> dict:
    """``own_from`` and ``history_note`` for ``data``, or {} when nothing says that it holds two securities.

    A list date alone proves nothing: a company that changed its ticker or exchange may have a
    later one than its first bar. Only another FIGI on the last day before it does. Without that
    answer a jump in the closes is all there is to go by, and it is a warning, not a reason to cut.
    """
    if vendor == "polygon":     # Yahoo does not say what a ticker named on an earlier day
        try:
            now = _security(symbol, canonical)
            older = data["Date"][data["Date"] < pd.Timestamp(now["list_date"])] if now["list_date"] else data["Date"][:0]
            if now["figi"] and not older.empty:
                then = _security(symbol, canonical, f"{older.iloc[-1]:%Y-%m-%d}")
                if then["figi"] == now["figi"]:
                    return {}
                if then["figi"]:
                    return {"own_from": now["list_date"],
                            "history_note": f"Earlier prices under this ticker belong to "
                                            f"{then['name'] or 'another security'} and are not used."}
        except VendorError as exc:
            logger.warning("Whether %s named another security before is not known: %s", canonical, exc)
    note = _jump_note(data, vendor, symbol, canonical)
    return {"history_note": note} if note else {}


def _jump_note(data: pd.DataFrame, vendor: str, symbol: str, canonical: str) -> str:
    """The last jump in the closes that no split of its day explains, in words; "" when there is none."""
    def jumps(before: float, after: float) -> bool:
        return after > _JUMP * before or _JUMP * after < before

    bars = data.dropna(subset=["Close"])
    days, closes = [f"{day:%Y-%m-%d}" for day in bars["Date"]], bars["Close"].tolist()
    found = [i for i in range(1, len(closes)) if jumps(closes[i - 1], closes[i])]
    if not found:
        return ""
    try:
        splits, why = _splits(vendor, symbol, canonical), "with no split on record"
    except VendorError:
        splits, why = [], "and the split history is unavailable"
    for i in reversed(found):
        ratio = new_for_old(s for s in splits if days[i - 1] < s.day <= days[i])
        if jumps(closes[i - 1], closes[i] * ratio):
            return (f"The close went from {price_text(closes[i - 1])} to {price_text(closes[i])} on {days[i]} {why}: "
                    "prices before that day may belong to another security.")
    return ""


def _settled(splits: list[Split]) -> list[Split]:
    """``splits``, refused on the day of one: a vendor restates its data at a time of that day it does not give."""
    if any(s.day == f"{pd.Timestamp.today():%Y-%m-%d}" for s in splits):
        raise VendorUnavailableError("it is changing today, and whether the vendor has restated its data is not known")
    return splits


def _put_on_basis(data: pd.DataFrame, symbol: str, canonical: str, basis: str, known: dict | None) -> pd.DataFrame:
    """``data`` on the shares of ``basis``, or as downloaded and marked so when the splits are not known.

    ``known`` is what the run served before: it does not go from one basis to another.
    """
    served = data.attrs["prices"]
    today = f"{pd.Timestamp.today():%Y-%m-%d}"
    problem = known.get("split_problem") if known else None
    if basis < today and problem is None:
        try:
            later = [s for s in _settled(_splits(served["vendor"], symbol, canonical)) if basis < s.day <= today]
        except VendorError as exc:
            if known:
                raise VendorUnavailableError(f"the split history this run's prices need is unavailable now: {exc}") from exc
            problem = str(exc)
        else:
            if later:
                ratio = new_for_old(later)
                for column in ("Open", "High", "Low", "Close"):
                    data[column] = data[column] * ratio
                data["Volume"] = data["Volume"] / ratio
    served["split_basis"] = basis if problem is None else None
    if problem is not None:
        served["split_problem"] = problem
    return data


def _load(vendors: list[str], symbol: str, canonical: str, as_of_date: str, fill_gaps: bool,
          known: dict | None = None) -> pd.DataFrame:
    """Rows from the first vendor to serve them, on the shares of ``split_basis``.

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
            data = _own_history(data, symbol, canonical, known)
            return _put_on_basis(data, symbol, canonical, split_basis(as_of_date), known)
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
        data = _load([run.vendor(canonical)], symbol, canonical, as_of_date, fill_gaps, run.records[canonical])
    except VendorUnavailableError as exc:
        raise VendorUnavailableError(
            f"{run.records[canonical]['source']} served this run's prices and is kept for all of it, "
            f"but is unavailable now: {exc}"
        ) from exc
    with run.choosing:
        run.record(canonical, data.attrs["prices"])
    return data


def source_lines(data: pd.DataFrame) -> list[str]:
    """Who served ``data``, how it is adjusted, on which shares, whose it is, and whether its last bar is final."""
    served = data.attrs.get("prices")
    if served is None:
        return ["Price source: not recorded"]
    lines = [f"Price source: {served['source']}, {served['adjustment']}"]
    if served["split_basis"]:
        lines.append(f"Split basis: {served['split_basis']}. Prices and volumes count every split up to that date "
                     "and none after it")
    else:
        lines.append(f"Split basis: NOT KNOWN. The split history is unavailable ({served['split_problem']}), so these "
                     "prices may count splits from after the date. Do not set them against per-share figures")
    if note := served.get("history_note"):
        lines.append(note)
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
    if start < first and "own_from" not in data.attrs["prices"]:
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
