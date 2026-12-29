"""What a run's prices are, settled before any agent works: are there any, as of which
close, and since when.

The run date is what the user asked for and is never moved: a run dated before
today is refused the live-only data (see ``date_window``). The price date is the last
completed trading day on or before it, read from the bars that were served.
"""

import pandas as pd

from tradingagents.dataflows.errors import VendorError
from tradingagents.dataflows.history import is_cut, too_few_bars
from tradingagents.dataflows.prices import load_ohlcv
from tradingagents.dataflows.sessions import NEW_YORK, hours, is_us_stock, last_session
from tradingagents.dataflows.symbols import normalize_symbol

# A stock with fewer daily bars than this is a new listing: one year of trading days.
NEW_LISTING_DAYS = 252


def check_prices(symbol: str, run_date: str) -> dict:
    """The run's price record, in values that can be saved as JSON.

    ``problem`` says why the prices cannot carry a rating, else it is empty. ``note``
    says in words why the price date is not the run date; ``close_pending`` is set when
    that is a close still to come rather than a closed market. ``history_note`` says whose
    earlier prices were dropped, or that some may belong to another security (``prices``).
    """
    check = {"run_date": run_date, "price_date": None, "first_bar": None, "bars": 0,
             "new_listing": False, "close_pending": False, "note": "", "history_note": "", "problem": ""}
    try:
        data = load_ohlcv(symbol, run_date, fill_gaps=False)
    except VendorError as exc:
        return {**check, "problem": str(exc)}

    days, served = data["Date"], data.attrs.get("prices", {})
    last_is_final = served.get("last_bar_final", True)
    completed = days if last_is_final else days.iloc[:-1]
    requested = pd.Timestamp(run_date)
    check.update(
        first_bar=f"{days.iloc[0]:%Y-%m-%d}", bars=len(data),
        new_listing=not is_cut(data) and len(data) < NEW_LISTING_DAYS,
        history_note=served.get("history_note", ""),
    )
    if completed.empty:
        return {**check, "problem": f"{symbol} has no completed trading day on or before {run_date}"}

    price_day = completed.iloc[-1]
    check["price_date"] = f"{price_day:%Y-%m-%d}"
    if is_us_stock(normalize_symbol(symbol)):
        notes, check["close_pending"] = _us_notes(requested, price_day)
    elif not last_is_final:
        notes, check["close_pending"] = [f"The {days.iloc[-1]:%Y-%m-%d} close is not in yet."], True
    elif price_day != requested:
        notes = [f"There is no {run_date} bar: the market was closed or its close is not in yet."]
    else:
        notes = []
    if notes:
        notes.append(f"The last close is {check['price_date']}.")
    if not last_is_final:
        notes.append(f"The reports may quote a {days.iloc[-1]:%Y-%m-%d} price: it is a live price, not a close.")
    check["note"] = " ".join(notes)
    return check


def listing_sentence(check: dict) -> str:
    """Since when a new listing trades, and which long averages the indicator tool will not give."""
    missing = [name for name, indicator in (("50-day", "close_50_sma"), ("200-day", "close_200_sma"))
               if too_few_bars(indicator, check["bars"])]
    sentence = f"Trading history starts {check['first_bar']} ({check['bars']} bars)."
    if missing:
        noun = "averages are" if len(missing) > 1 else "average is"
        sentence += f" The {' and '.join(missing)} {noun} not available."
    return sentence


def _us_notes(requested: pd.Timestamp, price_day: pd.Timestamp) -> tuple[list[str], bool]:
    """Why a US stock's price date is not the run date, and whether a close is outstanding."""
    expected = max(last_session(requested), price_day)
    notes = [] if expected == requested else [f"{requested:%Y-%m-%d} is not a trading day."]
    if expected == price_day:
        return notes, False
    # The loader's clock: naive local time, which Timestamp.timestamp() would read as UTC.
    now = pd.Timestamp(pd.Timestamp.today().to_pydatetime().timestamp(), unit="s", tz=NEW_YORK)
    opens, closes = hours(expected)
    if now < opens:
        state = "session has not opened yet"
    elif now < closes:
        state = "session is still open"
    elif now < closes + pd.Timedelta(days=1):
        state = "close is not in yet"
    else:
        state = "close is missing from the price data"
    return [*notes, f"The {expected:%Y-%m-%d} {state}."], True
