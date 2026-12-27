"""The date of a company's next earnings report, or why it is not known."""

import logging

from tradingagents.dataflows.date_window import is_historical
from tradingagents.dataflows.errors import VendorError
from tradingagents.dataflows.vendors.yahoo.fundamentals import get_earnings_dates

logger = logging.getLogger(__name__)

_SOURCE = "Yahoo Finance calendar"


def next_earnings(symbol: str, run_date: str, quote_type: str | None = None) -> dict:
    """The first report on or after ``run_date``: ``status``, ``date`` (or None) and ``source``.

    ``status`` is "known", "unknown", "past_run" (the calendar is today's, so a past run
    is not given one) or "not_applicable" (a fund, a coin or an index reports nothing).
    """
    def answer(status: str, day: str | None = None) -> dict:
        return {"status": status, "date": day, "source": _SOURCE}

    if quote_type and quote_type.upper() != "EQUITY":
        return answer("not_applicable")
    if is_historical(run_date):
        return answer("past_run")
    try:
        dates = get_earnings_dates(symbol)
    except VendorError as exc:
        logger.warning("No earnings date for %s: %s", symbol, exc)
        return answer("unknown")
    coming = [day for day in dates if day >= run_date]
    return answer("known", min(coming)) if coming else answer("unknown")
