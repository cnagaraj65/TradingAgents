"""Regular sessions of the US stock market, by the exchange's rules: nothing is downloaded.

A closure announced at short notice is unknown here until it is added below. The
price data then has no bar for that day, and the run reports the close as missing.
"""

import re

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

NEW_YORK = "America/New_York"

# A US stock or ETF in Yahoo's spelling. Other markets keep hours not known here.
_US_STOCK = re.compile(r"[A-Z]{1,5}(-[A-Z])?")


class _Holidays(AbstractHolidayCalendar):
    rules = [
        # A New Year's Day on a Saturday is not made up for on the Friday.
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
        Holiday("Mourning for President Carter", year=2025, month=1, day=9),
    ]


def is_us_stock(canonical: str) -> bool:
    return bool(_US_STOCK.fullmatch(canonical))


def is_session(day: pd.Timestamp) -> bool:
    return day.dayofweek < 5 and _Holidays().holidays(day, day).empty


def last_session(day: pd.Timestamp) -> pd.Timestamp:
    """The latest scheduled session on or before ``day``."""
    while not is_session(day):
        day -= pd.Timedelta(days=1)
    return day


def hours(day: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """When the session of ``day`` opens and closes, in New York."""
    early = ((day.month, day.day) in ((7, 3), (12, 24))
             or (day.month == 11 and day.dayofweek == 4 and 23 <= day.day <= 29))   # after Thanksgiving
    midnight = day.tz_localize(NEW_YORK)
    return (midnight.replace(hour=9, minute=30), midnight.replace(hour=13 if early else 16))
