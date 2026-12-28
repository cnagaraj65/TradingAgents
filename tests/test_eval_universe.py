"""The ticker draw: a fixed rule on what was listed and traded on the date."""

from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from stockai_eval import universe
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors import polygon

pytestmark = pytest.mark.unit
DATE = "2027-01-15"
SESSIONS = [f"{d:%Y-%m-%d}" for d in pd.bdate_range(end=DATE, periods=300)]


def market(changes=None, names=260):
    """Every session: T000 trades most, T259 least, all at $50."""
    days = {}
    for i, day in enumerate(SESSIONS):
        bars = {f"T{n:03d}": (50.0, 1_000_000 - n * 1000) for n in range(names)}
        for ticker, change in (changes or {}).items():
            if (bar := change(i)) is None:
                bars.pop(ticker, None)
            else:
                bars[ticker] = bar
        days[day] = bars
    return days


def listed(days, **ciks):
    names = sorted({t for bars in days.values() for t in bars})
    return [{"ticker": t, "cik": ciks.get(t, f"c-{t}")} for t in names if t != "SPY"]


def test_the_draw_is_the_first_twenty_by_hash_of_the_two_hundred_most_traded():
    days = market()
    drawn = universe.choose(DATE, listed(days), days, 20)
    top = [f"T{n:03d}" for n in range(200)]
    want = sorted(top, key=lambda t: hashlib.sha256(f"{DATE}|{t}".encode()).hexdigest())[:20]
    assert [d["ticker"] for d in drawn] == want
    assert [d["ticker"] for d in universe.choose(DATE, listed(days), days, 5)] == want[:5]


def test_each_rule_removes_what_it_should():
    big = 9_000_000
    days = market({
        "CHEAP": lambda i: (4.99, big * 20),
        "YOUNG": lambda i: (50, big) if i >= 300 - 220 else None,       # 220 bars, one short
        "ENOUGH": lambda i: (50, big) if i >= 300 - 221 else None,
        "GONE": lambda i: (50, big) if i < 299 else None,               # no bar on the date
        "SPIKE": lambda i: (50, big * 100) if i == 299 else (50, 10),   # one busy day is not a median
        "TWIN.A": lambda i: (50, big), "TWIN.B": lambda i: (50, big + 1),
        "FUND": lambda i: (50, big),
    })
    names = [x for x in listed(days, **{"TWIN.A": "same", "TWIN.B": "same"}) if x["ticker"] != "FUND"]
    ranked = {r["ticker"] for r in universe.rank(DATE, names, days)}
    assert not ranked & {"CHEAP", "YOUNG", "GONE", "SPIKE", "TWIN.A", "FUND"}
    assert {"ENOUGH", "TWIN.B"} <= ranked and len(ranked) == 200


def test_a_share_class_is_named_as_the_system_names_it():
    days = market({"BRK.B": lambda i: (500, 9_000_000)}, names=3)
    drawn = universe.choose(DATE, listed(days), days, 4)
    assert "BRK-B" in {d["symbol"] for d in drawn if d["ticker"] == "BRK.B"}


def test_a_session_without_data_stops_the_draw():
    days = market()
    days[SESSIONS[250]] = {}
    with pytest.raises(NoMarketDataError, match=SESSIONS[250]):
        universe.choose(DATE, listed(days), days, 20)


# --- the Polygon requests behind it -------------------------------------------

def client(monkeypatch, **answers):
    asked = []

    def method(name):
        def call(*args, **kwargs):
            asked.append((name, args, kwargs))
            answer = answers[name]
            return answer(**kwargs) if callable(answer) else answer
        return call
    fake = SimpleNamespace(**{name: method(name) for name in answers})
    monkeypatch.setenv("POLYGON_API_KEY", "k")
    monkeypatch.setitem(sys.modules, "massive", SimpleNamespace(RESTClient=lambda **k: fake))
    return asked


def test_listed_stocks_and_the_market_day_are_asked_as_of_the_date(monkeypatch):
    asked = client(monkeypatch,
                   list_tickers=[SimpleNamespace(ticker="AAA", cik="1"), SimpleNamespace(ticker="BBB", cik=None)],
                   get_grouped_daily_aggs=[SimpleNamespace(ticker="AAA", close=10.5, volume=100.0),
                                           SimpleNamespace(ticker="BAD", close=None, volume=5)])
    assert polygon.common_stocks(DATE) == [{"ticker": "AAA", "cik": "1"}, {"ticker": "BBB", "cik": None}]
    assert polygon.market_day(DATE) == {"AAA": (10.5, 100.0)}
    assert asked[0][2] == {"market": "stocks", "type": "CS", "active": True, "date": DATE, "limit": 1000}
    assert asked[1][1] == (DATE,) and asked[1][2] == {"adjusted": True}


def test_empty_answers_are_errors_and_not_an_empty_market(monkeypatch):
    client(monkeypatch, list_tickers=[], get_grouped_daily_aggs=[])
    for ask in (polygon.common_stocks, polygon.market_day):
        with pytest.raises(NoMarketDataError, match=DATE):
            ask(DATE)
