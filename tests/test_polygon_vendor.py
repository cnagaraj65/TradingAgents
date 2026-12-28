"""Polygon (now Massive) as a vendor: prices, news, and how each failure is reported.

Every request goes to a fake. The last section runs the real ``massive`` client
over a fake connection pool, to hold it to the behaviour this vendor relies on.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagents.dataflows import router
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.errors import (
    NoMarketDataError,
    VendorNotConfiguredError,
    VendorUnavailableError,
)
from tradingagents.dataflows.vendors import polygon

KEY = "test-polygon-key"
TODAY = "2026-12-28"


def ny(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York")


def set_clock(monkeypatch, instant: pd.Timestamp) -> None:
    """Set the loader's wall clock, which it reads as naive local time."""
    local = pd.Timestamp(datetime.fromtimestamp(instant.timestamp()))
    monkeypatch.setattr(pd.Timestamp, "today", staticmethod(lambda: local))


def bar(day: str, close: float, volume: float = 1_000_000.25):
    return SimpleNamespace(timestamp=int(ny(day).timestamp() * 1000), open=close - 1, high=close + 1,
                           low=close - 2, close=close, volume=volume)


def article(published: str | None, title: str = "Story"):
    return SimpleNamespace(title=title, description="Summary", article_url="https://example.com/a",
                           published_utc=published, publisher=SimpleNamespace(name="Wire"))


class FakeClient:
    """Stands in for massive.RESTClient; records how it was built and asked."""

    def __init__(self, bars=(), news=(), error=None, splits=()):
        self.bars, self.news, self.error = bars, news, error
        self.splits, self.splits_error, self.splits_asked = splits, None, 0
        self.keys, self.asked, self.articles_read = [], [], 0

    def __call__(self, api_key=None, **kwargs):
        self.keys.append(api_key)
        return self

    def list_aggs(self, **kwargs):
        self.asked.append(kwargs)
        if self.error:
            raise self.error
        yield from self.bars

    def list_splits(self, **kwargs):
        self.splits_asked += 1
        if self.splits_error or self.error:
            raise self.splits_error or self.error
        yield from self.splits

    def list_ticker_news(self, **kwargs):
        self.asked.append(kwargs)
        if self.error:
            raise self.error
        for item in self.news:
            self.articles_read += 1
            yield item


@pytest.fixture
def massive(monkeypatch, tmp_path):
    """Install a FakeClient as the massive package, with a key and an empty cache."""
    set_config({"data_cache_dir": str(tmp_path)})
    monkeypatch.setenv("POLYGON_API_KEY", KEY)
    set_clock(monkeypatch, ny(f"{TODAY} 18:00"))

    def install(**kwargs):
        client = FakeClient(**kwargs)
        monkeypatch.setitem(sys.modules, "massive", SimpleNamespace(RESTClient=client))
        return client
    return install


# --- prices -----------------------------------------------------------------

@pytest.mark.unit
def test_bars_carry_the_new_york_trading_date_and_every_digit(massive):
    # Midnight in New York is 04:00 or 05:00 UTC, on either side of a clock change.
    massive(bars=[bar("2026-10-30", 18.123456), bar("2026-11-02", 19.000001), bar("2026-12-24", 0.00000503)])

    data = polygon.load_ohlcv("MDU", "2026-12-28")

    assert list(data["Date"]) == [pd.Timestamp(d) for d in ("2026-10-30", "2026-11-02", "2026-12-24")]
    assert data["Close"].tolist() == [18.123456, 19.000001, 0.00000503]


def evening_before(day: str, close: float):
    """A bar as stamped since 2026-12-07: 21:00 in New York on the evening before."""
    stamped = bar(day, close)
    stamped.timestamp -= 3 * 3600 * 1000
    return stamped


@pytest.mark.unit
def test_a_bar_stamped_the_evening_before_keeps_its_trading_date(massive):
    """Read as a plain New York date, Monday's bar landed on Sunday and every later one a day early."""
    massive(bars=[bar("2026-12-04", 18.91), evening_before("2026-12-07", 18.96),
                  evening_before("2026-12-08", 18.73), evening_before("2026-12-24", 18.63)])

    data = polygon.load_ohlcv("MDU", TODAY)

    assert list(data["Date"]) == [pd.Timestamp(d) for d in ("2026-12-04", "2026-12-07", "2026-12-08", "2026-12-24")]
    assert data.attrs["last_bar_final"] is True


@pytest.mark.unit
@pytest.mark.parametrize("days", [
    pytest.param(["2026-12-18", "2026-12-20", "2026-12-21"], id="a_sunday"),
    pytest.param(["2026-12-21", "2026-12-22", "2026-12-22"], id="one_date_twice"),
])
def test_bars_whose_dates_cannot_be_right_are_refused(massive, tmp_path, days):
    """What another change of stamp would look like: prices under a wrong date are worse than none."""
    massive(bars=[bar(day, 20.0) for day in days])
    with pytest.raises(VendorUnavailableError, match="trading date"):
        polygon.load_ohlcv("MDU", TODAY)
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.unit
def test_the_request_is_split_adjusted_and_uses_the_existing_key(massive, monkeypatch):
    monkeypatch.setenv("MASSIVE_API_KEY", "someone-elses-key")
    client = massive(bars=[bar("2026-12-24", 20.0)])

    polygon.load_ohlcv("BRK-B", TODAY)

    assert client.keys == [KEY]
    assert client.asked[0]["ticker"] == "BRK.B"
    assert client.asked[0]["adjusted"] is True


@pytest.mark.unit
def test_polygon_and_yahoo_keep_separate_cache_files(massive, tmp_path):
    massive(bars=[bar("2026-12-24", 20.0)])
    polygon.load_ohlcv("MDU", TODAY)
    assert [p.name for p in tmp_path.glob("*.csv")] == ["MDU-Polygon-data.csv"]


@pytest.mark.unit
@pytest.mark.parametrize("age, downloads", [(60, 1), (3600, 2)])
def test_a_same_day_cache_expires(massive, tmp_path, monkeypatch, age, downloads):
    client = massive(bars=[bar("2026-12-24", 20.0)])
    polygon.load_ohlcv("MDU", TODAY)
    written = ny(f"{TODAY} 18:00").timestamp() - age
    os.utime(tmp_path / "MDU-Polygon-data.csv", (written, written))

    again = polygon.load_ohlcv("MDU", TODAY)

    assert len(client.asked) == downloads
    assert again["Close"].tolist() == [20.0]


@pytest.mark.unit
def test_no_row_after_the_analysis_date_is_served(massive):
    massive(bars=[bar("2026-12-22", 20.0), bar("2026-12-23", 21.0), bar("2026-12-24", 999.0)])
    data = polygon.load_ohlcv("MDU", "2026-12-23")
    assert data["Date"].max() == pd.Timestamp("2026-12-23")
    assert 999.0 not in data["Close"].tolist()


@pytest.mark.unit
def test_stale_bars_are_refused(massive):
    massive(bars=[bar("2025-12-24", 20.0)])
    with pytest.raises(NoMarketDataError, match="stale"):
        polygon.load_ohlcv("MDU", TODAY)


@pytest.mark.unit
@pytest.mark.parametrize("symbol", ["^GSPC", "BTC-USD", "0700.HK", "GC=F", "EURUSD", "BP.L"])
def test_a_symbol_polygon_does_not_cover_is_no_data_and_asks_nothing(massive, symbol):
    client = massive(bars=[bar("2026-12-24", 20.0)])
    with pytest.raises(NoMarketDataError, match="US stocks"):
        polygon.load_ohlcv(symbol, TODAY)
    assert client.asked == []


# --- failures ----------------------------------------------------------------

CALLS = [
    pytest.param(lambda: polygon.load_ohlcv("MDU", TODAY), id="prices"),
    pytest.param(lambda: polygon.get_news("MDU", "2026-12-20", TODAY), id="news"),
]


@pytest.mark.unit
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("value", [None, "", "  "])
def test_a_missing_key_is_not_configured(massive, monkeypatch, call, value):
    massive()
    if value is None:
        monkeypatch.delenv("POLYGON_API_KEY")
    else:
        monkeypatch.setenv("POLYGON_API_KEY", value)
    with pytest.raises(VendorNotConfiguredError, match="POLYGON_API_KEY"):
        call()


@pytest.mark.unit
@pytest.mark.parametrize("call", CALLS)
def test_a_missing_package_is_not_configured(massive, monkeypatch, call):
    massive()
    monkeypatch.setitem(sys.modules, "massive", None)   # import raises ImportError
    with pytest.raises(VendorNotConfiguredError, match="polygon"):
        call()


@pytest.mark.unit
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("error", [
    pytest.param(TimeoutError("read timed out"), id="timeout"),
    pytest.param(RuntimeError(f"too many 429 error responses for {KEY}"), id="429"),
])
def test_a_failed_request_is_unavailable_and_never_shows_the_key(massive, call, error):
    massive(error=error)
    with pytest.raises(VendorUnavailableError) as caught:
        call()
    assert KEY not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.unit
@pytest.mark.parametrize("call", CALLS)
def test_an_empty_answer_is_no_data(massive, call, tmp_path):
    massive()
    with pytest.raises(NoMarketDataError):
        call()
    assert not list(tmp_path.glob("*.csv"))   # an empty answer is never cached


# --- news --------------------------------------------------------------------

@pytest.mark.unit
def test_news_stops_reading_at_the_article_limit(massive):
    set_config({"news_article_limit": 5})
    client = massive(news=[article(f"2026-12-{day:02d}T12:00:00Z", f"Story {day}") for day in range(27, 7, -1)])

    out = polygon.get_news("MDU", "2026-12-01", TODAY)

    assert client.articles_read == 5
    assert out.count("### Story") == 5
    assert client.asked[0]["limit"] == 5
    assert "Polygon (Massive)" in out


@pytest.mark.unit
def test_an_article_outside_the_window_is_dropped_and_does_not_use_the_limit(massive):
    set_config({"news_article_limit": 2})
    massive(news=[
        article("2026-12-24T00:00:00Z", "The next day"),
        article("2026-12-23T23:59:59Z", "Last second"),
        article("2026-12-20T00:00:00Z", "First second"),
        article("2026-12-19T23:59:59Z", "Too early"),
        article(None, "Undated"),
    ])

    out = polygon.get_news("MDU", "2026-12-20", "2026-12-23")

    assert "Last second" in out and "First second" in out
    assert not any(title in out for title in ("The next day", "Too early", "Undated"))


@pytest.mark.unit
def test_only_undated_or_later_news_in_a_past_window_is_no_data(massive):
    massive(news=[article("2026-12-24T09:00:00Z"), article(None)])
    with pytest.raises(NoMarketDataError):
        polygon.get_news("MDU", "2026-12-20", "2026-12-23")


# --- registration ------------------------------------------------------------

@pytest.mark.unit
def test_polygon_serves_three_tools_and_no_others():
    serves = {method for method, vendors in router.VENDOR_METHODS.items() if "polygon" in vendors}
    assert serves == {"get_stock_data", "get_indicators", "get_news"}


# --- the real client, over a fake connection pool ------------------------------

@pytest.fixture
def pool(monkeypatch, tmp_path):
    """The installed massive client, answered from a list of (status, body) pairs."""
    pytest.importorskip("massive")
    import urllib3

    set_config({"data_cache_dir": str(tmp_path)})
    monkeypatch.setenv("POLYGON_API_KEY", KEY)
    set_clock(monkeypatch, ny(f"{TODAY} 18:00"))
    answers, requests = [], []

    def request(self, method, url, fields=None, headers=None, **kwargs):
        requests.append(SimpleNamespace(url=url, fields=fields, headers=headers))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        return SimpleNamespace(status=status, data=data, headers={})

    monkeypatch.setattr(urllib3.PoolManager, "request", request)
    return SimpleNamespace(answers=answers, requests=requests)


@pytest.mark.unit
def test_the_client_reads_bars_with_the_key_in_a_header_only(pool):
    stamp = int(ny("2026-12-24").timestamp() * 1000)
    pool.answers.append((200, {"results": [{"o": 1.5, "h": 2, "l": 1, "c": 1.75, "v": 10.5, "t": stamp}]}))

    data = polygon.load_ohlcv("MDU", TODAY)

    assert data["Close"].tolist() == [1.75]
    sent = pool.requests[0]
    assert "/v2/aggs/ticker/MDU/range/1/day/" in sent.url
    assert sent.fields["adjusted"] == "true"
    assert sent.headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in sent.url and KEY not in str(sent.fields)


@pytest.mark.unit
def test_the_client_asks_for_no_page_past_the_article_limit(pool):
    set_config({"news_article_limit": 2})
    page = {"results": [{"title": f"S{i}", "published_utc": "2026-12-23T10:00:00Z"} for i in range(2)],
            "next_url": "https://api.massive.com/v2/reference/news?cursor=abc"}
    pool.answers.extend([(200, page)] * 3)

    out = polygon.get_news("MDU", "2026-12-20", "2026-12-23")

    assert len(pool.requests) == 1
    assert out.count("### S") == 2
    fields = pool.requests[0].fields
    assert fields["published_utc.gte"] == "2026-12-20" and fields["published_utc.lt"] == "2026-12-24"


@pytest.mark.unit
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("answer", [
    pytest.param((403, {"status": "NOT_AUTHORIZED", "message": "upgrade"}), id="refused"),
    pytest.param((200, b"<html>gateway</html>"), id="unreadable"),
    pytest.param((200, {"status": "ERROR", "error": "try later"}), id="error_with_200"),
    pytest.param(TimeoutError("read timed out"), id="timeout"),
])
def test_the_client_never_turns_a_failure_into_no_data(pool, call, answer):
    """The client logs an unreadable page and stops, which would read as an empty answer."""
    pool.answers.append(answer)
    with pytest.raises(VendorUnavailableError):
        call()


@pytest.mark.unit
def test_an_unreadable_second_page_does_not_pass_for_the_whole_answer(pool):
    page = {"results": [{"title": "S", "published_utc": "2026-12-23T10:00:00Z"}],
            "next_url": "https://api.massive.com/v2/reference/news?cursor=abc"}
    pool.answers.extend([(200, page), (200, b"oops")])
    with pytest.raises(VendorUnavailableError):
        polygon.get_news("MDU", "2026-12-20", "2026-12-23")
