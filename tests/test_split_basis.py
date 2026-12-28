"""Prices and per-share figures are on one split basis: the shares as they were on the run's date.

A vendor restates past prices for every later split, while a filing keeps the figures of its
day. NVIDIA on 2024-05-15 then read as a close of 94.63 beside EPS of 11.93, a P/E of 7.9 for a
true 79.3, and its annual EPS as 3.85, then 0.17. NVIDIA's figures here are the ones it filed.
"""

from __future__ import annotations

import json
import re
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import yfinance as yf

from tests.test_polygon_vendor import FakeClient, bar, ny, set_clock
from tradingagents.agents.tools import (
    get_income_statement,
    get_indicators,
    get_stock_data,
    get_verified_market_snapshot,
)
from tradingagents.dataflows import date_window, prices
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import polygon, sec_edgar
from tradingagents.dataflows.vendors.yahoo import common, fundamentals, ohlcv

pytestmark = pytest.mark.unit

TODAY = "2026-12-28"
EPS, SHARES, DIVIDENDS = ("EarningsPerShareDiluted", "WeightedAverageNumberOfDilutedSharesOutstanding",
                          "CommonStockDividendsPerShareDeclared")
NVDA_SPLITS = [("2021-07-20", 4, 1), ("2024-06-10", 10, 1)]


def split(day, to, old):
    return SimpleNamespace(execution_date=day, split_to=to, split_from=old)


def filing(filed, form, *periods):
    """One filing's figures: (start, end, EPS, diluted shares in millions, dividends per share)."""
    return [(tag, {"start": start, "end": end, "val": value, "filed": filed, "form": form, "accn": f"{filed}-{form}"})
            for start, end, *values in periods
            for tag, value in zip((EPS, SHARES, DIVIDENDS), values, strict=False) if value is not None]


def facts_of(*filings):
    us_gaap = {"NetIncomeLoss": {"units": {"USD": []}}}
    for tag, fact in (row for rows in filings for row in rows):
        unit = "shares" if tag == SHARES else "USD/shares"
        value = round(fact["val"] * 1_000_000) if tag == SHARES else fact["val"]
        us_gaap.setdefault(tag, {"units": {unit: []}})["units"][unit].append({**fact, "val": value})
        us_gaap["NetIncomeLoss"]["units"]["USD"].append({**fact, "val": 1_000_000_000})
    return {"facts": {"us-gaap": us_gaap}}


FY20, FY21, FY22, FY23, FY24, FY25 = (
    ("2019-01-28", "2020-01-26"), ("2020-01-27", "2021-01-31"), ("2021-02-01", "2022-01-30"),
    ("2022-01-31", "2023-01-29"), ("2023-01-30", "2024-01-28"), ("2024-01-29", "2025-01-26"))
Q1_24, Q1_25, Q2_24, Q2_25 = (("2023-01-30", "2023-04-30"), ("2024-01-29", "2024-04-28"),
                              ("2023-05-01", "2023-07-30"), ("2024-04-29", "2024-07-28"))
NVDA = facts_of(
    filing("2021-02-26", "10-K", (*FY20, 4.52, 618), (*FY21, 6.90, 628)),
    filing("2022-03-18", "10-K", (*FY20, 1.13, 2472), (*FY21, 1.73, 2510), (*FY22, 3.85, 2535)),
    filing("2023-02-24", "10-K", (*FY21, 1.73, 2510), (*FY22, 3.85, 2535, 0.16), (*FY23, 1.74, 2507, 0.16)),
    filing("2023-05-26", "10-Q", (*Q1_24, 0.82, 2490, 0.04)),
    filing("2023-08-28", "10-Q", (*Q2_24, 2.48, 2499, 0.04)),
    filing("2024-02-21", "10-K", (*FY22, 3.85, 2535, 0.16), (*FY23, 1.74, 2507, 0.16), (*FY24, 11.93, 2494, 0.16)),
    filing("2024-05-29", "10-Q", (*Q1_24, 0.82, 2490, 0.04), (*Q1_25, 5.98, 2489, 0.04)),
    filing("2024-08-28", "10-Q", (*Q2_24, 0.25, 24994, 0.004), (*Q2_25, 0.67, 24848, 0.01)),
    filing("2025-02-26", "10-K", (*FY23, 0.17, 25070, 0.016), (*FY24, 1.19, 24940, 0.016), (*FY25, 2.94, 24804, 0.034)),
)
# Polygon's bars as it serves them today: restated for the split of 2024-06-10.
NVDA_BARS = [bar("2024-05-13", 90.399, 280_000_000), bar("2024-05-14", 91.356, 290_000_000),
             bar("2024-05-15", 94.63, 417_735_450)]


def yahoo_frame(closes, splits=()):
    frame = pd.DataFrame({name: list(closes.values()) for name in ("Open", "High", "Low", "Close")},
                         index=pd.DatetimeIndex([ny(day) for day in closes], name="Date"))
    frame["Volume"], frame["Stock Splits"] = 1_000_000, 0.0
    for day, ratio in dict(splits).items():
        frame.loc[ny(day), "Stock Splits"] = ratio
    return frame


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Polygon first, Yahoo second, and one SEC filer; each part can be changed or taken down."""
    set_config({"data_cache_dir": str(tmp_path / "cache"), "data_vendors": {
        "core_stock_apis": "polygon,yfinance", "technical_indicators": "polygon,yfinance",
        "fundamental_data": "sec_edgar,yfinance"}})
    monkeypatch.setenv("POLYGON_API_KEY", "k")
    monkeypatch.setattr(common.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(common, "vendor_reachable", lambda url: True)
    monkeypatch.setattr(date_window, "get_current_date", lambda: TODAY)
    set_clock(monkeypatch, ny(f"{TODAY} 18:00"))
    client = FakeClient(bars=NVDA_BARS, splits=[split(*s) for s in NVDA_SPLITS])
    monkeypatch.setitem(sys.modules, "massive", SimpleNamespace(RESTClient=client))
    served = SimpleNamespace(polygon=client, facts=NVDA, yahoo=yahoo_frame({"2024-05-15": 94.5}), yahoo_error=None,
                             cache=tmp_path / "cache", monkeypatch=monkeypatch)

    def history(self, **kwargs):
        if served.yahoo_error:
            raise served.yahoo_error
        return served.yahoo.copy()

    monkeypatch.setattr(yf.Ticker, "history", history)
    monkeypatch.setattr(sec_edgar, "_fetch_json", lambda url: (
        {"0": {"cik_str": 1, "ticker": "NVDA"}} if "company_tickers" in url else served.facts))
    return served


def table(out):
    """{period: {column: cell}} of a statement."""
    lines = [line for line in out.splitlines() if line and not line.startswith("#")]
    names = lines[0].split(",")
    return {row[0]: dict(zip(names, row, strict=True)) for row in (line.split(",") for line in lines[1:])}


def notes(out):
    return "\n".join(line for line in out.splitlines() if line.startswith("#"))


def income(date=TODAY, freq="annual"):
    out = get_income_statement.func("NVDA", freq, date, trade_date=date)
    return table(out), notes(out)


def eps(rows, period):
    return rows[period]["Diluted EPS (USD/shares)"]


def shares(rows, period):
    return rows[period]["Diluted Shares (millions)"]


def dividends(rows, period):
    return rows[period]["Dividends per Share (USD/shares)"]


def stock(date, end=None, start="2024-05-13"):
    return get_stock_data.func("NVDA", start, end or date, trade_date=date)


def closes(out):
    return {row[:10]: row.split(",")[4] for row in out.splitlines() if re.match(r"\d{4}-", row)}


# --- the two NVIDIA cases of the audit ----------------------------------------------

def test_nvidia_on_2024_05_15_has_its_price_and_eps_on_the_shares_of_that_day(world):
    date = "2024-05-15"
    out = stock(date)
    rows, said = income(date)

    assert closes(out)[date] == "946.30"
    assert eps(rows, "2024-01-28") == "11.93"
    assert float(closes(out)[date]) / float(eps(rows, "2024-01-28")) == pytest.approx(79.3, abs=0.05)
    assert f"Split basis: {date}" in out and f"split basis of {date}" in said


def test_nvidias_annual_figures_are_on_one_basis_today(world):
    rows, said = income()

    assert [eps(rows, end) for _, end in (FY20, FY21, FY22, FY23, FY24, FY25)] == [
        "0.113", "0.173", "0.385", "0.17", "1.19", "2.94"]
    assert [shares(rows, end) for _, end in (FY20, FY21, FY22, FY23, FY24, FY25)] == [
        "24720", "25100", "25350", "25070", "24940", "24804"]
    assert [dividends(rows, end) for _, end in (FY22, FY23, FY24, FY25)] == ["0.016", "0.016", "0.016", "0.034"]
    assert f"split basis of {TODAY}" in said and "10-for-1 split of 2024-06-10" in said


# --- prices ---------------------------------------------------------------------------

def test_every_price_tool_is_on_the_run_dates_basis(world):
    date = "2024-05-15"
    snapshot = get_verified_market_snapshot.func("NVDA", date, 5, trade_date=date)
    assert "| Close | 946.30 |" in snapshot and "| Volume | 41773545 |" in snapshot
    assert closes(stock(date)) == {"2024-05-13": "903.99", "2024-05-14": "913.56", "2024-05-15": "946.30"}
    for out in (snapshot, stock(date), get_indicators.func("NVDA", "rsi", date, 3, trade_date=date)):
        assert f"Split basis: {date}" in out


def test_a_past_run_is_not_told_of_a_later_split(world):
    """The basis is stated the same way whether or not a split followed: its date would be news from the future."""
    date = "2024-05-15"
    text = stock(date) + str(income(date)) + str(income(date, "quarterly"))
    assert "2024-06-10" not in text and "10-for-1" not in text


def test_a_read_of_an_earlier_window_keeps_the_runs_basis(world):
    """A tool may read an earlier end date; its prices must agree with the rest of the run."""
    world.polygon.bars = [*NVDA_BARS, bar("2024-06-07", 120.888), bar("2024-06-12", 125.20)]
    with prices.price_run(as_of="2024-06-12"):
        assert closes(stock("2024-06-12", end="2024-05-15"))["2024-05-15"] == "94.63"
        rows = table(sec_edgar.get_income_statement("NVDA", "annual", "2024-05-15"))
    assert eps(rows, "2024-01-28") == "1.193"


def test_yahoos_prices_are_put_on_the_basis_with_yahoos_own_splits(world):
    world.polygon.error = TimeoutError("down")
    world.yahoo = yahoo_frame({"2024-05-14": 91.0, "2024-05-15": 94.5, "2024-06-10": 121.0}, {"2024-06-10": 10.0})
    out = stock("2024-05-15")
    assert closes(out)["2024-05-15"] == "945.00" and "Yahoo Finance" in out


def test_prices_of_a_run_dated_today_ask_for_no_split_history(world):
    world.polygon.bars = [bar("2026-12-24", 180.0)]
    out = stock(TODAY, start="2026-12-20")
    assert closes(out) == {"2026-12-24": "180.00"} and f"Split basis: {TODAY}" in out
    assert world.polygon.splits_asked == 0


def test_a_split_still_to_come_changes_nothing(world):
    """Polygon lists splits that are announced for a later day."""
    world.polygon.splits = [split(*s) for s in [*NVDA_SPLITS, ("2027-06-01", 2, 1)]]
    assert closes(stock("2024-05-15"))["2024-05-15"] == "946.30"
    assert eps(income()[0], "2025-01-26") == "2.94"


def test_a_run_dated_on_the_day_of_a_past_split_is_on_the_new_shares(world):
    world.polygon.bars = [bar("2024-06-07", 120.888), bar("2024-06-10", 121.79)]
    assert closes(stock("2024-06-10", start="2024-06-07")) == {"2024-06-07": "120.888", "2024-06-10": "121.79"}
    assert eps(income("2024-06-10")[0], "2024-01-28") == "1.193"


# --- without the split history ----------------------------------------------------------

def test_without_a_split_history_per_share_figures_are_withheld_and_it_is_said(world):
    world.polygon.splits_error = TimeoutError("down")
    date = "2024-05-15"
    with prices.price_run(as_of=date):
        out = stock(date)
        rows, said = income(date)
    assert "Split basis: NOT KNOWN" in out and "split history is unavailable" in out
    assert "split history is unavailable" in said
    for row in rows.values():
        assert row["Net Income"] == "1000"
        assert {eps(rows, row["Period"]), shares(rows, row["Period"])} == {"withheld"}
    assert "11.93" not in str(rows)


def test_one_run_never_changes_basis_when_the_split_history_comes_back(world):
    world.polygon.splits_error = TimeoutError("down")
    date = "2024-05-15"
    with prices.price_run(as_of=date):
        first = stock(date)
        world.polygon.splits_error = None
        again = get_verified_market_snapshot.func("NVDA", date, 5, trade_date=date)
        rows, _ = income(date)
    assert closes(first)[date] == "94.63" and "| Close | 94.63 |" in again
    assert eps(rows, "2024-01-28") == "withheld"


def test_one_run_never_changes_basis_when_the_split_history_is_lost(world):
    date = "2024-05-15"
    with prices.price_run(as_of=date):
        assert closes(stock(date))[date] == "946.30"
        world.polygon.splits_error = TimeoutError("down")
        for path in world.cache.glob("*splits*"):
            path.unlink()
        with pytest.raises(VendorUnavailableError, match="split history"):
            prices.load_ohlcv("NVDA", date)


def test_on_the_day_of_a_split_the_basis_is_not_known(world):
    """Vendors restate their history at some moment of that day, and do not say when."""
    set_clock(world.monkeypatch, ny("2024-06-10 08:00"))
    world.monkeypatch.setattr(date_window, "get_current_date", lambda: "2024-06-10")
    rows, said = income("2024-06-10")
    assert eps(rows, "2024-01-28") == "withheld" and "today" in said


# --- which splits a filing already counts --------------------------------------------------

def test_a_figure_filed_before_the_split_is_converted_once_it_has_happened(world):
    """The 10-Q of 2024-05-29 came 12 days before the split; its year-ago quarter shows it is not counted."""
    rows, _ = income("2024-06-12", "quarterly")
    assert (eps(rows, "2024-04-28"), shares(rows, "2024-04-28"), dividends(rows, "2024-04-28")) == (
        "0.598", "24890", "0.004")
    assert eps(income("2024-06-07", "quarterly")[0], "2024-04-28") == "5.98"


def test_a_quarter_first_filed_after_the_split_is_not_converted_again(world):
    """The quarter ended before the split and was filed after it, restated: the year-ago quarter shows that."""
    world.polygon.splits = [split("2025-04-15", 4, 1)]
    world.facts = facts_of(
        filing("2024-05-05", "10-Q", ("2024-01-01", "2024-03-31", 2.00, 100)),
        filing("2025-05-05", "10-Q", ("2024-01-01", "2024-03-31", 0.50, 400), ("2025-01-01", "2025-03-31", 0.60, 404)),
    )
    rows, _ = income(freq="quarterly")
    assert (eps(rows, "2025-03-31"), shares(rows, "2025-03-31")) == ("0.60", "404")
    assert (eps(rows, "2024-03-31"), shares(rows, "2024-03-31")) == ("0.50", "400")


def test_a_later_filing_that_repeats_the_old_figure_is_converted(world):
    """Being filed after a split does not make a figure restated."""
    world.polygon.splits = [split("2025-04-15", 4, 1)]
    world.facts = facts_of(
        filing("2024-05-05", "10-Q", ("2024-01-01", "2024-03-31", 2.00, 100)),
        filing("2025-05-05", "10-Q", ("2024-01-01", "2024-03-31", 2.00, 100), ("2025-01-01", "2025-03-31", 2.40, 101)),
    )
    rows, _ = income(freq="quarterly")
    assert (eps(rows, "2024-03-31"), shares(rows, "2024-03-31")) == ("0.50", "400")
    assert (eps(rows, "2025-03-31"), shares(rows, "2025-03-31")) == ("0.60", "404")


def test_a_figure_whose_basis_no_filing_shows_is_withheld_with_the_reason(world):
    world.polygon.splits = [split("2025-04-15", 4, 1)]
    world.facts = facts_of(filing("2025-05-05", "10-Q", ("2025-01-01", "2025-03-31", 0.60, 404)))
    rows, said = income(freq="quarterly")
    assert (eps(rows, "2025-03-31"), shares(rows, "2025-03-31")) == ("withheld", "withheld")
    assert rows["2025-03-31"]["Net Income"] == "1000"
    assert "Withheld" in said and "do not show which splits" in said


def test_a_filing_just_before_the_split_that_already_counts_it_is_not_converted_again(world):
    """The new shares can exist some days before the first day traded on them."""
    world.polygon.splits = [split("2025-04-15", 4, 1)]
    world.facts = facts_of(
        filing("2024-04-12", "10-Q", ("2024-01-01", "2024-03-31", 2.00, 100)),
        filing("2025-04-12", "10-Q", ("2024-01-01", "2024-03-31", 0.50, 400), ("2025-01-01", "2025-03-31", 0.60, 404)),
    )
    rows, _ = income(freq="quarterly")
    assert [eps(rows, end) for end in ("2024-03-31", "2025-03-31")] == ["0.50", "0.60"]


def test_copies_too_coarse_to_tell_the_basis_are_withheld(world):
    """After a 5% stock dividend, 0.10 is what 0.10 rounds to on either side."""
    world.polygon.splits = [split("2025-04-15", 21, 20)]
    world.facts = facts_of(
        filing("2024-05-05", "10-Q", ("2024-01-01", "2024-03-31", 0.10)),
        filing("2025-05-05", "10-Q", ("2024-01-01", "2024-03-31", 0.10), ("2025-01-01", "2025-03-31", 0.11)),
    )
    rows, _ = income(freq="quarterly")
    assert [eps(rows, end) for end in ("2024-03-31", "2025-03-31")] == ["withheld", "withheld"]


def test_a_filing_that_restates_only_part_leaves_the_rest_withheld(world):
    world.polygon.splits = [split("2025-04-15", 4, 1)]
    q1, q2 = ("2024-01-01", "2024-03-31"), ("2024-04-01", "2024-06-30")
    world.facts = facts_of(
        filing("2024-08-05", "10-Q", (*q1, 2.00, 100), (*q2, 3.00, 100)),
        filing("2025-05-05", "10-Q", (*q1, 0.50, 400), (*q2, 3.00, 100), ("2025-01-01", "2025-03-31", 0.60, 404)),
    )
    rows, _ = income(freq="quarterly")
    assert [eps(rows, end) for end in ("2024-03-31", "2024-06-30", "2025-03-31")] == ["0.50", "0.75", "withheld"]


def test_a_share_count_restated_without_a_split_on_record_withholds_the_older_figures(world):
    """The vendor's history can miss a split, for instance one from before a change of ticker."""
    world.polygon.splits = []
    y1, y2, y3 = (("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31"))
    world.facts = facts_of(
        filing("2023-02-20", "10-K", (*y1, 8.00, 100)),
        filing("2024-02-20", "10-K", (*y1, 8.00, 100), (*y2, 8.80, 100)),
        filing("2025-02-20", "10-K", (*y2, 1.10, 800), (*y3, 1.30, 804)),
    )
    rows, said = income()
    assert [eps(rows, end) for _, end in (y1, y2, y3)] == ["withheld", "1.10", "1.30"]
    assert "no split on record" in said


def test_a_share_count_tagged_in_thousands_by_mistake_is_not_a_split(world):
    """NVIDIA's of 2010: 582,648 shares, corrected a year later to 582,648,000 beside the same EPS."""
    world.polygon.splits = []
    y1, y2, y3 = (("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31"))
    world.facts = facts_of(
        filing("2024-02-20", "10-K", (*y1, 0.40, 0.57), (*y2, 0.55, 0.582648)),
        filing("2025-02-20", "10-K", (*y2, 0.55, 582.648), (*y3, 0.76, 614.688)),
    )
    rows, said = income()
    assert [eps(rows, end) for _, end in (y1, y2, y3)] == ["0.40", "0.55", "0.76"]
    assert [shares(rows, end) for _, end in (y1, y2, y3)] == ["withheld", "583", "615"]
    assert "but not the per-share figures" in said


def test_a_dividend_dated_by_the_day_it_was_declared_makes_no_row(world):
    """DELL tags each declaration under its own day beside the year's total, which read as fourteen more years."""
    y1 = ("2024-01-01", "2024-12-31")
    world.facts = facts_of(filing("2025-02-20", "10-K", (*y1, 4.60, 736, 1.48)))
    declared = {"end": "2024-06-16", "val": 0.37, "filed": "2025-02-20", "form": "10-K", "accn": "2025-02-20-10-K"}
    world.facts["facts"]["us-gaap"][DIVIDENDS]["units"]["USD/shares"].append(declared)
    rows, _ = income()
    assert list(rows) == ["2024-12-31"] and dividends(rows, "2024-12-31") == "1.48"


# --- other kinds of split ---------------------------------------------------------------

REVERSE = facts_of(
    filing("2023-02-20", "10-K", ("2022-01-01", "2022-12-31", -0.25, 800, 0.01)),
    filing("2024-02-20", "10-K", ("2022-01-01", "2022-12-31", -0.25, 800, 0.01),
           ("2023-01-01", "2023-12-31", 0.05, 808, 0.01)),
    filing("2025-02-20", "10-K", ("2023-01-01", "2023-12-31", 0.40, 101, 0.08),
           ("2024-01-01", "2024-12-31", 0.56, 102, 0.08)),
)


def test_a_reverse_split(world):
    world.polygon.splits = [split("2024-09-03", 1, 8)]
    world.polygon.bars = [bar("2024-08-29", 16.0, 1000), bar("2024-08-30", 18.0, 1000)]    # traded at 2.00 and 2.25
    world.facts = REVERSE
    before, _ = income("2024-08-30")
    out = stock("2024-08-30", start="2024-08-29")
    assert closes(out) == {"2024-08-29": "2.00", "2024-08-30": "2.25"} and out.strip().endswith(",8000")
    assert (eps(before, "2023-12-31"), shares(before, "2023-12-31")) == ("0.05", "808")

    today, said = income()
    assert [eps(today, f"{year}-12-31") for year in (2022, 2023, 2024)] == ["-2.00", "0.40", "0.56"]
    assert [shares(today, f"{year}-12-31") for year in (2022, 2023, 2024)] == ["100", "101", "102"]
    assert [dividends(today, f"{year}-12-31") for year in (2022, 2023, 2024)] == ["0.08", "0.08", "0.08"]
    assert "1-for-8 reverse split of 2024-09-03" in said


def test_a_stock_with_no_split_is_served_as_filed(world):
    world.polygon.splits = []
    y1, y2 = ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31")
    world.facts = facts_of(filing("2024-02-20", "10-K", (*y1, 5.01, 300, 1.2)),
                           filing("2025-02-20", "10-K", (*y1, 5.01, 300, 1.2), (*y2, 5.40, 297, 1.3)))
    world.polygon.bars = [bar("2024-05-15", 94.63, 1000)]
    assert closes(stock("2024-05-15"))["2024-05-15"] == "94.63"
    rows, said = income()
    assert [(eps(rows, e), shares(rows, e), dividends(rows, e)) for _, e in (y1, y2)] == [
        ("5.01", "300", "1.20"), ("5.40", "297", "1.30")]
    assert f"split basis of {TODAY}" in said and "Converted" not in said and "ithheld" not in said


def test_an_adjustment_that_is_not_a_plain_split_withholds_the_figures_before_it(world):
    """A spin-off is often recorded as a split of 1973 for 1000. It moves the price, not the number of shares."""
    world.polygon.splits = [split("2024-11-02", 1973, 1000)]
    world.polygon.bars = [bar("2024-10-31", 50.0, 1000)]
    y1, y2 = ("2022-01-01", "2022-12-31"), ("2025-01-01", "2025-12-31")
    world.facts = facts_of(filing("2023-02-20", "10-K", (*y1, 4.00, 760)),
                           filing("2026-02-20", "10-K", (*y2, 6.00, 720)))
    rows, said = income()
    assert (eps(rows, y1[1]), shares(rows, y1[1])) == ("withheld", "withheld")
    assert (eps(rows, y2[1]), shares(rows, y2[1])) == ("6.00", "720")
    assert "2024-11-02" in said and "not a plain split" in said
    assert closes(stock("2024-10-31", start="2024-10-31"))["2024-10-31"] == "98.65"     # as it traded


def test_two_splits_between_filings_are_both_counted(world):
    """Only the first copy is on the oldest shares: 4-for-1 and 10-for-1 make 40."""
    rows, _ = income("2024-06-12")
    assert eps(rows, "2020-01-26") == "0.113"       # last filed in 2022, after the first split
    world.facts = facts_of(filing("2021-02-26", "10-K", (*FY21, 6.90, 628)))
    for path in (world.cache / "sec_edgar").glob("CIK*"):
        path.unlink()
    rows, _ = income()
    assert (eps(rows, "2021-01-31"), shares(rows, "2021-01-31")) == ("0.1725", "25120")


# --- Yahoo's statements and overview, which carry no filing date ---------------------------------

def yahoo_statement(world, ends, splits):
    frame = pd.DataFrame({pd.Timestamp(end): [2.0, 100.0, 9e9] for end in ends},
                         index=["Diluted EPS", "Diluted Average Shares", "Total Revenue"])
    world.monkeypatch.setattr(yf.Ticker, "quarterly_income_stmt", property(lambda self: frame), raising=False)
    world.polygon.splits = splits
    return fundamentals.get_income_statement("NVDA", "quarterly", TODAY)


def test_yahoos_per_share_figures_from_before_a_split_are_withheld(world):
    out = yahoo_statement(world, ["2026-09-30", "2026-03-31"], [split("2026-06-01", 4, 1)])
    rows = {row.split(",")[0]: row.split(",")[1:] for row in out.splitlines() if not row.startswith("#")}
    assert rows["Diluted EPS"] == ["2.0", "withheld"] and rows["Diluted Average Shares"] == ["100.0", "withheld"]
    assert "withheld" not in rows["Total Revenue"]
    assert f"split basis of {TODAY}" in out and "4-for-1 split of 2026-06-01" in out


def test_yahoos_statement_without_a_split_is_unchanged(world):
    out = yahoo_statement(world, ["2026-09-30", "2026-03-31"], [split("2020-06-01", 4, 1)])
    assert "Diluted EPS,2.0,2.0" in out and "withheld" not in out.lower()


INFO = {"longName": "X", "marketCap": 1000, "trailingEps": 3.0, "trailingPE": 30.0, "bookValue": 8.0}


@pytest.mark.parametrize("splits, error, reason", [
    ([split("2026-10-01", 4, 1)], None, "4-for-1 split of 2026-10-01"),
    ([], TimeoutError("down"), "split history is unavailable"),
])
def test_yahoos_overview_withholds_per_share_figures_it_cannot_place(world, splits, error, reason):
    world.monkeypatch.setattr(yf.Ticker, "info", property(lambda self: INFO))
    world.polygon.splits, world.polygon.splits_error, world.yahoo_error = splits, error, error
    out = fundamentals.get_fundamentals("NVDA", TODAY)
    for line in ("EPS (TTM): withheld", "PE Ratio (TTM): withheld", "Book Value: withheld", "Market Cap: 1000"):
        assert line in out
    assert reason in out


def test_yahoos_overview_long_after_a_split_is_unchanged_and_names_its_basis(world):
    world.monkeypatch.setattr(yf.Ticker, "info", property(lambda self: INFO))
    out = fundamentals.get_fundamentals("NVDA", TODAY)
    assert "EPS (TTM): 3.0" in out and "withheld" not in out and f"split basis of {TODAY}" in out


# --- the split history itself -------------------------------------------------------------

def test_both_vendors_give_the_same_split_history(world):
    world.yahoo = yahoo_frame({"2021-07-20": 18.0, "2024-06-10": 121.0}, {"2021-07-20": 4.0, "2024-06-10": 10.0})
    expected = [["2021-07-20", 4.0], ["2024-06-10", 10.0]]
    assert [list(s) for s in polygon.load_splits("NVDA")] == expected
    assert [list(s) for s in ohlcv.load_splits("NVDA")] == expected


def test_a_yahoo_answer_without_a_split_column_is_not_a_stock_without_splits(world):
    world.yahoo = world.yahoo.drop(columns="Stock Splits")
    with pytest.raises(VendorUnavailableError):
        ohlcv.load_splits("NVDA")


def test_the_split_history_is_asked_for_once_a_day(world):
    for _ in range(3):
        stock("2024-05-15")
        income("2024-05-15")
    assert world.polygon.splits_asked == 1


def test_the_log_and_the_report_name_the_basis(world):
    from tradingagents.reporting import price_data_text

    with prices.price_run(as_of="2024-05-15") as run:
        stock("2024-05-15")
    assert run.records["NVDA"]["split_basis"] == "2024-05-15"
    json.dumps(run.records)
    assert "split basis 2024-05-15" in price_data_text({"price_data": run.records})
    world.polygon.splits_error = TimeoutError("down")
    for path in world.cache.glob("*splits*"):
        path.unlink()
    with prices.price_run(as_of="2024-05-15") as run:
        stock("2024-05-15")
    assert "split basis not known" in price_data_text({"price_data": run.records})


def test_the_single_call_of_the_evaluation_is_not_shown_the_split_history():
    """It holds splits from after the date, which the full system is not shown either."""
    from stockai_eval.single_call import tool_text

    answer = {"kind": "splits", "type": "json", "request": ["polygon", "NVDA", TODAY], "value": [["2024-06-10", 10.0]]}
    assert tool_text([answer]) == ""


@pytest.mark.parametrize("resumed", [False, True])
def test_a_streamed_run_reads_on_its_own_date_also_when_resumed(resumed):
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    graph, seen = object.__new__(TradingAgentsGraph), []
    graph.config = {}

    def stream(graph_input, **kwargs):
        seen.append(prices.split_basis("2024-05-01"))
        yield (), "values", {"messages": []}

    graph.graph = SimpleNamespace(stream=stream, get_state=lambda config: SimpleNamespace(
        values={"trade_date": "2024-05-15"}))
    args = {"config": {"configurable": {}}}
    list(graph.stream_run(None if resumed else {"trade_date": "2024-05-15"}, **args))
    assert seen == ["2024-05-15"]


def test_a_plain_run_reads_on_its_own_date():
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    seen = []

    def invoke(graph_input, **kwargs):
        seen.append(prices.split_basis("2024-05-01"))
        return {"final_rating": "Hold"}

    graph = SimpleNamespace(
        debug=False, graph=SimpleNamespace(invoke=invoke), create_run_state=lambda *a: {}, _saved_prices=lambda args: None,
        propagator=SimpleNamespace(get_graph_args=lambda callbacks: {}), checkpoint_input=lambda state: state,
        record_decision=lambda *a: None, clear_checkpoint_on_success=lambda *a: None)
    TradingAgentsGraph._run_graph(graph, "NVDA", "2024-05-15")
    assert seen == ["2024-05-15"]
