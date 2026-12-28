"""The scorer: returns worked out by hand, the fixed pass mark, and when it must refuse."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stockai_eval import outcomes, score
from stockai_eval.cases import Case
from stockai_eval.outcomes import MissingPrice, Prices, excess
from tradingagents.dataflows.vendors import polygon

pytestmark = pytest.mark.unit
DAYS = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2027-01-15", periods=100)]
SPY = Prices(dict.fromkeys(DAYS, 100.0))


def path(closes, **events):
    return Prices(dict(zip(DAYS, closes, strict=False)), **events)


# --- one return ---------------------------------------------------------------

def test_the_window_starts_at_the_first_close_after_the_date_and_lasts_21_sessions():
    closes = [10.0, 20.0] + [21.0] * 20 + [30.0] + [99.0] * 77      # entry is DAYS[1], exit DAYS[22]
    assert excess(path(closes), SPY, DAYS[0], 21) == (pytest.approx(0.5), "")


def test_spys_return_over_the_same_sessions_is_taken_off():
    spy = path([100.0 + i for i in range(100)])
    assert excess(path([50.0] * 100), spy, DAYS[0], 21)[0] == pytest.approx(-(122 / 101 - 1))


def test_dividends_and_splits_inside_the_window_count_and_others_do_not():
    halved = [100.0] * 10 + [50.0] * 90
    assert excess(path(halved, splits={DAYS[10]: 2.0}), SPY, DAYS[0], 21)[0] == pytest.approx(0.0)
    paid = path([100.0] * 100, dividends={DAYS[1]: 5.0, DAYS[5]: 1.0, DAYS[23]: 5.0})
    assert excess(paid, SPY, DAYS[0], 21)[0] == pytest.approx(0.01)     # entry day and after exit: not received


def test_a_delisted_stock_leaves_at_its_last_close_and_the_money_returns_to_spy():
    spy = path([100.0] * 11 + [110.0] * 89)
    stock = path([100.0] * 10 + [120.0], delisted=DAYS[11])            # last close DAYS[10]
    value, note = excess(stock, spy, DAYS[0], 21)
    assert value == pytest.approx(1.2 * 1.1 - 1.1) and "delisted" in note



def test_a_delisting_recorded_a_few_days_after_the_last_trade_is_still_one():
    """Hess last traded on 2025-07-17 and Polygon dates the delisting 2025-07-21."""
    stock = [100.0] * 21 + [120.0]                                      # last close DAYS[21], exit DAYS[22]
    assert excess(path(stock, delisted=DAYS[24]), SPY, DAYS[0], 21)[0] == pytest.approx(0.2)
    with pytest.raises(MissingPrice, match="exit"):                     # suspended for weeks: that price was not for sale
        excess(path(stock, delisted=DAYS[60]), SPY, DAYS[0], 21)


def test_missing_prices_are_missing():
    with pytest.raises(MissingPrice, match="exit"):
        excess(path([100.0] * 10), SPY, DAYS[0], 21)                    # stops without a delisting date
    with pytest.raises(MissingPrice, match="entry"):
        excess(Prices({d: 1.0 for d in DAYS if d != DAYS[1]}), SPY, DAYS[0], 21)
    with pytest.raises(outcomes.NotClosed):
        excess(SPY, path([100.0] * 15), DAYS[0], 21)


# --- the verdict of the test -----------------------------------------------------

def world(dates=52, edge=0.0, noise=0.05, seed=1, buy_all=False):
    """Cases and 21-day excess returns. The verdict buys the stocks that go on to gain ``edge`` more."""
    rng, cases, found = np.random.default_rng(seed), [], {}
    for day in pd.date_range("2027-01-15", periods=dates, freq="7D"):
        for n in range(20):
            date, ticker, good = f"{day:%Y-%m-%d}", f"T{rng.integers(200):03d}_{n}", bool(rng.random() < 0.3)
            pick = "Buy" if good or buy_all else "Hold"
            trend, single = bool(rng.random() < 0.4), ["Buy" if rng.random() < 0.4 else "Hold" for _ in range(3)]
            cases.append(Case(date, ticker, trend=trend, rating=[pick] * 3, verdict=[pick] * 3, single=single,
                              runs=[{}] * 3, singles=[{"rules_verdict": answer} for answer in single]))
            found[date, ticker] = rng.normal(edge if good else 0, noise)
    return cases, found


def test_a_real_edge_passes_against_all_three():
    result = score.judge(*world(edge=0.06), dropped=[])
    assert result["verdict"]["outcome"] == "PASS"
    assert all(c["low"] > 0 for c in result["verdict"]["against"].values())
    assert set(result["rating"]["against"]) == {"SPY", "trend rule", "single call's rating"}
    assert set(result["verdict"]["against"]) == {"SPY", "trend rule", "single call's verdict after the same rules"}


def test_each_output_must_beat_its_own_counterpart():
    """The single call's rules_verdict matches the verdict exactly; its plain rating is worthless."""
    cases, found = world(edge=0.06)
    for case in cases:
        case.singles = [{"rules_verdict": answer} for answer in case.verdict]
    result = score.judge(cases, found, dropped=[])
    assert result["rating"]["outcome"] == "PASS"
    assert result["verdict"]["outcome"] == "FAIL: not shown"
    assert result["verdict"]["why"] == ["not shown to beat single call's verdict after the same rules"]


def test_the_verdict_against_the_plain_rating_is_shown_and_decides_nothing():
    cases, found = world(edge=0.06)
    for case in cases:
        case.single = list(case.verdict)            # the plain rating is as good as the verdict
    result = score.judge(cases, found, dropped=[])
    assert result["verdict"]["outcome"] == "PASS" and result["rating"]["outcome"] == "FAIL: not shown"
    assert result["verdict"]["information"]["single call's rating"]["mean"] == pytest.approx(0)
    assert result["rating"]["information"] == {}


def test_a_worthless_system_fails_and_says_which_kind():
    assert score.judge(*world(noise=0.004), dropped=[])["rating"]["outcome"] == "FAIL: no useful benefit"
    assert score.judge(*world(noise=0.12), dropped=[])["rating"]["outcome"] == "FAIL: not shown"


def test_beating_spy_alone_is_not_enough():
    cases, found = world(edge=0.06)
    for case in cases:
        case.single = list(case.rating)
    result = score.judge(cases, found, dropped=[])["rating"]
    assert result["against"]["SPY"]["low"] > 0 and result["outcome"] == "FAIL: not shown"


def test_too_few_buys_or_too_many_dropped_cases_fail_it():
    cases, found = world(edge=0.06)
    few = [c for c in cases if c.rating[0] == "Buy"][49:]
    for case in few:
        case.rating = ["Hold"] * 3
    assert "49 buys" in " ".join(score.judge(cases, found, dropped=[])["rating"]["why"])
    cases, found = world(edge=0.06)
    gone = [{"date": "d", "ticker": str(i), "reason": "r"} for i in range(116)]
    result = score.judge(cases, found, dropped=gone)["verdict"]     # 116 of 1,156 is more than 10%
    assert result["outcome"].startswith("FAIL") and "dropped" in " ".join(result["why"])


def test_the_cost_is_taken_off_each_buy_and_a_split_vote_is_a_part_of_one():
    case = Case("2027-01-15", "A", True, ["Buy", "Hold", "Hold"], ["Hold"] * 3, ["Hold"] * 3, [{}] * 3,
                [{"rules_verdict": "Buy"}, {"rules_verdict": "No trade"}, {"rules_verdict": "REVIEW"}])
    values = score.arm_values([case], {("2027-01-15", "A"): 0.032}, cost=0.002)
    assert values["rating"][0] == pytest.approx(0.01) and values["verdict"][0] == 0
    assert values["trend rule"][0] == pytest.approx(0.03) and values["SPY"][0] == 0
    assert values["single call's rating"][0] == 0
    assert values["single call's verdict after the same rules"][0] == pytest.approx(0.01)


def test_the_wider_of_the_two_intervals_decides():
    dates = np.repeat([f"d{i:02d}" for i in range(52)], 20)
    one_ticker = np.array(["HOT" if i % 20 == 0 else f"T{i}" for i in range(1040)])
    values = np.where(one_ticker == "HOT", 0.2, 0.0)        # every gain comes from one stock
    found = score.interval(values, dates, one_ticker, 3.29)
    assert found["mean"] == pytest.approx(0.01) and found["by_ticker"] > found["by_date"]
    assert found["low"] == pytest.approx(found["mean"] - 3.29 * found["by_ticker"]) and found["low"] < 0


def test_the_multiplier_is_fixed_for_52_dates_and_must_be_given_for_fewer():
    cases, found = world(dates=45, edge=0.06)
    with pytest.raises(score.Refused, match="calib.py"):
        score.judge(cases, found, dropped=[])
    assert score.judge(cases, found, dropped=[], multiplier=3.5)["verdict"]["outcome"] == "PASS"
    cases, found = world(dates=39, edge=0.06)
    assert score.judge(cases, found, dropped=[], multiplier=3.8)["verdict"]["outcome"] == "INCOMPLETE"


def test_nothing_is_scored_before_the_last_window_closes(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "load_cases", lambda root, repeats: (world(dates=52)[0], []))
    monkeypatch.setattr(outcomes, "fetch", lambda *a: pytest.fail("asked for a price"))
    last = world(dates=52)[0][-1].date
    with pytest.raises(score.Refused, match="last 21-day window"):
        score.run(tmp_path, today=last)
    monkeypatch.setattr(score, "load_cases", lambda root, repeats: (world(dates=4)[0], []))
    with pytest.raises(score.Refused, match="4 of 52 dates"):
        score.run(tmp_path, today="2029-01-01")


def test_the_scorer_reads_prices_drops_what_is_missing_and_leads_with_the_result(tmp_path, monkeypatch):
    cases, _ = world(dates=52, buy_all=True)
    calendar = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2027-01-15", "2028-06-30")]
    lost = cases[7].ticker

    def fetch(ticker, start, end):
        if ticker == lost:
            raise MissingPrice("no prices")
        drift = 0 if ticker == "SPY" else 0.002
        return Prices({d: 100 * (1 + drift) ** i for i, d in enumerate(calendar) if start <= d <= end})
    monkeypatch.setattr(score, "load_cases", lambda root, repeats: (cases, []))
    monkeypatch.setattr(outcomes, "fetch", fetch)
    result, text = score.run(tmp_path, today="2028-07-01")
    assert text.splitlines()[2].startswith("**Agents' rating: PASS")
    assert f"| {cases[7].date} | {lost} | no prices |" in text
    assert "| Agents' rating | single call's rating |" in text
    assert "| Python verdict | single call's verdict after the same rules |" in text
    assert "| Python verdict | single call's rating (for information only) |" in text
    assert "| Agents' rating | single call's rating (for information only) |" not in text
    assert result[63]["rating"]["against"]["SPY"]["mean"] > result[21]["rating"]["against"]["SPY"]["mean"] > 0
    assert (tmp_path / "outcomes.json").exists()


# --- the Polygon requests behind it ------------------------------------------------

def test_outcome_prices_are_unadjusted_with_dividends_splits_and_delisting(monkeypatch):
    asked = {}

    def answer(name, rows):
        def call(**kwargs):
            asked[name] = kwargs
            return iter(rows)
        return call
    stamp = int(pd.Timestamp("2027-01-19", tz="America/New_York").timestamp() * 1000)
    fake = SimpleNamespace(
        list_aggs=answer("bars", [SimpleNamespace(timestamp=stamp, close=10.0)]),
        list_dividends=answer("dividends", [SimpleNamespace(ex_dividend_date="2027-02-01", cash_amount=0.5, currency="USD")]),
        list_splits=answer("splits", [SimpleNamespace(execution_date="2027-02-02", split_from=1, split_to=4)]),
        list_tickers=answer("listing", [SimpleNamespace(ticker="A", delisted_utc="2027-03-01T05:00:00Z")]))
    monkeypatch.setenv("POLYGON_API_KEY", "k")
    monkeypatch.setitem(sys.modules, "massive", SimpleNamespace(RESTClient=lambda **k: fake))
    got = polygon.outcome_data("A", "2027-01-15", "2027-05-01")
    assert got == {"closes": {"2027-01-19": 10.0}, "dividends": {"2027-02-01": 0.5}, "splits": {"2027-02-02": 4.0},
                   "delisted": "2027-03-01"}
    assert asked["bars"]["adjusted"] is False and asked["listing"]["active"] is False
