"""One vendor answer, kept on disk and served to every repeat of a case. No network."""

from __future__ import annotations

import threading
import time

import pandas as pd
import pytest

from tradingagents.dataflows import router
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.recording import Recorder, recorded, recording

pytestmark = pytest.mark.unit


def counted(answers):
    calls = []

    @recorded("thing", leave_out=("screen",))
    def ask(ticker, day=None, screen=None):
        calls.append((ticker, day))
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer
    return ask, calls


def test_without_a_recorder_every_call_reaches_the_vendor():
    ask, calls = counted(["a", "b"])
    assert [ask("X"), ask("X")] == ["a", "b"] and len(calls) == 2


def test_the_first_answer_is_served_to_every_reader_and_survives_a_restart(tmp_path):
    ask, calls = counted(["first", "second", "third"])
    with recording(Recorder(tmp_path), "r1"):
        assert ask("X", "2027-01-15") == "first"
    with recording(Recorder(tmp_path), "r2"):       # a new process would do the same
        assert ask("X", day="2027-01-15", screen=len) == "first"    # however the call is spelled
        assert ask("X", "2027-01-08") == "second"   # another request is another answer
    assert len(calls) == 2


def test_a_vendor_failure_is_the_same_failure_for_every_repeat(tmp_path):
    ask, calls = counted([NoMarketDataError("X", "X-Y", "stale"), VendorUnavailableError("throttled"), "late"])
    recorder = Recorder(tmp_path)
    for reader in ("r1", "r2"):
        with recording(recorder, reader), pytest.raises(NoMarketDataError) as caught:
            ask("X")
        assert (caught.value.symbol, caught.value.canonical, caught.value.detail) == ("X", "X-Y", "stale")
    with recording(recorder, "r1"), pytest.raises(VendorUnavailableError, match="throttled"):
        ask("Y")
    assert len(calls) == 2
    recorder.forget()
    with recording(recorder, "r1"):
        assert ask("Y") == "late"


def test_an_unknown_error_is_not_kept(tmp_path):
    ask, calls = counted([RuntimeError("bug"), "fine"])
    with recording(Recorder(tmp_path), "r1"):
        with pytest.raises(RuntimeError):
            ask("X")
        assert ask("X") == "fine"


def test_prices_come_back_digit_for_digit(tmp_path):
    bars = pd.DataFrame({"Date": pd.date_range("2026-12-21", periods=3, tz="America/New_York"),
                         "Close": [0.1 + 0.2, 1 / 3, 123456.789012345]})
    ask, _ = counted([bars])
    recorder = Recorder(tmp_path)
    with recording(recorder, "r1"):
        first = ask("X")
    with recording(Recorder(tmp_path), "r2"):
        second = ask("X")
    assert list(first["Close"]) == list(second["Close"]) == list(bars["Close"])
    assert list(pd.to_datetime(second["Date"])) == list(bars["Date"])


def test_repeats_asking_at_once_make_one_request(tmp_path):
    calls = []

    @recorded("slow")
    def ask(ticker):
        calls.append(ticker)
        time.sleep(0.05)
        return f"answer {len(calls)}"

    recorder, answers = Recorder(tmp_path), []

    def repeat(name):
        with recording(recorder, name):
            answers.append(ask("X"))
    threads = [threading.Thread(target=repeat, args=(f"r{i}",)) for i in (1, 2, 3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert calls == ["X"] and set(answers) == {"answer 1"}


def test_what_a_reader_was_given_can_be_read_back(tmp_path):
    ask, _ = counted(["one", "two"])
    recorder = Recorder(tmp_path)
    with recording(recorder, "r1"):
        ask("X")
        ask("X")
    with recording(recorder, "r2"):
        ask("Z")
    assert [(e["kind"], e["value"]) for e in Recorder(tmp_path).read_by("r1")] == [("thing", "one")]


def test_the_router_is_recorded(tmp_path, monkeypatch):
    answers = iter(["monday", "tuesday"])
    monkeypatch.setitem(router.VENDOR_METHODS["get_news"], "yfinance", lambda *a: next(answers))
    recorder = Recorder(tmp_path)
    for reader in ("r1", "r2", "r3"):
        with recording(recorder, reader):
            assert router.route_to_vendor("get_news", "X", "2027-01-08", "2027-01-15") == "monday"
