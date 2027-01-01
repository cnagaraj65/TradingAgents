"""The logger on the real graph, with scripted models, fake prices and a fake clock. No network."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta

import pytest
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from stockai_config import STOCKAI_CONFIG
from stockai_eval import logger as evaluation
from stockai_eval.cases import load_cases
from stockai_eval.settings import PILOT, STAGE2, Stage
from stockai_eval.single_call import PROMPT, SingleCall
from stockai_eval.spend import read_ledger
from tests.test_graph_end_to_end import ScriptedModel, _Client
from tests.test_input_checks import long_history, yahoo  # noqa: F401 - yahoo is a fixture
from tradingagents.agents import context
from tradingagents.agents.analysts import sentiment_analyst
from tradingagents.dataflows import router
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph import trading_graph

pytestmark = pytest.mark.unit
DATE = "2026-12-24"         # a Thursday, the last session of its week
STAGE = Stage("test", "test", dates=4, tickers=2, cap=50.0, weekly=True)
RATING = SingleCall(rating="Buy", entry=100.0, stop=95.0, target=115.0, reasons="r")


class PaidModel(ScriptedModel):
    """ScriptedModel that reports usage under a priced name; ``single`` answers the one-call arm."""

    prompts: list = Field(default_factory=list)
    broken: list = Field(default_factory=list)      # one entry is used up per failing call
    model: str = "claude-haiku-5-5"
    max_tokens: int = 16_000

    def _get_ls_params(self, stop=None, **kwargs):
        return {**super()._get_ls_params(stop, **kwargs), "ls_model_name": self.model}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.broken:
            self.broken.pop()
            raise RuntimeError("provider unavailable")
        result = super()._generate(messages, stop, run_manager, **kwargs)
        message = result.generations[0].message
        message.usage_metadata = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
        return result

    def with_structured_output(self, schema, **kwargs):
        if schema is not SingleCall:
            raise NotImplementedError

        def answer(messages):
            self.invoke("counted")
            self.prompts.append(messages[0].content[0])
            return RATING
        return RunnableLambda(answer)


class Clock:
    def __init__(self, text=f"{DATE} 18:00"):
        self.now, self.step = datetime.fromisoformat(text), timedelta(0)

    def __call__(self):
        self.now += self.step
        return self.now


@pytest.fixture
def lab(monkeypatch, tmp_path, yahoo):  # noqa: F811
    """One evening's logging with everything outside the process faked; ``lab.run()`` logs the date."""
    class Lab:
        model, clock, root = PaidModel(), Clock(), tmp_path / "eval"
        asked, stage, version = [], STAGE, {"fingerprint": "v1"}
        http_clients: list = []
        drawn = [{"ticker": "AAA", "symbol": "AAA"}, {"ticker": "BBB", "symbol": "BBB"}]

        def run(self, stage=None):
            return evaluation.log_date(stage or self.stage, self.root, config, clock=self.clock,
                                       draw=lambda date, count: self.drawn[:count],
                                       version=lambda: self.version, pause=lambda seconds: None, say=lambda text: None)

        def records(self, name="*"):
            return {p.relative_to(self.root / "dates" / DATE).as_posix(): json.loads(p.read_text(encoding="utf-8"))
                    for p in sorted((self.root / "dates" / DATE).glob(f"*/{name}.json"))}

    lab = Lab()
    lab.asked, lab.http_clients = [], []
    yahoo.bars = long_history()
    yahoo.at(f"{DATE} 18:00")
    lab.yahoo = yahoo
    lab.config = config = copy.deepcopy(DEFAULT_CONFIG)
    config.update({k: STOCKAI_CONFIG[k] for k in ("verdict", "fact_check", "reddit_enabled", "llm_provider",
                                                  "deep_think_llm", "quick_think_llm", "checkpoint_enabled")})
    for method, vendors in router.VENDOR_METHODS.items():
        if method not in ("get_stock_data", "get_indicators"):
            for vendor in vendors:
                monkeypatch.setitem(vendors, vendor, lambda *a, _m=method, **k:
                                    lab.asked.append((_m, *a)) or f"{_m} answer {len(lab.asked)}")
    monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "no posts")
    context._identity.cache_clear()

    def client(config, tier, callbacks=(), http_client=None, **kwargs):
        lab.http_clients.append((callbacks[0], http_client))
        model = lab.model.model_copy(update={"callbacks": list(callbacks)})
        return _Client(model)
    monkeypatch.setattr(trading_graph, "create_tier_client", client)
    monkeypatch.setattr(evaluation, "create_tier_client", client)
    return lab


def test_a_date_is_logged_three_times_on_the_same_data(lab):
    lab.run()

    runs = lab.records("r[123]")
    assert sorted(runs) == [f"{t}/r{n}.json" for t in ("AAA", "BBB") for n in (1, 2, 3)]
    assert {(r["status"], r["rating"], r["verdict"]) for r in runs.values()} == {("done", "Overweight", "No trade")}
    assert all(r["started"][:10] == r["finished"][:10] == DATE and r["attempts"] == 1 for r in runs.values())
    # Each request went to its vendor once per case, not once per repeat.
    own = [request for request in lab.asked if request[1] in ("AAA", "BBB")]
    assert len(own) == len(set(own)) > 5
    assert max(lab.asked.count(request) for request in lab.asked) == 2      # news of the whole market, for both
    # Each repeat has files of its own: checkpoints, price cache, memory and state logs.
    for n in (1, 2, 3):
        home = lab.root / f"r{n}"
        assert (home / "memory.md").exists() and (home / "cache").is_dir()
        assert len(list((home / "results").rglob("full_states_log_*.json"))) == 2
    cases, dropped = load_cases(lab.root)
    assert [c.ticker for c in cases] == ["AAA", "BBB"] and dropped == []
    assert cases[0].trend is True and cases[0].single == ["Buy"] * 3 and cases[0].verdict == ["No trade"] * 3


def test_a_blocked_buy_says_which_rules_blocked_it(lab):
    lab.run()
    assert lab.records("r1")["AAA/r1.json"]["blocked_by"] == [
        "Rule 2 Stop", "Rule 3 Reward to risk", "Veto that could not be read"]


def test_the_single_call_reads_what_repeat_one_read(lab):
    lab.run()
    prompts = [p["text"] for p in lab.model.prompts]
    assert len(prompts) == 6 and len(set(prompts)) == 2     # the same words for all three repeats
    assert prompts[0].startswith(PROMPT.format(date=DATE, ticker="AAA"))
    for method in ("stocktwits", "get_news", "get_balance_sheet", "get_verified_market_snapshot", "get_stock_data", "get_indicators"):
        assert f"## {method}" in prompts[0], method
    assert "Report." not in prompts[0]                      # no agent's words
    assert lab.model.prompts[0]["cache_control"] == {"type": "ephemeral"}
    record = lab.records("single-*")["AAA/single-1.json"]
    assert record["rating"] == "Buy" and record["levels"] == {"entry": 100.0, "stop": 95.0, "target": 115.0}
    assert record["rules_verdict"] == "No trade"            # an entry at 100 is too far from the last close
    assert load_cases(lab.root)[0][0].single_verdict == ["No trade"] * 3


def test_a_run_that_crosses_midnight_is_dropped_and_listed(lab):
    lab.clock.now, lab.clock.step = datetime.fromisoformat(f"{DATE} 23:05"), timedelta(minutes=9)
    lab.run()
    cases, dropped = load_cases(lab.root)
    assert cases == []
    assert any("crossed midnight" in d["reason"] for d in dropped)
    assert {d["ticker"] for d in dropped} == {"AAA", "BBB"}     # BBB never started
    assert not lab.records("single-*")


def test_no_case_starts_after_half_past_eleven(lab):
    lab.clock = Clock(f"{DATE} 23:31")
    lab.run()
    assert not lab.model.calls
    assert {d["reason"] for d in load_cases(lab.root)[1]} == {"not started: later than 23:30"}


def test_a_failed_run_is_tried_three_times_and_then_drops_the_case_for_every_arm(lab):
    lab.model.broken = [1] * 200
    lab.run()
    assert {r["attempts"] for r in lab.records("r[123]").values()} == {3}
    cases, dropped = load_cases(lab.root)
    assert cases == [] and all("provider unavailable" in d["reason"] for d in dropped)
    assert not lab.records("single-*") and lab.model.prompts == []


def test_one_failure_is_retried_and_counted(lab):
    lab.model.broken = [1]
    lab.run()
    assert sorted(r["attempts"] for r in lab.records("r[123]").values()) == [1, 1, 1, 1, 1, 2]
    assert len(load_cases(lab.root)[0]) == 2


def test_the_cap_stops_the_evening(lab):
    lab.run(Stage("test", "test", dates=4, tickers=2, cap=0.009, weekly=True))
    made = len(lab.model.calls)
    assert 0 < made < 12       # one case is about 60
    cases, dropped = load_cases(lab.root)
    assert cases == [] and {d["reason"] for d in dropped} == {"not finished: the spending cap was reached"}
    assert sum(call["usd"] for call in read_ledger(lab.root / "spend.jsonl")) <= 0.009


def test_every_model_of_an_evening_reports_its_retries(lab):
    lab.run()
    assert len(lab.http_clients) == 3 * 2 + 2 * 3       # both models of each repeat, and the single calls
    for meter, http_client in lab.http_clients:
        assert [hook.__self__ for hook in http_client.event_hooks["request"]] == [meter]


def test_logging_the_same_evening_again_repeats_nothing(lab):
    lab.run()
    made, asked = len(lab.model.calls), len(lab.asked)
    lab.run()
    assert (len(lab.model.calls), len(lab.asked)) == (made, asked)


def test_a_stock_without_todays_close_costs_nothing(lab):
    lab.yahoo.bars = long_history("2026-12-23")
    lab.run()
    assert not lab.model.calls
    assert all("no close for 2026-12-24" in d["reason"] for d in load_cases(lab.root)[1])


@pytest.mark.parametrize("now, why", [
    ("2026-12-25 18:00", "not a trading day"),
    ("2026-12-24 12:30", "not closed"),                     # New York closes at 13:00 on this day
    ("2026-12-23 18:00", "last trading day of its week"),
])
def test_a_wrong_moment_is_refused_before_anything_is_written(lab, now, why):
    from tests.test_input_checks import ny
    lab.clock = Clock(datetime.fromtimestamp(ny(now).timestamp()).isoformat())
    with pytest.raises(evaluation.Refused, match=why):
        lab.run()
    assert not lab.root.exists()


def test_a_changed_version_and_a_fifth_date_are_refused(lab):
    lab.run()
    lab.version = {"fingerprint": "v2"}
    with pytest.raises(evaluation.Refused, match="version has changed"):
        lab.run()
    lab.version = {"fingerprint": "v1"}
    for day in ("2026-12-04", "2026-12-11", "2026-12-18"):
        (lab.root / "dates" / day).mkdir()
    (lab.root / "dates" / DATE).rename(lab.root / "dates" / "2026-11-27")
    with pytest.raises(evaluation.Refused, match="all 4 dates"):
        lab.run()


def test_the_stages_are_the_approved_ones():
    assert (PILOT.dates, PILOT.tickers, PILOT.cap) == (1, 5, 6.0)
    assert (STAGE2.dates, STAGE2.tickers, STAGE2.cap) == (4, 20, 70.0)
    assert PILOT.folder != STAGE2.folder


def test_the_command_line_spends_nothing_unless_told_and_knows_no_third_stage(lab, monkeypatch, capsys):
    from stockai_eval.__main__ import main

    monkeypatch.setattr("stockai_eval.__main__.log_date", lambda *a, **k: pytest.fail("started a run"))
    assert main(["run", "--stage", "pilot"]) == 0
    said = capsys.readouterr().out
    assert "$6" in said and "270" in said and "Nothing was run" in said
    with pytest.raises(SystemExit):
        main(["run", "--stage", "3"])


def test_a_report_is_saved_but_not_made_while_an_evening_is_being_logged(lab, monkeypatch, capsys):
    from stockai_eval.__main__ import main
    from tradingagents.dataflows.files import locked

    lab.run()
    monkeypatch.setattr("stockai_eval.__main__.HOME", lab.root.parent)
    lab.root.rename(lab.root.parent / PILOT.folder)
    folder = lab.root.parent / PILOT.folder
    with locked(folder / "logger"):
        assert main(["check", "--stage", "pilot"]) == 1
    assert "being logged" in capsys.readouterr().err and not (folder / "report.md").exists()
    assert main(["check", "--stage", "pilot"]) == 0
    saved = (folder / "report.md").read_text(encoding="utf-8")
    assert "6 full runs, $" in saved and "6 single calls, $" in saved and "## Blocked buys" in saved


def test_the_prompt_is_the_one_in_the_plan():
    from pathlib import Path

    plan = (Path(__file__).parents[1] / "docs" / "evaluation_plan.md").read_text(encoding="utf-8")
    quoted = " ".join(line.lstrip("> ") for line in plan.split("single LLM call\n")[-1].splitlines() if line.startswith(">"))
    assert " ".join(quoted.split()) == " ".join((PROMPT + " {tool outputs}").split())


