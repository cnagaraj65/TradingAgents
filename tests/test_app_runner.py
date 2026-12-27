"""The app's worker: one run at a time, no restarts, progress per agent, resume from the checkpoint."""

import ast
import sys
import threading
from pathlib import Path

import pytest

from stockai_app import models, runner
from stockai_config import STOCKAI_CONFIG
from tests.test_graph_end_to_end import TRADE_DATE, ScriptedModel, _graph, offline  # noqa: F401

pytestmark = pytest.mark.unit

APP_DIR = Path(runner.__file__).parent
ALL_ANALYSTS = ("market", "social", "news", "fundamentals")


@pytest.fixture(autouse=True)
def _no_run_left_over(monkeypatch):
    monkeypatch.setattr(runner, "_active", None)


def request(analysts=ALL_ANALYSTS, portfolio=None):
    return runner.RunRequest(ticker="NVDA", trade_date=TRADE_DATE, analysts=analysts,
                             config=runner.build_config("deep-model", "quick-model", 1),
                             portfolio=portfolio)


def finish(run):
    run.thread.join(timeout=30)
    assert not run.active
    return run


@pytest.fixture
def real_graph(tmp_path, monkeypatch, offline):  # noqa: F811
    """The package's own graph, checkpointed, with a scripted model behind it."""
    def use(model):
        monkeypatch.setattr(
            runner, "TradingAgentsGraph",
            lambda **k: _graph(tmp_path, monkeypatch, model, checkpoint_enabled=True))
        return model
    return use


def test_no_module_the_worker_uses_imports_streamlit():
    """The page reads a run's snapshot; the worker cannot touch the page it does not know."""
    for path in APP_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not [n for n in names if n.split(".")[0] == "streamlit"], path.name


def test_the_config_is_stockais_with_the_choices_on_screen():
    config = runner.build_config("deep-model", "quick-model", 2)

    changed = {k for k in config if config[k] != STOCKAI_CONFIG.get(k)}
    assert changed <= {"deep_think_llm", "quick_think_llm", "max_debate_rounds"}
    assert set(config) == set(STOCKAI_CONFIG)
    assert (config["deep_think_llm"], config["quick_think_llm"], config["max_debate_rounds"]) == \
        ("deep-model", "quick-model", 2)
    config["data_vendors"]["news_data"] = "changed"
    assert STOCKAI_CONFIG["data_vendors"]["news_data"] == "polygon,yfinance"


def test_every_agent_of_a_real_run_is_reported_finished(real_graph):
    real_graph(ScriptedModel(structured=True))

    run = finish(runner.start(request()))

    assert run.error is None
    assert run.rating == "Overweight"
    assert dict(run.progress()) == dict.fromkeys(runner.AGENTS, runner.DONE)
    assert run.settings["version"]


def test_a_failed_run_is_not_restarted_and_resumes_from_its_checkpoint(real_graph):
    model = real_graph(ScriptedModel(fail_at=12))     # the first risk debater

    run = finish(runner.start(request()))

    assert run.error == "RuntimeError: provider unavailable"
    assert run.final_state is None and run.rating is None
    assert len(model.calls) == 12                     # nothing was run again by itself
    progress = dict(run.progress())
    assert progress["Trader"] == runner.DONE
    assert progress["Aggressive Analyst"] == runner.FAILED
    assert progress["Portfolio Manager"] == runner.WAITING

    finish(runner.start(run.request, resume=run))

    assert run.error is None and run.rating == "Overweight"
    assert run.attempts == 2
    assert len(model.calls) == 12 + 4                 # the three debaters and the manager only
    assert dict(run.progress()) == dict.fromkeys(runner.AGENTS, runner.DONE)


def test_agents_a_checkpoint_already_holds_are_not_shown_as_waiting(real_graph):
    """After a restart of the app the page has no record of the first attempt."""
    real_graph(ScriptedModel(fail_at=12))
    finish(runner.start(request()))

    run = finish(runner.start(request()))

    progress = dict(run.progress())
    assert run.rating == "Overweight"
    assert progress["Market Analyst"] == progress["Trader"] == runner.SAVED
    assert progress["Portfolio Manager"] == runner.DONE


class _Blocked:
    """A graph that waits until released."""

    release = threading.Event()

    def __init__(self, **kwargs):
        pass

    def run_settings(self):
        return {}

    def propagate(self, *args, **kwargs):
        assert self.release.wait(30)
        return {}, "Hold"


def test_a_second_run_cannot_start_while_one_is_active(monkeypatch):
    monkeypatch.setattr(runner, "TradingAgentsGraph", _Blocked)
    _Blocked.release.clear()
    first = runner.start(request())
    try:
        assert runner.active_run() is first
        with pytest.raises(runner.RunActiveError):
            runner.start(request())
    finally:
        _Blocked.release.set()
    finish(first)

    assert runner.active_run() is None
    assert finish(runner.start(request())).rating == "Hold"


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_worker_that_dies_without_an_exception_is_not_active_forever(monkeypatch):
    class Exits(_Blocked):
        def propagate(self, *args, **kwargs):
            sys.exit(1)

    monkeypatch.setattr(runner, "TradingAgentsGraph", Exits)

    assert "without a result" in finish(runner.start(request())).error


def test_the_models_are_the_ones_the_endpoint_returns(monkeypatch):
    seen = {}

    class Client:
        def __init__(self, **kwargs):
            self.models = self

        def list(self, **kwargs):
            seen.update(kwargs)
            return iter([type("M", (), {"id": i})() for i in ("claude-b", "claude-a")])

    monkeypatch.setattr(models.anthropic, "Anthropic", Client)

    assert models.available_models() == (["claude-b", "claude-a"], None)


@pytest.mark.parametrize("answer", [OSError("offline"), []], ids=["fails", "is-empty"])
def test_the_two_configured_models_are_offered_when_the_listing(monkeypatch, answer):
    class Client:
        def __init__(self, **kwargs):
            self.models = self

        def list(self, **kwargs):
            if isinstance(answer, Exception):
                raise answer
            return iter(answer)

    monkeypatch.setattr(models.anthropic, "Anthropic", Client)

    offered, note = models.available_models()

    assert offered == [STOCKAI_CONFIG["deep_think_llm"], STOCKAI_CONFIG["quick_think_llm"]]
    assert "stockai_config.py" in note


@pytest.mark.parametrize("offered, expected", [
    (["claude-x", "claude-haiku-5-5"], 1),
    (["claude-x", "claude-haiku-5-5-20261001"], 1),      # listed under its dated name
    (["claude-x", "claude-haiku-5-5-mini"], None),       # another model
])
def test_the_configured_model_is_found_in_the_list(offered, expected):
    assert models.index_of("claude-haiku-5-5", offered) == expected


def test_a_portfolio_file_is_read_by_the_packages_loader():
    book = runner.read_portfolio("book.json", b'{"cash": 5, "positions": [{"ticker": "NVDA", "quantity": 2}]}')

    assert book.position_in("NVDA").quantity == 2
    with pytest.raises(ValueError, match="book.json"):
        runner.read_portfolio("book.json", b"not json")
