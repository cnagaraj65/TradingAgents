"""The fingerprint that decides whether two dates were logged by the same system."""

from __future__ import annotations

import pytest

from stockai_eval import version
from stockai_eval.version import NotFrozen, describe_version

pytestmark = pytest.mark.unit
CONFIG = {"deep_think_llm": "a", "quick_think_llm": "b", "results_dir": "x", "verdict": {"max_stop_pct": 8.0}}


@pytest.fixture
def git(monkeypatch):
    answers = {"status": "", "ls-tree": "tree 1", "rev-parse": "abc\n", "log": "def\n"}
    monkeypatch.setattr(version, "_git", lambda *args: answers[args[0]])
    return answers


def test_only_what_decides_changes_the_fingerprint(git, monkeypatch):
    first = describe_version(CONFIG)["fingerprint"]
    git["rev-parse"] = "a later commit that changed only the report"
    assert describe_version({**CONFIG, "results_dir": "elsewhere"})["fingerprint"] == first
    assert describe_version({**CONFIG, "deep_think_llm": "c"})["fingerprint"] != first
    assert describe_version({**CONFIG, "verdict": {"max_stop_pct": 9.0}})["fingerprint"] != first
    git["ls-tree"] = "tree 2"
    assert describe_version(CONFIG)["fingerprint"] != first
    git["ls-tree"] = "tree 1"
    monkeypatch.setattr(version, "version", lambda name: "99")
    assert describe_version(CONFIG)["fingerprint"] != first


def test_uncommitted_code_is_not_a_version(git):
    git["status"] = " M tradingagents/agents/verdict.py"
    with pytest.raises(NotFrozen, match="verdict.py"):
        describe_version(CONFIG)


def test_every_named_file_exists():
    assert all((version.PROJECT / path).exists() for path in version._DECIDES)
