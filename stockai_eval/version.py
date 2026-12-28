"""What exactly was tested: a fingerprint of the code, the settings and the libraries that decide."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
# The report and the scorer only read what was logged, so they are not part of the tested version.
_DECIDES = ("tradingagents", "stockai_config.py", "stockai_eval/logger.py", "stockai_eval/settings.py",
            "stockai_eval/single_call.py", "stockai_eval/universe.py")
_LIBRARIES = ("anthropic", "langchain-anthropic", "langchain-core", "langgraph", "massive", "pandas", "stockstats",
              "yfinance")
_PATHS = ("results_dir", "data_cache_dir", "memory_log_path")


class NotFrozen(RuntimeError):
    """The code differs from its last commit, so nobody could say later what was tested."""


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT, capture_output=True, text=True, check=True).stdout


def describe_version(config: dict) -> dict:
    if changed := _git("status", "--porcelain", "--", *_DECIDES).strip():
        raise NotFrozen(f"uncommitted changes in the tested code:\n{changed}")
    settings = {k: v for k, v in config.items() if k not in _PATHS}
    parts = {
        "code": hashlib.sha256(_git("ls-tree", "-r", "HEAD", "--", *_DECIDES).encode()).hexdigest()[:16],
        "settings": hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16],
        "models": [config["deep_think_llm"], config["quick_think_llm"]],
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in _LIBRARIES},
    }
    fingerprint = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]
    return {"fingerprint": fingerprint, **parts, "commit": _git("rev-parse", "HEAD").strip(),
            "plan_commit": _git("log", "-1", "--format=%H", "--", "docs/evaluation_plan.md").strip()}
