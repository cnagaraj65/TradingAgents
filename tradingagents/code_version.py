"""Which commit the running code is from."""

import subprocess
from pathlib import Path


def code_commit(package: Path) -> str | None:
    """The git commit ``package`` is at, saying so when files differ from it; None when that is not known.

    A package installed inside another project's folder is not a file of that
    project's repository, whose commit says nothing about it.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=package, capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    try:
        git("ls-files", "--error-unmatch", "__init__.py")
        commit = git("rev-parse", "HEAD")
        changed = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit} with uncommitted changes" if changed else commit


# Read once, when the code is loaded: an app left open keeps running that code after a later commit.
COMMIT = code_commit(Path(__file__).parent)
