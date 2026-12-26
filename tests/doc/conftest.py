"""Shared git helpers for agentkit doc tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from agentkit.doc._git import _GIT_ENV_STRIP, head_sha


def git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP}
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q")
    git(path, "config", "user.name", "Test")
    git(path, "config", "user.email", "test@example.com")


def commit(path: Path, rel: str, content: str, msg: str) -> str:
    target = path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    git(path, "add", rel)
    git(path, "commit", "-q", "-m", msg)
    sha = head_sha(path)
    assert sha is not None
    return sha
