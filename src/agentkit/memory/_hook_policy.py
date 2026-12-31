"""Hook loop guards and git worktree root lookup."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentkit.memory import ORGANIZER_ENV_VAR
from agentkit.memory._prompts import ORGANIZER_PROMPT_PREFIX


def safe_realpath(raw: str, *, base_dir: Path | None = None) -> Path | None:
    """Expand and resolve a user-supplied path fail-safely, returning `None` on error."""
    try:
        expanded = Path(raw).expanduser()
        target = (
            base_dir / expanded
            if base_dir is not None and not expanded.is_absolute()
            else expanded
        )
        return Path(os.path.realpath(target))
    except (OSError, RuntimeError, ValueError):
        return None


def worktree_root(raw_cwd: str) -> Path | None:
    """Return the nearest folder from `raw_cwd` upwards that holds `.git`."""
    cwd = safe_realpath(raw_cwd) if raw_cwd else None
    if cwd is None:
        return None
    try:
        return next((p for p in (cwd, *cwd.parents) if (p / ".git").exists()), None)
    except OSError:
        return None


_FALSY_ORGANIZER_ENV = frozenset({"", "0", "false", "no", "off"})


def is_organizer_env() -> bool:
    """Return True when `AGENTKIT_MEMORY_ORGANIZER` is enabled (not empty, 0, false, no, or off)."""
    raw = os.environ.get(ORGANIZER_ENV_VAR, "").strip().lower()
    return raw not in _FALSY_ORGANIZER_ENV


def is_organizer_payload(payload: Mapping[str, Any]) -> bool:
    """Detect automated or background memory runs so lifecycle hooks never self-trigger."""
    if payload.get("automated") is True or is_organizer_env():
        return True
    raw_prompt = payload.get("prompt")
    return isinstance(raw_prompt, str) and raw_prompt.lstrip().startswith(
        ORGANIZER_PROMPT_PREFIX
    )


def git_worktree_main_root(path: Path) -> Path | None:
    """Resolve a linked git worktree path to its main repo root without spawning git."""
    try:
        for current in (path, *path.parents):
            dot_git = current / ".git"
            if dot_git.is_dir():
                return None
            if not dot_git.is_file():
                continue
            with dot_git.open("r", encoding="utf-8") as fh:
                first_line = fh.read(4096).splitlines()[0].strip()
            if not first_line.startswith("gitdir:"):
                return None
            raw_gitdir = first_line[len("gitdir:") :].strip()
            if not raw_gitdir:
                return None
            gitdir = safe_realpath(raw_gitdir, base_dir=current)
            if gitdir is None:
                return None
            commondir_file = gitdir / "commondir"
            if not commondir_file.is_file():
                return None
            with commondir_file.open("r", encoding="utf-8") as fh:
                raw_common = fh.read(4096).splitlines()[0].strip()
            if not raw_common:
                return None
            commondir = safe_realpath(raw_common, base_dir=gitdir)
            if commondir is None or not commondir.is_dir():
                return None
            return commondir.parent if commondir.name == ".git" else commondir
    except (OSError, IndexError, UnicodeDecodeError, ValueError):
        return None
    return None
