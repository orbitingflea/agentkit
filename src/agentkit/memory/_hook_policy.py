"""Hook loop guards, git worktree root lookup, and live-memory write-guard policy."""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import ORGANIZER_ENV_VAR, HostPaths
from agentkit.memory._prompts import ORGANIZER_PROMPT_PREFIX

_HEREDOC_RE = re.compile(r"(?m)((?<!<)<<-? *(['\"]?)([\w-]+)\2.*)\n[\s\S]*?\n\t*\3\r?$")
_QUOTE_RE = re.compile(r"(?m)'[^']*'|\"(?:\\.|[^\"\\])*\"|(?:^|[ \t])#[^\n]*")
_REDIR_RE = re.compile(
    r"\d*(?:>>|>\||&>>?|<>|(?<![<>])>(?![&|]))\s*(\S+)|\d*(?:[<>]&[\d-]+|<{1,3}-?\s*\S+)"
)
_WRITE_CMDS = frozenset({"tee", "rm", "mv", "unlink", "shred", "rmdir"})
_DEST_CMDS = frozenset({"cp", "ln", "install", "mkdir", "touch", "truncate"})


def _write_deny_reason(session: object) -> str:
    if isinstance(session, str) and session.strip():
        quoted = shlex.quote(session)
        nudge_target = (
            f"--session={quoted}" if session.startswith("-") else f"--session {quoted}"
        )
    else:
        nudge_target = "--transcript <path>"
    return (
        "Memory items are read-only; do not write directly to live memory stores. "
        f'Use `agentkit memory nudge {nudge_target} --reason "..."` instead.'
    )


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


def _protected_roots(host_paths: HostPaths) -> tuple[Path, ...]:
    raw_roots = (host_paths.layout.synced, host_paths.layout.local)
    real = (safe_realpath(str(p)) for p in raw_roots if p is not None)
    return tuple(dict.fromkeys(r for r in real if r is not None))


def _has_protected_path(
    raw_paths: Sequence[str], cwd_path: Path | None, roots: Sequence[Path]
) -> bool:
    for raw_target in raw_paths:
        if raw_target.strip():
            target = safe_realpath(raw_target.strip(), base_dir=cwd_path)
            if target is not None and any(
                target == r or target.is_relative_to(r) for r in roots
            ):
                return True
    return False


def _is_protected_shell_write(
    cmd: str, cwd_path: Path | None, roots: Sequence[Path]
) -> bool:
    cleaned = _QUOTE_RE.sub("\x00", _HEREDOC_RE.sub(r"\1", cmd))
    for seg in re.split(r"[;\n]+|&&|\|\||\|&|(?<!>)\||(?<![<>])&(?![>&])", cleaned):
        targets = [t for t in _REDIR_RE.findall(seg) if t and not t.startswith("$")]
        parts = _REDIR_RE.sub(" ", seg).split()
        head = Path(parts[0]).name if parts else ""
        args = [p for p in parts[1:] if not p.startswith(("-", "$"))]
        if head in _WRITE_CMDS:
            targets += args
        elif head in _DEST_CMDS or (head in {"sed", "perl"} and " -i" in seg):
            targets += args[-1:]
        if _has_protected_path(targets, cwd_path, roots):
            return True
    return False


def _blocked_write_reason(
    raw_paths: Sequence[str],
    cmd: object,
    cwd: object,
    session: object,
    host_paths: HostPaths,
) -> str | None:
    roots = _protected_roots(host_paths)
    if not roots:
        return None
    cwd_path = safe_realpath(cwd) if isinstance(cwd, str) and cwd.strip() else None
    if _has_protected_path(raw_paths, cwd_path, roots) or (
        isinstance(cmd, str) and _is_protected_shell_write(cmd, cwd_path, roots)
    ):
        return _write_deny_reason(session)
    return None
