"""Persistent checkpoint and folder-visit state stored in state.json."""

from __future__ import annotations

import datetime
import fcntl
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, TypeVar

from agentkit.doc._config import DocError

STATE_VERSION = 1
STATE_FILENAME = "state.json"
_LOCK_FILENAME = ".state.lock"
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class RepoState:
    """Persisted checkpoint SHA and folder visit timestamps for one repository."""

    checkpoint: str | None = None
    folder_visits: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True, slots=True)
class DocState:
    """Persisted state across all managed repositories."""

    repos: Mapping[str, RepoState] = field(default_factory=lambda: MappingProxyType({}))


def utc_now_rfc3339() -> str:
    """Return the current UTC timestamp in second-precision RFC 3339 format."""
    return (
        datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def parse_iso_epoch(raw: object) -> float | None:
    """Parse an ISO 8601 timestamp into UTC epoch seconds, or None."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    return dt.timestamp()


def normalize_folder(raw: str) -> str:
    """Normalize a repository-relative folder path to canonical POSIX form ('.' for root)."""
    if not isinstance(raw, str) or "\0" in raw or "\\" in raw:
        raise DocError(f"invalid folder path: {raw!r}")
    trimmed = raw.strip()
    if not trimmed or trimmed.startswith("/"):
        raise DocError(f"folder path must be relative and non-empty: {raw!r}")
    parts: list[str] = []
    for part in PurePosixPath(trimmed).parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise DocError(f"folder path must not traverse upward: {raw!r}")
        parts.append(part)
    return "/".join(parts) if parts else "."


def _read_raw(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise DocError(f"cannot read state file {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("version", STATE_VERSION) != STATE_VERSION:
        raise DocError(f"{path}: invalid state format")
    repos_raw = raw.get("repos", {})
    if not isinstance(repos_raw, dict):
        raise DocError(f"{path}: 'repos' must be an object")
    out: dict[str, dict[str, Any]] = {}
    for name, entry in repos_raw.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise DocError(f"{path}: invalid repo state for {name!r}")
        ckpt = entry.get("checkpoint")
        if ckpt is not None and (not isinstance(ckpt, str) or not ckpt.strip()):
            raise DocError(f"{path}: invalid checkpoint for {name!r}")
        visits_raw = entry.get("folder_visits", {})
        if not isinstance(visits_raw, dict) or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in visits_raw.items()
        ):
            raise DocError(f"{path}: invalid folder_visits for {name!r}")
        out[name] = {
            "checkpoint": ckpt.strip() if isinstance(ckpt, str) else None,
            "folder_visits": {normalize_folder(k): v for k, v in visits_raw.items()},
        }
    return out


def load_state(state_dir: Path) -> DocState:
    """Read state.json without creating files when absent."""
    raw = _read_raw(state_dir / STATE_FILENAME)
    return DocState(
        repos=MappingProxyType(
            {
                name: RepoState(
                    checkpoint=entry["checkpoint"],
                    folder_visits=MappingProxyType(
                        dict(sorted(entry["folder_visits"].items()))
                    ),
                )
                for name, entry in sorted(raw.items())
            }
        )
    )


def _mutate(state_dir: Path, fn: Callable[[dict[str, dict[str, Any]]], _T]) -> _T:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        lock_file = (state_dir / _LOCK_FILENAME).open("a+", encoding="utf-8")
    except OSError as exc:
        raise DocError(f"cannot access state directory {state_dir}: {exc}") from exc
    state_path = state_dir / STATE_FILENAME
    with lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            repos = _read_raw(state_path)
            result = fn(repos)
            payload = (
                json.dumps(
                    {"version": STATE_VERSION, "repos": repos}, indent=2, sort_keys=True
                )
                + "\n"
            )
            tmp_path: Path | None = None
            try:
                fd, tmp = tempfile.mkstemp(
                    prefix=".state-", suffix=".tmp", dir=str(state_dir)
                )
                tmp_path = Path(tmp)
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, state_path)
            except OSError as exc:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                raise DocError(f"cannot write state file {state_path}: {exc}") from exc
            return result
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def set_checkpoints(state_dir: Path, updates: Mapping[str, str]) -> dict[str, str]:
    """Record git checkpoint SHAs for one or more repositories atomically."""
    cleaned: dict[str, str] = {}
    for repo_name, commit_sha in updates.items():
        sha = commit_sha.strip()
        if not sha:
            raise DocError("checkpoint commit SHA must not be empty")
        cleaned[repo_name] = sha

    def _update(repos: dict[str, dict[str, Any]]) -> dict[str, str]:
        for repo_name, sha in cleaned.items():
            entry = repos.setdefault(
                repo_name, {"checkpoint": None, "folder_visits": {}}
            )
            entry["checkpoint"] = sha
        return cleaned

    return _mutate(state_dir, _update)


def set_checkpoint(state_dir: Path, repo_name: str, commit_sha: str) -> str:
    """Record a git checkpoint SHA for one repository."""
    return set_checkpoints(state_dir, {repo_name: commit_sha})[repo_name]


def record_folder_visit(
    state_dir: Path, repo_name: str, folder: str, *, visited_at: str | None = None
) -> tuple[str, str]:
    """Record a UTC visit timestamp for one normalized folder."""
    normalized = normalize_folder(folder)
    stamp = visited_at if visited_at is not None else utc_now_rfc3339()

    def _update(repos: dict[str, dict[str, Any]]) -> tuple[str, str]:
        entry = repos.setdefault(repo_name, {"checkpoint": None, "folder_visits": {}})
        entry["folder_visits"][normalized] = stamp
        return normalized, stamp

    return _mutate(state_dir, _update)
