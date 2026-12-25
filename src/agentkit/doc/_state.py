"""Persistent checkpoint and folder-visit state stored in state.json."""

from __future__ import annotations

import datetime
import fcntl
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, TypeVar

from agentkit.doc._types import DocState, RepoState, StateError, ValidationError

STATE_VERSION = 1
STATE_FILENAME = "state.json"
LOCK_FILENAME = ".state.lock"

_T = TypeVar("_T")


def utc_now_rfc3339() -> str:
    """Return the current UTC timestamp in second-precision RFC 3339 format."""
    return (
        datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def parse_iso_epoch(raw: object) -> float | None:
    """Parse an ISO 8601 timestamp into UTC epoch seconds, or return None."""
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
    if not isinstance(raw, str) or "\0" in raw:
        raise ValidationError(f"invalid folder path: {raw!r}")
    if "\\" in raw:
        raise ValidationError(f"folder path must use '/' separators: {raw!r}")
    trimmed = raw.strip()
    if not trimmed:
        raise ValidationError("folder path must not be empty")
    if trimmed.startswith("/"):
        raise ValidationError(
            f"folder path must be relative to repository root: {raw!r}"
        )
    parts: list[str] = []
    for part in PurePosixPath(trimmed).parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise ValidationError(f"folder path must not traverse upward: {raw!r}")
        parts.append(part)
    return "/".join(parts) if parts else "."


def _parse_state_payload(raw: Any, path: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        raise StateError(f"{path}: expected a JSON object")
    version = raw.get("version", STATE_VERSION)
    if version != STATE_VERSION or isinstance(version, bool):
        raise StateError(f"{path}: unsupported state version {version!r}")
    repos_raw = raw.get("repos", {})
    if not isinstance(repos_raw, dict):
        raise StateError(f"{path}: 'repos' must be an object")
    parsed: dict[str, dict[str, Any]] = {}
    for repo_name, entry in repos_raw.items():
        if not isinstance(repo_name, str) or not isinstance(entry, dict):
            raise StateError(f"{path}: invalid repo state for {repo_name!r}")
        checkpoint = entry.get("checkpoint")
        if checkpoint is not None and (
            not isinstance(checkpoint, str) or not checkpoint.strip()
        ):
            raise StateError(f"{path}: invalid checkpoint for {repo_name!r}")
        visits_raw = entry.get("folder_visits", {})
        if not isinstance(visits_raw, dict):
            raise StateError(f"{path}: invalid folder_visits for {repo_name!r}")
        visits: dict[str, str] = {}
        for folder, stamp in visits_raw.items():
            if not isinstance(folder, str) or not isinstance(stamp, str):
                raise StateError(
                    f"{path}: invalid folder_visits entry in {repo_name!r}"
                )
            visits[normalize_folder(folder)] = stamp
        parsed[repo_name] = {
            "checkpoint": checkpoint.strip() if isinstance(checkpoint, str) else None,
            "folder_visits": visits,
        }
    return parsed


def _read_raw_state(state_path: Path) -> dict[str, dict[str, Any]]:
    if not state_path.exists():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise StateError(f"cannot read state file {state_path}: {exc}") from exc
    return _parse_state_payload(raw, state_path)


def _freeze_state(raw_repos: dict[str, dict[str, Any]]) -> DocState:
    frozen: dict[str, RepoState] = {}
    for name in sorted(raw_repos.keys()):
        entry = raw_repos[name]
        visits = {k: entry["folder_visits"][k] for k in sorted(entry["folder_visits"])}
        frozen[name] = RepoState(
            checkpoint=entry["checkpoint"],
            folder_visits=MappingProxyType(visits),
        )
    return DocState(repos=MappingProxyType(frozen))


def load_state(state_dir: Path) -> DocState:
    """Read state.json without creating files when absent."""
    return _freeze_state(_read_raw_state(state_dir / STATE_FILENAME))


def _write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".state-", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise StateError(f"cannot write state file {path}: {exc}") from exc


def _mutate_state(
    state_dir: Path, mutator: Callable[[dict[str, dict[str, Any]]], _T]
) -> _T:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StateError(f"cannot create state directory {state_dir}: {exc}") from exc
    lock_path = state_dir / LOCK_FILENAME
    state_path = state_dir / STATE_FILENAME
    try:
        lock_file = lock_path.open("a+", encoding="utf-8")
    except OSError as exc:
        raise StateError(f"cannot open state lock {lock_path}: {exc}") from exc
    with lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            repos = _read_raw_state(state_path)
            result = mutator(repos)
            _write_atomic_json(state_path, {"version": STATE_VERSION, "repos": repos})
            return result
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def set_checkpoint(state_dir: Path, repo_name: str, commit_sha: str) -> str:
    """Record a git checkpoint SHA for one repository."""
    sha = commit_sha.strip()
    if not sha:
        raise ValidationError("checkpoint commit SHA must not be empty")

    def _update(repos: dict[str, dict[str, Any]]) -> str:
        entry = repos.setdefault(repo_name, {"checkpoint": None, "folder_visits": {}})
        entry["checkpoint"] = sha
        return sha

    return _mutate_state(state_dir, _update)


def record_folder_visit(
    state_dir: Path,
    repo_name: str,
    folder: str,
    *,
    visited_at: str | None = None,
) -> tuple[str, str]:
    """Record a UTC visit timestamp for one normalized folder and return (folder, timestamp)."""
    normalized = normalize_folder(folder)
    stamp = visited_at if visited_at is not None else utc_now_rfc3339()

    def _update(repos: dict[str, dict[str, Any]]) -> tuple[str, str]:
        entry = repos.setdefault(repo_name, {"checkpoint": None, "folder_visits": {}})
        entry["folder_visits"][normalized] = stamp
        return normalized, stamp

    return _mutate_state(state_dir, _update)
