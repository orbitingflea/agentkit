"""Configuration types and TOML loader for agentkit doc."""

from __future__ import annotations

import math
import os
import re
import tomllib
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeGuard

from agentkit.agent import BUILT_IN_RUNNERS, RunnerKind

ENV_CONFIG = "AGENTKIT_DOC_CONFIG"
ENV_STATE_DIR = "AGENTKIT_DOC_STATE_DIR"
DEFAULT_PATROL_EFFORT = "high"
DEFAULT_PATROL_TIMEOUT_SECONDS = 1800.0
DEFAULT_BRANCH = "main"
DEFAULT_MAX_PAGE_BYTES = 10_240
DEFAULT_MAX_INDEX_BYTES = 10_240
_MAX_CONFIG_BYTES = 1_048_576
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_TOP_KEYS = frozenset({"repos", "patrol"})
_REPO_KEYS = frozenset(
    {
        "path",
        "subdir",
        "ignore",
        "remote",
        "branch",
        "max_page_bytes",
        "max_index_bytes",
        "links",
        "code_roots",
        "transcript_roots",
        "transcript_archives",
    }
)
_PATROL_KEYS = frozenset({"runner", "model", "effort", "timeout_seconds"})
_PATROL_RUNNERS = BUILT_IN_RUNNERS - {"codex"}


class DocError(Exception):
    """Base error for agentkit doc operations."""


class ConfigError(DocError):
    """Raised when configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class RepoConfig:
    """Configuration for one standalone OKF documentation repository."""

    name: str
    path: Path
    subdir: str = "."
    ignore: tuple[str, ...] = ()
    code_roots: tuple[Path, ...] = ()
    transcript_roots: tuple[Path, ...] = ()
    transcript_archives: tuple[Path, ...] = ()
    remote: str | None = None
    branch: str = DEFAULT_BRANCH
    max_page_bytes: int = DEFAULT_MAX_PAGE_BYTES
    max_index_bytes: int = DEFAULT_MAX_INDEX_BYTES
    links: tuple[tuple[Path, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PatrolConfig:
    """Runner settings for incremental and folder-refresh patrols."""

    runner: RunnerKind
    model: str
    effort: str = DEFAULT_PATROL_EFFORT
    timeout_seconds: float = DEFAULT_PATROL_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not _is_runner(self.runner):
            raise ConfigError(_patrol_runner_error(self.runner))


@dataclass(frozen=True, slots=True)
class DocConfig:
    """Loaded agentkit-doc configuration."""

    repos: Mapping[str, RepoConfig]
    patrol: PatrolConfig | None = None
    config_path: Path | None = None


def _is_runner(value: str) -> TypeGuard[RunnerKind]:
    return value in _PATROL_RUNNERS


def _patrol_runner_error(runner: str) -> str:
    allowed = sorted(_PATROL_RUNNERS)
    if runner == "codex":
        return (
            f"patrol.runner must be one of {allowed} "
            "('codex' runs in a workspace-write sandbox that blocks git commits and state writes)"
        )
    return f"patrol.runner must be one of {allowed}"


def default_config_path() -> Path:
    """Return the default path to agentkit-doc config.toml."""
    if override := os.environ.get(ENV_CONFIG, "").strip():
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "agentkit-doc" / "config.toml"


def default_state_dir() -> Path:
    """Return the default state directory for agentkit-doc."""
    if override := os.environ.get(ENV_STATE_DIR, "").strip():
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return base / "agentkit-doc"


def _table(
    raw: Any, section: str, allowed: frozenset[str] | None = None
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{section}] must be a TOML table")
    if allowed is not None and (extra := sorted(set(raw) - allowed)):
        raise ConfigError(f"unknown key(s) in [{section}]: {', '.join(extra)}")
    return raw


def _req_str(table: dict[str, Any], key: str, section: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{section}.{key} must be a non-empty string")
    return value.strip()


def _resolve_path(raw: Any, base_dir: Path, field: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"{field} must be a non-empty path string")
    expanded = Path(raw.strip()).expanduser()
    return expanded if expanded.is_absolute() else (base_dir / expanded).resolve()


def _resolve_paths(raw: Any, base_dir: Path, field: str) -> tuple[Path, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError(f"{field} must be a list of path strings")
    return tuple(_resolve_path(v, base_dir, f"{field}[{i}]") for i, v in enumerate(raw))


def _parse_ignore(raw: Any, field: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(
        isinstance(pattern, str) and pattern.strip() for pattern in raw
    ):
        raise ConfigError(f"{field} must be a list of non-empty glob strings")
    return tuple(raw)


def _parse_remote(entry: dict[str, Any], section: str) -> str | None:
    if "remote" not in entry:
        return None
    remote = _req_str(entry, "remote", section)
    try:
        parts = urllib.parse.urlsplit(remote)
    except ValueError as exc:
        raise ConfigError(f"{section}.remote is not a valid URL: {exc}") from exc
    if parts.password or (parts.scheme in ("http", "https") and parts.username):
        raise ConfigError(
            f"{section}.remote must not contain credentials; use a Git credential helper"
        )
    if "subdir" in entry:
        raise ConfigError(
            f"{section}: remote syncs the whole repository, so it cannot be used with subdir"
        )
    return remote


def _parse_limit(entry: dict[str, Any], key: str, default: int, section: str) -> int:
    value = entry.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{section}.{key} must be a positive integer")
    return value


def _parse_links(
    raw: Any, base_dir: Path, section: str
) -> tuple[tuple[Path, str], ...]:
    table = _table(raw, section)
    return tuple(
        (
            _resolve_path(str(Path(link).parent), base_dir, section) / Path(link).name,
            _req_str(table, link, section),
        )
        for link in sorted(table)
    )


def _parse_patrol(raw: Any) -> PatrolConfig:
    tbl = _table(raw, "patrol", _PATROL_KEYS)
    runner = _req_str(tbl, "runner", "patrol")
    if not _is_runner(runner):
        raise ConfigError(_patrol_runner_error(runner))
    model = _req_str(tbl, "model", "patrol")
    effort = (
        _req_str(tbl, "effort", "patrol") if "effort" in tbl else DEFAULT_PATROL_EFFORT
    )
    timeout = tbl.get("timeout_seconds", DEFAULT_PATROL_TIMEOUT_SECONDS)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) <= 0.0
    ):
        raise ConfigError("patrol.timeout_seconds must be a positive finite number")
    return PatrolConfig(
        runner=runner, model=model, effort=effort, timeout_seconds=float(timeout)
    )


def load_config(path: Path | None = None) -> DocConfig:
    """Load and validate an agentkit-doc config.toml file."""
    cfg_path = path.expanduser() if path is not None else default_config_path()
    if not cfg_path.is_file():
        raise ConfigError(f"config file not found: {cfg_path}")
    try:
        raw_bytes = cfg_path.read_bytes()
        if len(raw_bytes) > _MAX_CONFIG_BYTES:
            raise ConfigError(f"config file exceeds {_MAX_CONFIG_BYTES} bytes")
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot load config {cfg_path}: {exc}") from exc

    if extra := sorted(set(parsed) - _TOP_KEYS):
        raise ConfigError(f"unknown top-level key(s): {', '.join(extra)}")
    base_dir = cfg_path.resolve().parent
    repos: dict[str, RepoConfig] = {}
    for name in sorted(_table(parsed.get("repos", {}), "repos")):
        if not _NAME_RE.match(name):
            raise ConfigError(f"invalid repository name: {name!r}")
        entry = _table(parsed["repos"][name], f"repos.{name}", _REPO_KEYS)
        if "path" not in entry:
            raise ConfigError(f"repos.{name}.path is required")
        repos[name] = RepoConfig(
            name=name,
            path=_resolve_path(entry["path"], base_dir, f"repos.{name}.path"),
            subdir=(
                _req_str(entry, "subdir", f"repos.{name}") if "subdir" in entry else "."
            ),
            ignore=_parse_ignore(entry.get("ignore", []), f"repos.{name}.ignore"),
            code_roots=_resolve_paths(
                entry.get("code_roots"), base_dir, f"repos.{name}.code_roots"
            ),
            transcript_roots=_resolve_paths(
                entry.get("transcript_roots"),
                base_dir,
                f"repos.{name}.transcript_roots",
            ),
            transcript_archives=_resolve_paths(
                entry.get("transcript_archives"),
                base_dir,
                f"repos.{name}.transcript_archives",
            ),
            remote=_parse_remote(entry, f"repos.{name}"),
            branch=(
                _req_str(entry, "branch", f"repos.{name}")
                if "branch" in entry
                else DEFAULT_BRANCH
            ),
            max_page_bytes=_parse_limit(
                entry, "max_page_bytes", DEFAULT_MAX_PAGE_BYTES, f"repos.{name}"
            ),
            max_index_bytes=_parse_limit(
                entry, "max_index_bytes", DEFAULT_MAX_INDEX_BYTES, f"repos.{name}"
            ),
            links=_parse_links(entry.get("links", {}), base_dir, f"repos.{name}.links"),
        )
    patrol = _parse_patrol(parsed["patrol"]) if "patrol" in parsed else None
    return DocConfig(
        repos=MappingProxyType(repos), patrol=patrol, config_path=cfg_path.resolve()
    )


def select_repos(config: DocConfig, repo_name: str | None = None) -> list[RepoConfig]:
    """Return the selected repository or all configured repositories in sorted order."""
    if repo_name is None:
        return list(config.repos.values())
    if repo_name not in config.repos:
        raise ConfigError(f"unknown repository: {repo_name!r}")
    return [config.repos[repo_name]]


def resolve_single_repo(
    config: DocConfig, repo_name: str | None, *, context: str
) -> RepoConfig:
    """Resolve one target repository, requiring --repo when multiple repos exist."""
    if repo_name is not None:
        return select_repos(config, repo_name)[0]
    if len(config.repos) == 1:
        return next(iter(config.repos.values()))
    if not config.repos:
        raise ConfigError("no repositories configured")
    raise ConfigError(
        f"--repo is required for {context} when multiple repositories are configured"
    )
