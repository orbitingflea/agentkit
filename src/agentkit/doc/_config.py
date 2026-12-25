"""Load and validate ~/.config/agentkit-doc/config.toml."""

from __future__ import annotations

import math
import os
import re
import tomllib
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeGuard

from agentkit.agent import BUILT_IN_RUNNERS, RunnerKind
from agentkit.doc._types import (
    DEFAULT_PATROL_EFFORT,
    DEFAULT_PATROL_TIMEOUT_SECONDS,
    ENV_CONFIG,
    ENV_STATE_DIR,
    ConfigError,
    DocConfig,
    PatrolConfig,
    RepoConfig,
)

MAX_CONFIG_BYTES = 1_048_576
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_TOP_KEYS = frozenset({"repos", "patrol"})
_REPO_KEYS = frozenset(
    {"path", "code_roots", "transcript_roots", "transcript_archives"}
)
_PATROL_KEYS = frozenset({"runner", "model", "effort", "timeout_seconds"})


def _is_runner_kind(value: str) -> TypeGuard[RunnerKind]:
    return value in BUILT_IN_RUNNERS


def default_config_path() -> Path:
    """Return the default path to agentkit-doc config.toml."""
    override = os.environ.get(ENV_CONFIG, "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "agentkit-doc" / "config.toml"


def default_state_dir() -> Path:
    """Return the default state directory for agentkit-doc."""
    override = os.environ.get(ENV_STATE_DIR, "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return base / "agentkit-doc"


def _read_table(
    raw: Any, section: str, allowed: frozenset[str] | None = None
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{section}] must be a TOML table")
    if allowed is not None:
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise ConfigError(f"unknown key(s) in [{section}]: {', '.join(extra)}")
    return raw


def _require_str(table: dict[str, Any], key: str, section: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{section}.{key} must be a non-empty string")
    return value.strip()


def _resolve_path(raw: Any, base_dir: Path, field: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"{field} must be a non-empty path string")
    try:
        expanded = Path(raw.strip()).expanduser()
    except RuntimeError as exc:
        raise ConfigError(f"invalid path in {field}: {exc}") from exc
    if expanded.is_absolute():
        return expanded
    return (base_dir / expanded).resolve()


def _resolve_path_list(raw: Any, base_dir: Path, field: str) -> tuple[Path, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError(f"{field} must be a list of path strings")
    return tuple(
        _resolve_path(item, base_dir, f"{field}[{idx}]") for idx, item in enumerate(raw)
    )


def _parse_pos_float(raw: Any, field: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ConfigError(f"{field} must be a positive finite number")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ConfigError(f"{field} must be a positive finite number")
    return value


def _parse_patrol(raw: Any) -> PatrolConfig:
    table = _read_table(raw, "patrol", _PATROL_KEYS)
    runner = _require_str(table, "runner", "patrol")
    if not _is_runner_kind(runner):
        supported = ", ".join(sorted(BUILT_IN_RUNNERS))
        raise ConfigError(f"patrol.runner must be one of {supported}; got {runner!r}")
    model = _require_str(table, "model", "patrol")
    effort = (
        _require_str(table, "effort", "patrol")
        if "effort" in table
        else DEFAULT_PATROL_EFFORT
    )
    timeout_seconds = (
        _parse_pos_float(table["timeout_seconds"], "patrol.timeout_seconds")
        if "timeout_seconds" in table
        else DEFAULT_PATROL_TIMEOUT_SECONDS
    )
    return PatrolConfig(
        runner=runner,
        model=model,
        effort=effort,
        timeout_seconds=timeout_seconds,
    )


def load_config(path: Path | None = None) -> DocConfig:
    """Load and validate an agentkit-doc TOML configuration file."""
    cfg_path = path.expanduser() if path is not None else default_config_path()
    if not cfg_path.is_file():
        raise ConfigError(f"config file not found: {cfg_path}")
    try:
        raw_bytes = cfg_path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read config {cfg_path}: {exc}") from exc
    if len(raw_bytes) > MAX_CONFIG_BYTES:
        raise ConfigError(f"config file exceeds {MAX_CONFIG_BYTES} bytes: {cfg_path}")
    try:
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"invalid TOML in {cfg_path}: {exc}") from exc

    extra = sorted(set(parsed.keys()) - _TOP_KEYS)
    if extra:
        raise ConfigError(f"unknown top-level key(s) in {cfg_path}: {', '.join(extra)}")

    base_dir = cfg_path.resolve().parent
    repos: dict[str, RepoConfig] = {}
    if "repos" in parsed:
        repos_table = _read_table(parsed["repos"], "repos")
        for name in sorted(repos_table.keys()):
            if not _NAME_RE.match(name):
                raise ConfigError(f"invalid repository name: {name!r}")
            entry = _read_table(repos_table[name], f"repos.{name}", _REPO_KEYS)
            if "path" not in entry:
                raise ConfigError(f"repos.{name}.path is required")
            repos[name] = RepoConfig(
                name=name,
                path=_resolve_path(entry["path"], base_dir, f"repos.{name}.path"),
                code_roots=_resolve_path_list(
                    entry.get("code_roots"), base_dir, f"repos.{name}.code_roots"
                ),
                transcript_roots=_resolve_path_list(
                    entry.get("transcript_roots"),
                    base_dir,
                    f"repos.{name}.transcript_roots",
                ),
                transcript_archives=_resolve_path_list(
                    entry.get("transcript_archives"),
                    base_dir,
                    f"repos.{name}.transcript_archives",
                ),
            )

    patrol = _parse_patrol(parsed["patrol"]) if "patrol" in parsed else None
    return DocConfig(
        repos=MappingProxyType(repos),
        patrol=patrol,
        config_path=cfg_path.resolve(),
    )


def select_repos(config: DocConfig, repo_name: str | None = None) -> list[RepoConfig]:
    """Return the selected repository or all configured repositories in sorted order."""
    if repo_name is not None:
        repo = config.repos.get(repo_name)
        if repo is None:
            raise ConfigError(f"unknown repository: {repo_name!r}")
        return [repo]
    return list(config.repos.values())


def resolve_single_repo(
    config: DocConfig, repo_name: str | None, *, context: str
) -> RepoConfig:
    """Resolve one target repository, requiring --repo when multiple repos exist."""
    if repo_name is not None:
        repo = config.repos.get(repo_name)
        if repo is None:
            raise ConfigError(f"unknown repository: {repo_name!r}")
        return repo
    if len(config.repos) == 1:
        return next(iter(config.repos.values()))
    if not config.repos:
        raise ConfigError("no repositories configured")
    raise ConfigError(
        f"--repo is required for {context} when multiple repositories are configured"
    )
