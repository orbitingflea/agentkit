"""Configuration and query parsing for external transcript archive fallback (stdlib only)."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._limits import default_host_config_path

ARCHIVE_DIR_ENV = "AGENTKIT_TRANSCRIPT_ARCHIVE_DIR"
ARCHIVE_INDEX_ENV = "AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX"
ARCHIVE_CACHE_DIR_ENV = "AGENTKIT_TRANSCRIPT_ARCHIVE_CACHE_DIR"
ARCHIVE_CACHE_MAX_BYTES_ENV = "AGENTKIT_TRANSCRIPT_ARCHIVE_CACHE_MAX_BYTES"
_DEFAULT_CACHE_MAX_BYTES = 2 << 30

JSONL_SUFFIXES = (".jsonl", ".ndjson")
UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

_log = logging.getLogger("agentkit")


@dataclass(frozen=True, slots=True)
class ArchiveConfig:
    """Resolved external archive locations; both default to None (disabled)."""

    archive_dir: Path | None = None
    archive_index: Path | None = None
    pack_dir: Path | None = None
    cache_dir: Path | None = None
    cache_max_bytes: int = _DEFAULT_CACHE_MAX_BYTES

    def __post_init__(self) -> None:
        if type(self.cache_max_bytes) is not int or self.cache_max_bytes <= 0:
            raise ConfigError("transcriptArchive.cacheMaxBytes")
        if self.cache_dir is not None and (
            not self.cache_dir.is_absolute() or "\0" in str(self.cache_dir)
        ):
            raise ConfigError("transcriptArchive.cacheDir")

    @property
    def enabled(self) -> bool:
        return self.archive_dir is not None or self.archive_index is not None


@dataclass(frozen=True, slots=True)
class ArchiveMatch:
    """Resolved archived transcript file and optional view provider label."""

    path: Path
    provider: str | None = None
    read: Callable[[], bytes] | None = field(default=None, repr=False)

    def read_bytes(self) -> bytes:
        """Read transcript bytes from the match callback or regular file on disk."""
        if self.read is not None:
            return self.read()
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(self.path, flags)
        except OSError as exc:
            raise SessionViewError(
                f"could not open transcript {self.path}: {exc}"
            ) from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise SessionViewError(f"transcript is not a regular file: {self.path}")
            with open(fd, "rb", closefd=False) as fh:
                return fh.read()
        except SessionViewError:
            raise
        except OSError as exc:
            raise SessionViewError(
                f"could not read transcript {self.path}: {exc}"
            ) from exc
        finally:
            os.close(fd)


def _clean_explicit_path(value: Path | str, label: str) -> Path:
    raw = os.fspath(value)
    if not isinstance(raw, str) or "\0" in raw or not raw.strip():
        raise ConfigError(f"{label} must be a non-empty path without NUL")
    return Path(raw.strip()).expanduser()


def _clean_env_path(env: Mapping[str, str], key: str) -> Path | None:
    raw = env.get(key)
    if raw is None:
        return None
    if "\0" in raw:
        raise ConfigError(f"{key} must not contain NUL")
    trimmed = raw.strip()
    return Path(trimmed).expanduser() if trimmed else None


def _cache_limit(env: Mapping[str, str]) -> int | None:
    if ARCHIVE_CACHE_MAX_BYTES_ENV not in env:
        return None
    value = env[ARCHIVE_CACHE_MAX_BYTES_ENV].strip()
    if not re.fullmatch("[0-9]{1,19}", value) or int(value) == 0:
        raise ConfigError(ARCHIVE_CACHE_MAX_BYTES_ENV)
    return int(value)


def validate_archive_inputs(
    *,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Validate explicit archive arguments and env vars without reading host config."""
    if archive_dir is not None:
        _clean_explicit_path(archive_dir, "archive_dir")
    if archive_index is not None:
        _clean_explicit_path(archive_index, "archive_index")
    env_map = os.environ if env is None else env
    _clean_env_path(env_map, ARCHIVE_DIR_ENV)
    _clean_env_path(env_map, ARCHIVE_INDEX_ENV)
    _clean_env_path(env_map, ARCHIVE_CACHE_DIR_ENV)
    _cache_limit(env_map)


def _load_host_archive_config(path: Path | None) -> dict[str, object]:
    if path is None:
        return {}
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError) as exc:
        _log.warning("cannot read %s: %s", path, exc)
        return {}
    try:
        data: object = json.loads(raw_text)
    except (ValueError, RecursionError) as exc:
        _log.warning("invalid JSON in %s: %s", path, exc)
        return {}
    if not isinstance(data, dict):
        _log.warning("ignoring %s: root must be a JSON object", path)
        return {}
    raw_archive = data.get("transcriptArchive")
    if raw_archive is None:
        return {}
    if not isinstance(raw_archive, dict):
        _log.warning("ignoring transcriptArchive in %s: must be a JSON object", path)
        return {}
    return raw_archive


def resolve_archive_config(
    *,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    config_path: Path | None = None,
) -> ArchiveConfig:
    """Resolve archive root and index: explicit args > env vars > host config > unset."""
    env_map = os.environ if env is None else env
    explicit_dir = (
        _clean_explicit_path(archive_dir, "archive_dir")
        if archive_dir is not None
        else None
    )
    explicit_index = (
        _clean_explicit_path(archive_index, "archive_index")
        if archive_index is not None
        else None
    )
    if explicit_dir is not None and explicit_index is None:
        return ArchiveConfig(archive_dir=explicit_dir)
    root = explicit_dir or _clean_env_path(env_map, ARCHIVE_DIR_ENV)
    index = explicit_index or _clean_env_path(env_map, ARCHIVE_INDEX_ENV)
    if root is not None and index is None:
        return ArchiveConfig(archive_dir=root)
    path = default_host_config_path() if config_path is None else config_path
    raw_archive = _load_host_archive_config(path)

    def _field(name: str) -> Path | None:
        val = raw_archive.get(name)
        if val is None:
            return None
        if not isinstance(val, str):
            _log.warning(
                "ignoring transcriptArchive.%s in %s: must be a string", name, path
            )
            return None
        if "\0" in val:
            _log.warning(
                "ignoring transcriptArchive.%s in %s: must not contain NUL", name, path
            )
            return None
        trimmed = val.strip()
        return Path(trimmed).expanduser() if trimmed else None

    if ARCHIVE_CACHE_DIR_ENV in env_map:
        cache_dir = _clean_env_path(env_map, ARCHIVE_CACHE_DIR_ENV)
    else:
        cache_dir = _field("cacheDir")
        if raw_archive.get("cacheDir") is not None and cache_dir is None:
            raise ConfigError("transcriptArchive.cacheDir")
    limit = _cache_limit(env_map) or raw_archive.get(
        "cacheMaxBytes", _DEFAULT_CACHE_MAX_BYTES
    )
    if not isinstance(limit, int):
        raise ConfigError("transcriptArchive.cacheMaxBytes")
    return ArchiveConfig(
        root or _field("dir"),
        index or _field("index"),
        _field("packDir"),
        cache_dir,
        limit,
    )


def canonical_provider(raw: str) -> str:
    val = raw.strip().lower()
    if val in {"agy", "antigravity"}:
        return "antigravity"
    return val


def view_provider_name(provider: str | None) -> str | None:
    """Map archive provider labels onto SessionView.provider labels."""
    if not provider:
        return None
    canon = canonical_provider(provider)
    return "agy" if canon == "antigravity" else canon


def is_jsonl_name(name: str) -> bool:
    return name.lower().endswith(JSONL_SUFFIXES)


_PROVIDER_ROOTS = {
    ".codex": "codex",
    ".gemini": "antigravity",
    "antigravity-cli": "antigravity",
    ".claude": "claude",
}
_PROVIDER_HINTS = {
    "codex": "codex",
    "antigravity": "antigravity",
    "brain": "antigravity",
    "claude": "claude",
}


def provider_path(parts: tuple[str, ...]) -> tuple[str | None, tuple[str, ...]]:
    for idx in range(len(parts) - 1, -1, -1):
        provider = _PROVIDER_ROOTS.get(parts[idx].lower())
        if provider:
            return provider, parts[idx + 1 :]
    for idx in range(len(parts) - 1, -1, -1):
        provider = _PROVIDER_HINTS.get(parts[idx].lower())
        if provider and (
            "subagents" not in parts[:idx]
            or any(UUID_RE.fullmatch(Path(p).stem) for p in parts[idx + 1 :])
        ):
            return provider, parts[idx + 1 :]
    return None, parts


def extract_path_query(
    file_path: Path,
) -> tuple[str | None, str | None, str | None]:
    """Extract (session_id, provider_hint, preferred_rel) from a missing local path."""
    provider_hint, parts = provider_path(file_path.parts)
    parents = parts[:-1]
    name = file_path.name
    if name.lower().startswith("rollout-"):
        provider_hint = "codex"
    elif name.lower() == "transcript_full.jsonl":
        provider_hint = "antigravity"
    elif provider_hint in (None, "claude"):
        for idx in range(len(parents) - 2, -1, -1):
            if parents[idx + 1] == "subagents" and UUID_RE.fullmatch(parents[idx]):
                rel = "/".join((*parents[idx + 1 :], name))
                return parents[idx], "claude", rel

    name_uuids = UUID_RE.findall(name)
    if name_uuids:
        return name_uuids[-1], provider_hint, name

    for part in reversed(parents):
        if UUID_RE.fullmatch(part):
            return part, provider_hint, name

    if is_jsonl_name(name):
        stem = file_path.stem
        if stem and stem.lower() not in {"transcript", "transcript_full"}:
            return stem, provider_hint, name
    return None, provider_hint, None
