"""Load and validate machine-level v3 `~/.config/agentkit-memory/host.toml`."""

from __future__ import annotations

import math
import os
import re
import tomllib
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from agentkit.memory import _types as _t
from agentkit.memory._session_state import default_state_dir
from agentkit.memory._types import (
    ConfigError,
    HostConfig,
    HostPaths,
    SeatProfile,
    StoreLayout,
)

MAX_CONFIG_BYTES = 1_048_576
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_TOP_KEYS = frozenset(
    {
        "host",
        "paths",
        "runners",
        "profiles",
        "extractor",
        "write_lint",
        "compactor",
        "sources",
    }
)


def _v_nonneg_float(value: object, field: str) -> float:
    msg = f"{field} must be a non-negative finite number"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(msg)
    try:
        num = float(value)
    except OverflowError as exc:
        raise ConfigError(msg) from exc
    if not math.isfinite(num) or num < 0.0:
        raise ConfigError(msg)
    return num


def _v_pos_float(value: object, field: str) -> float:
    num = _v_nonneg_float(value, field)
    if num <= 0.0:
        raise ConfigError(f"{field} must be positive and finite")
    return num


def _v_nonneg_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{field} must be a non-negative integer")
    return value


def _v_pos_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{field} must be a positive integer")
    return value


def _v_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{field} must be a boolean")
    return value


def _v_launches(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(e, str) and e.strip() for e in value
    ):
        raise ConfigError(f"{field} must be a list of non-empty strings")
    return tuple(e.strip() for e in value)


_Validator = Callable[[object, str], Any]
_HOOK_EXTRACTOR_KEYS: tuple[str, ...] = ("nudge_on_stop", "launches")
_EXTRACTOR_SCHEMA: dict[str, _Validator] = {
    "nudge_on_stop": _v_bool,
    "launches": _v_launches,
    "idle_fallback_seconds": _v_nonneg_float,
    "delta_tokens_threshold": _v_pos_int,
    "chunk_step_tokens": _v_pos_int,
    "chunk_overlap_tokens": _v_nonneg_int,
    "timeout_seconds": _v_pos_float,
    "max_concurrency": _v_nonneg_int,
}
_WRITE_LINT_SCHEMA: dict[str, _Validator] = {
    "enabled": _v_bool,
    "model_enabled": _v_bool,
    "timeout_seconds": _v_pos_float,
}
_COMPACTOR_SCHEMA: dict[str, _Validator] = {
    "enabled": _v_bool,
    "timeout_seconds": _v_pos_float,
    "buffer_high": _v_pos_int,
    "buffer_max_age_hours": _v_pos_float,
    "buffer_batch_size": _v_pos_int,
    "drawer_soft_min": _v_pos_int,
    "drawer_soft_max": _v_pos_int,
    "patrol_interval_hours": _v_pos_float,
    "min_gap_minutes": _v_nonneg_float,
}


def default_transcript_roots() -> tuple[Path, ...]:
    """Return expanded default transcript root directories."""
    roots = [Path(p).expanduser() for p in _t.DEFAULT_TRANSCRIPT_ROOTS]
    containers = Path.home() / ".agent-containers"
    try:
        with os.scandir(containers) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError:
        return tuple(roots)
    rel_subdirs = tuple(p.removeprefix("~/.") for p in _t.DEFAULT_TRANSCRIPT_ROOTS)
    for entry in entries:
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
            base = Path(entry.path)
            real_base = Path(os.path.realpath(base))
            for rel in rel_subdirs:
                sub = base / rel
                if sub.is_dir() and Path(os.path.realpath(sub)) == real_base / rel:
                    roots.append(sub)
        except OSError:
            continue
    return tuple(roots)


def default_host_config_path() -> Path:
    """Return `$XDG_CONFIG_HOME/agentkit-memory/host.toml` or `~/.config/agentkit-memory/host.toml`."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "agentkit-memory" / "host.toml"


def _resolve_path(
    raw: Any, base_dir: Path, field: str, *, preserve_leaf_symlink: bool = False
) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"{field} must be a non-empty path string")
    try:
        expanded = Path(raw).expanduser()
    except RuntimeError as exc:
        raise ConfigError(f"invalid path in {field}: {exc}") from exc
    if expanded.is_absolute():
        return expanded
    if preserve_leaf_symlink:
        return Path(os.path.abspath(base_dir / expanded))
    return (base_dir / expanded).resolve()


def _read_table(
    raw: Any, name: str, allowed: frozenset[str] | set[str] | None = None
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{name}] must be a TOML table")
    if allowed is not None:
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise ConfigError(f"unknown key(s) in [{name}]: {', '.join(extra)}")
    return raw


def _require_str(table: dict[str, Any], key: str, section: str) -> str:
    val = table.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ConfigError(f"{section}.{key} must be a non-empty string")
    return val.strip()


def _read_section(
    raw: Any,
    section: str,
    schema: Mapping[str, _Validator],
) -> tuple[dict[str, Any], dict[str, Any]]:
    tbl = _read_table(raw, section, set(schema) | {"profile"})
    return tbl, {
        k: fn(tbl[k], f"{section}.{k}") for k, fn in schema.items() if k in tbl
    }


def _iter_named_tables(
    raw: Any, section: str, kind: str, allowed: set[str]
) -> Iterator[tuple[str, dict[str, Any]]]:
    for name, entry in _read_table(raw, section).items():
        if not _NAME_RE.match(name):
            raise ConfigError(f"invalid {kind} name: {name!r}")
        yield name, _read_table(entry, f"{section}.{name}", allowed)


def _resolve_profile(
    table: dict[str, Any],
    profiles: Mapping[str, SeatProfile],
    section: str,
    required: bool,
    req_msg: str = "",
) -> SeatProfile | None:
    if "profile" in table:
        pname = _require_str(table, "profile", f"[{section}]")
        if pname not in profiles:
            raise ConfigError(f"{section}.profile references unknown profile {pname!r}")
        return profiles[pname]
    if required:
        raise ConfigError(req_msg or f"[{section}].profile must be a non-empty string")
    return None


def _load_host_toml(path: Path | None) -> tuple[dict[str, Any], Path]:
    cfg_path = path.expanduser() if path is not None else default_host_config_path()
    if not cfg_path.is_file():
        raise ConfigError(f"host config not found: {cfg_path}")
    try:
        raw_bytes = cfg_path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read host config {cfg_path}: {exc}") from exc
    if len(raw_bytes) > MAX_CONFIG_BYTES:
        raise ConfigError(
            f"host config {cfg_path} exceeds {MAX_CONFIG_BYTES}-byte limit"
        )
    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"invalid host config {cfg_path}: {exc}") from exc
    extra = sorted(set(data.keys()) - _TOP_KEYS)
    if extra:
        raise ConfigError(f"unknown key(s) in host.toml: {', '.join(extra)}")
    return data, cfg_path.resolve().parent


def _parse_host_identity(data: dict[str, Any]) -> _t.HostIdentity | None:
    if "host" not in data:
        return None
    tbl = _read_table(data["host"], "host", {"id", "tag"})
    host_id = _require_str(tbl, "id", "[host]")
    if not _NAME_RE.match(host_id):
        raise ConfigError(f"invalid host.id: {host_id!r}")
    tag = _require_str(tbl, "tag", "[host]")
    if not _t.HOST_TAG_RE.match(tag):
        raise ConfigError(
            f"invalid host.tag {tag!r}: expected 2 lowercase Crockford base32 chars with >=1 letter"
        )
    return _t.HostIdentity(id=host_id, tag=tag)


def _parse_sources(data: dict[str, Any], base_dir: Path) -> _t.SourcesConfig:
    tbl = (
        _read_table(data["sources"], "sources", {"transcript_roots", "repo_root"})
        if "sources" in data
        else {}
    )
    if "transcript_roots" in tbl:
        if not isinstance(tbl["transcript_roots"], list):
            raise ConfigError("sources.transcript_roots must be a list of path strings")
        roots = tuple(
            _resolve_path(p, base_dir, "sources.transcript_roots")
            for p in tbl["transcript_roots"]
        )
    else:
        roots = default_transcript_roots()
    repo_root = (
        _resolve_path(tbl["repo_root"], base_dir, "sources.repo_root")
        if "repo_root" in tbl
        else None
    )
    return _t.SourcesConfig(transcript_roots=roots, repo_root=repo_root)


def _parse_host_paths(
    data: dict[str, Any], base_dir: Path
) -> tuple[HostPaths, _t.HostIdentity | None, dict[str, Any], dict[str, Any]]:
    identity = _parse_host_identity(data)
    ptbl = (
        _read_table(data["paths"], "paths", {"synced", "local", "state_dir"})
        if "paths" in data
        else {}
    )
    synced, local, state_dir = (
        (
            _resolve_path(ptbl[k], base_dir, f"paths.{k}", preserve_leaf_symlink=keep)
            if k in ptbl
            else None
        )
        for k, keep in (("synced", True), ("local", True), ("state_dir", False))
    )
    if state_dir is None:
        state_dir = default_state_dir()
    layout = StoreLayout(synced=synced, local=local)
    if layout.has_duplicate_roots():
        raise ConfigError("paths.synced and paths.local must be distinct directories")

    ext_tbl, ext_vals = (
        _read_section(data["extractor"], "extractor", _EXTRACTOR_SCHEMA)
        if "extractor" in data
        else ({}, {})
    )
    hp_ext = {k: ext_vals.pop(k) for k in _HOOK_EXTRACTOR_KEYS if k in ext_vals}
    sources = _parse_sources(data, base_dir)
    return (
        HostPaths(
            layout=layout,
            state_dir=state_dir,
            sources=sources,
            **hp_ext,
        ),
        identity,
        ext_tbl,
        ext_vals,
    )


def load_host_paths(path: Path | None = None) -> HostPaths:
    """Parse `[paths]`, `[sources]`, and hook settings from v3 `host.toml`."""
    data, base_dir = _load_host_toml(path)
    hp, _, _, _ = _parse_host_paths(data, base_dir)
    return hp


def load_host_config(path: Path | None = None) -> HostConfig:
    """Parse and validate full v3 `host.toml` configuration."""
    data, base_dir = _load_host_toml(path)
    hp, identity, ext_tbl, ext_vals = _parse_host_paths(data, base_dir)
    if identity is None:
        raise ConfigError("missing required [host] table in host.toml")

    runners: dict[str, _t.RunnerSpec] = {}
    if "runners" in data:
        for name, tbl in _iter_named_tables(
            data["runners"], "runners", "runner", {"file", "func"}
        ):
            if name in _t.BUILT_IN_RUNNERS:
                raise ConfigError(f"cannot override built-in runner {name!r}")
            runners[name] = _t.RunnerSpec(
                file=_resolve_path(tbl.get("file"), base_dir, f"runners.{name}.file"),
                func=_require_str(tbl, "func", f"[runners.{name}]"),
            )

    if "profiles" not in data:
        raise ConfigError("missing required [profiles] table in host.toml")
    valid_runners = _t.BUILT_IN_RUNNERS | set(runners)
    profiles: dict[str, SeatProfile] = {}
    for name, tbl in _iter_named_tables(
        data["profiles"], "profiles", "profile", {"runner", "model", "effort"}
    ):
        runner = _require_str(tbl, "runner", f"[profiles.{name}]")
        if runner not in valid_runners:
            raise ConfigError(
                f"profiles.{name}.runner references unknown runner {runner!r}"
            )
        profiles[name] = SeatProfile(
            name=name,
            runner=runner,
            model=_require_str(tbl, "model", f"[profiles.{name}]"),
            effort=(
                _require_str(tbl, "effort", f"[profiles.{name}]")
                if "effort" in tbl
                else "high"
            ),
        )

    if "extractor" not in data:
        raise ConfigError("missing required [extractor] table in host.toml")
    ext_profile = _resolve_profile(ext_tbl, profiles, "extractor", True)
    assert ext_profile is not None
    extractor_cfg = _t.ExtractorConfig(profile=ext_profile, **ext_vals)

    wl_cfg = _t.WriteLintConfig()
    if "write_lint" in data:
        wl_tbl, wl_vals = _read_section(
            data["write_lint"], "write_lint", _WRITE_LINT_SCHEMA
        )
        wl_profile = _resolve_profile(
            wl_tbl,
            profiles,
            "write_lint",
            wl_vals.get("enabled", True) and wl_vals.get("model_enabled", False),
            "write_lint.profile is required when write_lint.model_enabled = true",
        )
        wl_cfg = _t.WriteLintConfig(profile=wl_profile, **wl_vals)

    comp_cfg = _t.CompactorConfig()
    if "compactor" in data:
        comp_tbl, comp_vals = _read_section(
            data["compactor"], "compactor", _COMPACTOR_SCHEMA
        )
        comp_enabled = comp_vals.pop("enabled", True)
        comp_profile = _resolve_profile(
            comp_tbl,
            profiles,
            "compactor",
            comp_enabled,
            "compactor.profile is required when compactor.enabled = true",
        )
        comp_cfg = _t.CompactorConfig(
            enabled=comp_enabled, profile=comp_profile, **comp_vals
        )
        if comp_cfg.drawer_soft_min > comp_cfg.drawer_soft_max:
            raise ConfigError("compactor.drawer_soft_min must be <= drawer_soft_max")
        if (
            comp_cfg.min_gap_minutes > 0.0
            and comp_cfg.patrol_interval_hours * 60.0 <= comp_cfg.min_gap_minutes
        ):
            raise ConfigError(
                "compactor.patrol_interval_hours must exceed compactor.min_gap_minutes"
            )

    return HostConfig(
        host=identity,
        paths=hp,
        extractor=extractor_cfg,
        write_lint=wl_cfg,
        compactor=comp_cfg,
        custom_runners=MappingProxyType(runners),
    )
