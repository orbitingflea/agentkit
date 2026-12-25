"""TOML reading, host file reading, and typed config value helpers."""

from __future__ import annotations

import hashlib
import math
import os
import stat
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from agentkit.review import ConfigError, ConfigFileDigest

MAX_CONFIG_BYTES = 1_048_576
_WILDCARD_HINT = "wildcards are not supported; list rule file paths explicitly"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_toml(raw: bytes, label: str) -> dict[str, Any]:
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{label}: invalid UTF-8: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{label}: invalid TOML: {exc}") from exc


def _reject_unknown(tbl: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(set(tbl) - allowed)
    if extra:
        raise ConfigError(f"{where}: unknown key(s): {', '.join(extra)}")


def _as_table(val: object, where: str) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise ConfigError(f"{where}: expected table")
    return val


def _as_str(val: object, where: str) -> str:
    if val is None:
        raise ConfigError(f"{where}: required setting is missing")
    if not isinstance(val, str):
        raise ConfigError(f"{where}: expected string")
    if "\0" in val or not val.strip():
        raise ConfigError(f"{where}: expected non-empty string")
    return val


def _as_str_list(
    val: object, where: str, *, non_empty: bool = False
) -> tuple[str, ...]:
    if not isinstance(val, list) or not all(isinstance(v, str) for v in val):
        raise ConfigError(f"{where}: expected list of strings")
    items = tuple(val)
    if non_empty and not items:
        raise ConfigError(f"{where}: must not be empty")
    for i, item in enumerate(items):
        if "\0" in item or not item.strip():
            raise ConfigError(f"{where}[{i}]: expected non-empty string")
    return items


def _as_str_chain_list(
    val: object, where: str, *, non_empty: bool = False
) -> tuple[tuple[str, ...], ...]:
    if not isinstance(val, list):
        raise ConfigError(f"{where}: expected list of profile names or fallback chains")
    if non_empty and not val:
        raise ConfigError(f"{where}: must not be empty")
    chains: list[tuple[str, ...]] = []
    for i, item in enumerate(val):
        item_where = f"{where}[{i}]"
        if isinstance(item, str):
            chains.append((_as_str(item, item_where),))
        elif isinstance(item, list):
            names = _as_str_list(item, item_where, non_empty=True)
            seen: set[str] = set()
            for name in names:
                if name in seen:
                    raise ConfigError(
                        f"{item_where}: duplicate profile {name!r} in fallback chain"
                    )
                seen.add(name)
            chains.append(names)
        else:
            raise ConfigError(
                f"{item_where}: expected profile name or non-empty list of profile names"
            )
    return tuple(chains)


def _as_bool(val: object, where: str) -> bool:
    if not isinstance(val, bool):
        raise ConfigError(f"{where}: expected bool")
    return val


def _finite_number(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        num = float(val)
    except OverflowError:
        return None
    return num if math.isfinite(num) else None


def _as_pos_float(val: object, where: str) -> float:
    num = _finite_number(val)
    if num is None or num <= 0:
        raise ConfigError(f"{where}: expected positive finite number")
    return num


def _as_nonneg_floats(val: object, where: str) -> tuple[float, ...]:
    if not isinstance(val, list):
        raise ConfigError(f"{where}: expected list of numbers")
    out: list[float] = []
    for i, item in enumerate(val):
        num = _finite_number(item)
        if num is None or num < 0:
            raise ConfigError(f"{where}[{i}]: expected non-negative finite number")
        out.append(num)
    return tuple(out)


def _as_quantile(val: object, where: str) -> float:
    num = _finite_number(val)
    if num is None or not 0 <= num <= 1:
        raise ConfigError(f"{where}: expected finite number from 0 to 1")
    return num


def _as_pos_int(val: object, where: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(f"{where}: expected positive integer")
    return val


def _expand_abs_path(text: str, where: str) -> Path:
    if "\0" in text:
        raise ConfigError(f"{where}: path contains NUL byte")
    if (text == "~" or text.startswith("~/")) and os.environ.get("HOME") == "":
        raise ConfigError(f"{where}: HOME is empty; cannot expand {text!r}")
    expanded = os.path.expanduser(text)
    if not expanded.startswith("/"):
        raise ConfigError(f"{where}: must be an absolute path or start with ~")
    return Path(expanded)


def _read_host_file(
    path: Path, label: str, *, missing_hint: str = ""
) -> tuple[bytes, ConfigFileDigest, Path]:
    if "\0" in str(path):
        raise ConfigError(f"{label}: path contains NUL byte")
    try:
        st = os.stat(path)
    except FileNotFoundError as exc:
        suffix = f" ({missing_hint})" if missing_hint else ""
        raise ConfigError(f"{label}: file not found: {path}{suffix}") from exc
    except OSError as exc:
        raise ConfigError(f"{label}: cannot read {path}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ConfigError(f"{label}: not a regular file: {path}")
    if st.st_size > MAX_CONFIG_BYTES:
        raise ConfigError(f"{label}: exceeds {MAX_CONFIG_BYTES} bytes")
    real = Path(os.path.realpath(path))
    try:
        with path.open("rb") as fh:
            data = fh.read(MAX_CONFIG_BYTES + 1)
    except OSError as exc:
        raise ConfigError(f"{label}: cannot read {path}: {exc}") from exc
    if len(data) > MAX_CONFIG_BYTES:
        raise ConfigError(f"{label}: exceeds {MAX_CONFIG_BYTES} bytes")
    return data, ConfigFileDigest(str(real), _sha256(data)), real


def _as_optional_label(val: object, where: str) -> str | None:
    if val is False:
        return None
    return _as_str(val, where)


def _as_optional_reminder(
    tbl: Mapping[str, Any], key: str, where: str, default: str | None = None
) -> str | None:
    if key not in tbl:
        return default
    val = tbl[key]
    if not isinstance(val, str):
        raise ConfigError(f"{where}: expected string")
    if "\0" in val:
        raise ConfigError(f"{where}: NUL byte not allowed")
    return val.strip()


def _normalize_rel_path(raw: str, where: str) -> PurePosixPath:
    if not raw or raw == "." or raw.endswith(("/", "/.")) or "\0" in raw:
        raise ConfigError(f"{where}: invalid relative file path: {raw!r}")
    rel = PurePosixPath(raw)
    if rel.is_absolute() or ".." in rel.parts:
        raise ConfigError(
            f"{where}: path must stay relative inside config dir: {raw!r}"
        )
    return rel


def _parse_indexed_set(
    tbl: Mapping[str, Any], key: str, where: str, parse: Callable[[str], str]
) -> frozenset[str]:
    out: set[str] = set()
    for idx, raw in enumerate(_as_str_list(tbl.get(key, []), f"{where}.{key}")):
        try:
            out.add(parse(raw))
        except ValueError as exc:
            raise ConfigError(f"{where}.{key}[{idx}]: {exc}") from exc
    return frozenset(out)


def _has_wildcard(raw: str) -> bool:
    return any(ch in "*?[" for ch in raw)
