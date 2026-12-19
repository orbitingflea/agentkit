"""Outage error classification, retry-after parsing, and monotonic per-profile quota breaker."""

from __future__ import annotations

import datetime
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from agentkit.memory._locks import (
    _QUEUE_DIRNAME,
    atomic_write_json,
    ensure_real_state_dir,
    ensure_safe_dir,
    file_lock,
    nonneg_int,
    read_regular_bytes,
)

_QUOTA_DIRNAME = "quota"
_OUTAGE_ERROR_KINDS: frozenset[str] = frozenset(
    {"quota_exhausted", "rate_limited", "model_busy"}
)
_OUTAGE_BACKOFFS: tuple[float, ...] = (60.0, 300.0, 900.0, 1800.0, 3600.0)
_MAX_RETRY_AFTER_SECONDS: float = 24.0 * 3600.0

_RETRY_AFTER_SEC_RE = re.compile(
    r"(?:retry[_\s-]*after(?:_(?:s|sec|secs|seconds))?|try again in|wait|reset(?:s)? in)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*"
    r"(ms|milliseconds?|s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)\b",
    re.IGNORECASE,
)
_RETRY_AFTER_BARE_SEC_RE = re.compile(
    r"\bretry[_\s-]*after(?:_(?:s|sec|secs|seconds))?\s*[=:]\s*(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_ISO_RESET_RE = re.compile(
    r"(?:reset(?:s)?\s*(?:at)?|until|after)\s*[=:]?\s*"
    r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))",
    re.IGNORECASE,
)


def is_outage_error_kind(error_kind: str | None) -> bool:
    """Return True when `error_kind` represents a provider quota or rate-limit outage."""
    return isinstance(error_kind, str) and error_kind in _OUTAGE_ERROR_KINDS


def outage_backoff_seconds(
    quota_attempts: int, retry_after_s: float | None = None
) -> float:
    """Compute bounded retry delay from provider `retry_after_s` or exponential schedule."""
    if (
        retry_after_s is not None
        and not isinstance(retry_after_s, bool)
        and math.isfinite(retry_after_s)
        and retry_after_s > 0.0
    ):
        return min(float(retry_after_s), _MAX_RETRY_AFTER_SECONDS)
    idx = max(0, min(quota_attempts, len(_OUTAGE_BACKOFFS) - 1))
    return _OUTAGE_BACKOFFS[idx]


def parse_retry_after_seconds(message: str) -> float | None:
    """Best-effort parse of provider retry-after seconds from a structured error message."""
    if not message:
        return None
    m = _RETRY_AFTER_SEC_RE.search(message)
    if m is not None:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith(("ms", "milli")):
            sec = val / 1000.0
        elif unit.startswith("m"):
            sec = val * 60.0
        elif unit.startswith("h"):
            sec = val * 3600.0
        else:
            sec = val
        if math.isfinite(sec) and sec > 0.0:
            return min(sec, _MAX_RETRY_AFTER_SECONDS)
    m_bare = _RETRY_AFTER_BARE_SEC_RE.search(message)
    if m_bare is not None:
        sec = float(m_bare.group(1))
        if math.isfinite(sec) and sec > 0.0:
            return min(sec, _MAX_RETRY_AFTER_SECONDS)
    m_iso = _ISO_RESET_RE.search(message)
    if m_iso is not None:
        raw_ts = m_iso.group(1)
        if raw_ts.endswith("Z"):
            raw_ts = raw_ts[:-1] + "+00:00"
        try:
            dt = datetime.datetime.fromisoformat(raw_ts)
        except ValueError:
            return None
        if dt.tzinfo is not None:
            delta = dt.timestamp() - time.time()
            if math.isfinite(delta) and delta > 0.0:
                return min(delta, _MAX_RETRY_AFTER_SECONDS)
    return None


def _safe_profile_name(profile: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", profile.strip())
    return clean or "default"


def quota_file_path(state_dir: Path, profile: str, *, create: bool = True) -> Path:
    if create:
        real_state = ensure_real_state_dir(state_dir)
        qdir = real_state / _QUEUE_DIRNAME / _QUOTA_DIRNAME
        ensure_safe_dir(qdir)
    else:
        qdir = Path(state_dir) / _QUEUE_DIRNAME / _QUOTA_DIRNAME
    return qdir / f"{_safe_profile_name(profile)}.json"


def _read_quota_entry(path: Path) -> tuple[float | None, int]:
    if not path.exists() or path.is_symlink():
        return None, 0
    raw = read_regular_bytes(path)
    if raw is None:
        return None, 0
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, 0
    if not isinstance(data, dict):
        return None, 0
    val = data.get("not_before")
    nb: float | None = None
    if not isinstance(val, bool) and isinstance(val, (int, float)):
        num = float(val)
        if math.isfinite(num):
            nb = num
    return nb, nonneg_int(data.get("attempts", 0))


def load_profile_quota_not_before(
    state_dir: Path, profile: str, *, now: float | None = None
) -> float | None:
    """Return active circuit-breaker `not_before` timestamp for `profile`, or None."""
    nb, _ = _read_quota_entry(quota_file_path(state_dir, profile, create=False))
    if nb is None:
        return None
    cur = time.time() if now is None else now
    return nb if nb > cur else None


def record_profile_quota_backoff(
    state_dir: Path,
    profile: str,
    *,
    error_kind: str,
    retry_after_s: float | None = None,
    detail: str = "",
    now: float | None = None,
) -> float:
    """Monotonically advance `not_before` and backoff `attempts` under lock."""
    path = quota_file_path(state_dir, profile)
    cur = time.time() if now is None else now
    with file_lock(path.with_suffix(".lock")):
        existing, attempts = _read_quota_entry(path)
        proposed = cur + outage_backoff_seconds(attempts, retry_after_s)
        effective = max(existing, proposed) if existing is not None else proposed
        payload: dict[str, Any] = {
            "profile": profile,
            "not_before": effective,
            "attempts": attempts + 1,
            "error_kind": error_kind,
            "detail": detail[:500],
            "updated_at": cur,
        }
        atomic_write_json(path, payload)
        return effective


def clear_profile_quota_backoff(
    state_dir: Path, profile: str, *, now: float | None = None
) -> None:
    """Remove an expired circuit-breaker file on recovery without erasing an active deadline."""
    path = quota_file_path(state_dir, profile)
    cur = time.time() if now is None else now
    with file_lock(path.with_suffix(".lock")):
        existing, _ = _read_quota_entry(path)
        if existing is None or existing <= cur:
            path.unlink(missing_ok=True)
