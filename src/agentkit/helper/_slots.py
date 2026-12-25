"""Global per-state-tree concurrency slots and crash-safe JSONL telemetry."""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import agentkit._slots as _shared
from agentkit._slots import SlotLease, last_line_end, open_private_file
from agentkit.helper._launch import launch_telemetry

_LOG_LOCK_POLL_S = 0.01
_LOG_LOCK_TIMEOUT_S = 2.0


def _warn_unusable(slots_dir: Path, exc: OSError) -> None:
    logging.getLogger(__name__).warning("slots unavailable %s: %s", slots_dir, exc)


def try_acquire_slot(slots_dir: Path, cap: int) -> SlotLease | None:
    try:
        return _shared.try_acquire_slot(slots_dir, cap)
    except OSError as exc:
        _warn_unusable(slots_dir, exc)
        return None


def acquire_slot_blocking(
    slots_dir: Path, cap: int, *, poll_interval: float = 0.25
) -> SlotLease:
    """Wait for a slot. A lease with `error` set means that no slot is usable."""
    t0 = time.monotonic()
    try:
        return _shared.acquire_slot_blocking(
            slots_dir, cap, poll_interval=poll_interval
        )
    except OSError as exc:
        _warn_unusable(slots_dir, exc)
        wait_ms = int((time.monotonic() - t0) * 1000)
        error = f"slots unavailable: {exc}"
        return SlotLease(slot=-1, cap=cap, wait_ms=wait_ms, error=error)


def _write_all_or_rollback(fd: int, start: int, data: bytes) -> bool:
    os.lseek(fd, start, os.SEEK_SET)
    view = memoryview(data)
    written = 0
    try:
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write to concurrency log")
            written += n
    except OSError:
        try:
            os.ftruncate(fd, start)
        except OSError:
            pass
        return False
    return True


def turn_record(
    *,
    ts: float,
    helper: str,
    session: str,
    status: str,
    lease: SlotLease,
    duration_ms: int,
    launch: Mapping[str, Any] | None = None,
    slot_wait_ms: int | None = None,
    request_key: str | None = None,
    call_id: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "ts": ts,
        "helper": helper,
        "session": session,
        "status": status,
        "slot_wait_ms": lease.wait_ms if slot_wait_ms is None else slot_wait_ms,
        "duration_ms": duration_ms,
        "slot": lease.slot,
        "max_concurrency": lease.cap,
    }
    if launch is not None:
        rec.update(launch_telemetry(launch))
    if request_key is not None:
        rec["request_key"] = request_key
    if isinstance(call_id, str) and call_id:
        rec["call_id"] = call_id
    return rec


def run_timed_turn(
    turns: list[dict[str, Any]],
    lock: Any,
    call: Callable[[], Any],
    *,
    helper: str,
    session: str,
    lease: SlotLease,
    launch: Mapping[str, Any],
    slot_wait_ms: int | None = None,
    request_key: str | None = None,
) -> tuple[Any, float]:
    t0 = time.monotonic()

    def _rec(status: str, ts: float, call_id: str | None = None) -> None:
        row = turn_record(
            ts=ts,
            helper=helper,
            session=session,
            status=status,
            lease=lease,
            duration_ms=max(0, int((time.monotonic() - t0) * 1000)),
            launch=launch,
            slot_wait_ms=slot_wait_ms,
            request_key=request_key,
            call_id=call_id,
        )
        with lock:
            turns.append(row)

    try:
        rec = call()
    except Exception:
        _rec("error", time.time())
        raise
    done_at = time.time()
    raw = getattr(rec, "status", None)
    status = raw if isinstance(raw, str) and raw else "unknown"
    _rec(status, done_at, getattr(rec, "call_id", None))
    return rec, done_at


def concurrency_log_path(state_root: Path, now: float | None = None) -> Path:
    ts = time.time() if now is None else now
    if not math.isfinite(ts):
        raise ValueError("non-finite concurrency log timestamp")
    dt = datetime.fromtimestamp(ts, tz=UTC)
    return state_root / f"concurrency-{dt.year:04d}-{dt.month:02d}-{dt.day:02d}.jsonl"


def append_concurrency_log(
    state_root: Path,
    rec: Mapping[str, Any],
    *,
    lock_timeout_s: float = _LOG_LOCK_TIMEOUT_S,
) -> bool:
    try:
        payload = json.dumps(rec, ensure_ascii=False).encode("utf-8") + b"\n"
    except (TypeError, ValueError):
        return False

    lk_fd: int | None = None
    locked = False
    try:
        state_root.mkdir(parents=True, exist_ok=True)
        lk_fd = open_private_file(state_root / ".concurrency.jsonl.lock")
        deadline = time.monotonic() + max(0.0, float(lock_timeout_s))
        while True:
            try:
                fcntl.flock(lk_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(_LOG_LOCK_POLL_S)

        log_fd = open_private_file(concurrency_log_path(state_root))
        try:
            start = last_line_end(log_fd)
            os.ftruncate(log_fd, start)
            return _write_all_or_rollback(log_fd, start, payload)
        finally:
            os.close(log_fd)
    except (OSError, ValueError, TypeError, OverflowError):
        return False
    finally:
        if lk_fd is not None:
            if locked:
                try:
                    fcntl.flock(lk_fd, fcntl.LOCK_UN | fcntl.LOCK_NB)
                except OSError:
                    pass
            try:
                os.close(lk_fd)
            except OSError:
                pass
