"""Global per-state-tree concurrency slots and crash-safe JSONL telemetry."""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import math
import os
import random
import stat
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentkit.helper._launch import launch_telemetry

_LOG_LOCK_POLL_S = 0.01
_LOG_LOCK_TIMEOUT_S = 2.0
_HEAL_CHUNK_BYTES = 4096


@dataclass
class SlotLease:
    slot: int
    cap: int
    wait_ms: int
    _fd: int | None = None
    error: str | None = None

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN | fcntl.LOCK_NB)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass


def _ensure_slots_dir(slots_dir: Path) -> None:
    try:
        st = os.lstat(slots_dir)
    except FileNotFoundError:
        slots_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(slots_dir, 0o700)
        except FileExistsError:
            pass
        st = os.lstat(slots_dir)
    if stat.S_ISLNK(st.st_mode):
        raise OSError(errno.ELOOP, "slots directory is a symlink", str(slots_dir))
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(
            errno.ENOTDIR, "slots path is not a directory", str(slots_dir)
        )
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(slots_dir, 0o700)


def _open_rw_file(path: Path, flags: int) -> int:
    try:
        return os.open(path, flags, 0o600)
    except PermissionError:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            raise
        os.chmod(path, 0o600)
        return os.open(path, flags, 0o600)


def _try_scan_slots(
    slots_dir: Path, cap: int, t0: float
) -> tuple[SlotLease | None, bool, OSError | None]:
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    usable = False
    last_err: OSError | None = None
    for i in range(cap):
        slot_path = slots_dir / f"slot-{i}.lock"
        try:
            fd = _open_rw_file(slot_path, flags)
        except OSError as exc:
            last_err = exc
            continue
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(
                    errno.EINVAL,
                    "slot lock path is not a regular file",
                    str(slot_path),
                )
            if (st.st_mode & 0o600) != 0o600:
                os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            usable = True
            os.close(fd)
            continue
        except OSError as exc:
            last_err = exc
            os.close(fd)
            continue
        except BaseException:
            os.close(fd)
            raise
        wait_ms = max(0, int((time.monotonic() - t0) * 1000))
        return SlotLease(slot=i, cap=cap, wait_ms=wait_ms, _fd=fd), True, None
    return None, usable, last_err


def try_acquire_slot(slots_dir: Path, cap: int) -> SlotLease | None:
    if cap <= 0:
        return SlotLease(slot=-1, cap=0, wait_ms=0, _fd=None)
    try:
        _ensure_slots_dir(slots_dir)
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "slots dir unavailable %s: %s", slots_dir, exc
        )
        return None
    lease, _, _ = _try_scan_slots(slots_dir, cap, time.monotonic())
    return lease


def acquire_slot_blocking(
    slots_dir: Path,
    cap: int,
    *,
    poll_interval: float = 0.25,
) -> SlotLease:
    if cap <= 0:
        return SlotLease(slot=-1, cap=0, wait_ms=0, _fd=None)
    interval = float(poll_interval)
    if not math.isfinite(interval) or interval < 0.01:
        interval = 0.01
    t0 = time.monotonic()
    try:
        _ensure_slots_dir(slots_dir)
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "slots dir unavailable %s: %s", slots_dir, exc
        )
        return SlotLease(
            slot=-1, cap=cap, wait_ms=0, _fd=None, error=f"slots unavailable: {exc}"
        )
    while True:
        lease, usable, last_err = _try_scan_slots(slots_dir, cap, t0)
        if lease is not None:
            return lease
        if not usable:
            wait_ms = max(0, int((time.monotonic() - t0) * 1000))
            logging.getLogger(__name__).warning(
                "all slots unavailable in %s: %s", slots_dir, last_err
            )
            return SlotLease(
                slot=-1,
                cap=cap,
                wait_ms=wait_ms,
                _fd=None,
                error=f"all slots unavailable: {last_err}",
            )
        time.sleep(interval * random.uniform(0.8, 1.2))


def _heal_trailing_line(fd: int) -> int:
    size = os.fstat(fd).st_size
    if size <= 0:
        return 0
    os.lseek(fd, size - 1, os.SEEK_SET)
    if os.read(fd, 1) == b"\n":
        return size
    pos = size
    clean_end = 0
    while pos > 0:
        read_start = max(0, pos - _HEAL_CHUNK_BYTES)
        os.lseek(fd, read_start, os.SEEK_SET)
        chunk = os.read(fd, pos - read_start)
        if not chunk:
            break
        idx = chunk.rfind(b"\n")
        if idx != -1:
            clean_end = read_start + idx + 1
            break
        pos = read_start
    os.ftruncate(fd, clean_end)
    return clean_end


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

    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    lk_fd: int | None = None
    locked = False
    try:
        state_root.mkdir(parents=True, exist_ok=True)
        lk_fd = _open_rw_file(state_root / ".concurrency.jsonl.lock", flags)
        lk_st = os.fstat(lk_fd)
        if not stat.S_ISREG(lk_st.st_mode):
            return False
        if (lk_st.st_mode & 0o600) != 0o600:
            os.fchmod(lk_fd, 0o600)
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

        log_fd = _open_rw_file(concurrency_log_path(state_root), flags)
        try:
            log_st = os.fstat(log_fd)
            if not stat.S_ISREG(log_st.st_mode):
                return False
            if (log_st.st_mode & 0o600) != 0o600:
                os.fchmod(log_fd, 0o600)
            start = _heal_trailing_line(log_fd)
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
