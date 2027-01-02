"""Slots that limit the worker processes of a state folder."""

from __future__ import annotations

import errno
import fcntl
import os
import stat
import time
from pathlib import Path

from agentkit._slots import SlotLease, ensure_slots_dir, open_private_file

# How long a claimed worker slot waits for its worker. hooks-rs/helper/src/io.rs has the same value.
CLAIM_S = 30.0


def _is_claimed(st: os.stat_result) -> bool:
    return 0 <= time.time() - st.st_mtime < CLAIM_S


def _slot_order(slots: Path, cap: int) -> list[int]:
    try:
        if not stat.S_ISDIR(os.lstat(slots).st_mode):
            return list(range(cap))
    except OSError:
        return list(range(cap))
    claimed: list[tuple[float, int]] = []
    unclaimed: list[int] = []
    for slot in range(cap):
        try:
            st = os.lstat(slots / f"slot-{slot}.lock")
        except OSError:
            unclaimed.append(slot)
            continue
        if stat.S_ISREG(st.st_mode) and _is_claimed(st):
            claimed.append((-st.st_mtime, slot))
        else:
            unclaimed.append(slot)
    claimed.sort()
    return [slot for _, slot in claimed] + unclaimed


def take_worker(state_root: Path, cap: int) -> SlotLease | None:
    """Take a worker slot for this process, preferring claimed slots, and end its claim."""
    from agentkit.helper._slots import try_acquire_slot

    slots = state_root / "workers"
    order = _slot_order(slots, cap) if cap > 0 else None
    lease = try_acquire_slot(slots, cap, order=order)
    if lease is not None:
        try:
            lease.clear_mtime()
        except OSError:
            lease.release()
            raise
    return lease


def _claim(path: Path) -> int | None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        pass
    else:
        try:
            return os.fstat(fd).st_mtime_ns
        finally:
            os.close(fd)
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "must be a regular file", str(path))
    if _is_claimed(st):
        return None
    fd = open_private_file(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if _is_claimed(os.fstat(fd)):
            return None
        os.utime(fd)
        return os.fstat(fd).st_mtime_ns
    except BlockingIOError:
        return None
    finally:
        os.close(fd)


def claim_slots(state_root: Path, cap: int, wanted: int) -> list[tuple[int, int]]:
    """Claim up to `wanted` free worker slots as `(slot, mtime_ns)` pairs."""
    if wanted <= 0:
        return []
    if cap <= 0:
        return [(-1, 0)] * wanted
    slots = state_root / "workers"
    ensure_slots_dir(slots)
    claimed: list[tuple[int, int]] = []
    any_usable = False
    last_err: OSError | None = None
    for slot in range(cap):
        if len(claimed) == wanted:
            break
        try:
            mtime_ns = _claim(slots / f"slot-{slot}.lock")
            any_usable = True
            if mtime_ns is not None:
                claimed.append((slot, mtime_ns))
        except OSError as exc:
            last_err = exc
    if not claimed and not any_usable and last_err is not None:
        raise last_err
    return claimed


def claim_workers(state_root: Path, cap: int, wanted: int) -> int:
    """Claim up to `wanted` free worker slots for workers that start now.

    The modification time of a slot file is the time of its claim.
    """
    return len(claim_slots(state_root, cap, wanted))


def release_claim(state_root: Path, slot: int, claimed_mtime_ns: int) -> None:
    """Clear a slot claim if this claim is still active and unlocked."""
    if slot < 0 or claimed_mtime_ns <= 0:
        return
    slots = state_root / "workers"
    try:
        if not stat.S_ISDIR(os.lstat(slots).st_mode):
            return
        fd = open_private_file(slots / f"slot-{slot}.lock")
    except OSError:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.fstat(fd).st_mtime_ns == claimed_mtime_ns:
            os.utime(fd, (0, 0))
    except OSError:
        pass
    finally:
        os.close(fd)
