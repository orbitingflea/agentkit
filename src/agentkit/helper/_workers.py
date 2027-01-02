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
_CORRUPT_SLOT_ERRNOS = frozenset(
    {errno.EINVAL, errno.ELOOP, errno.EISDIR, errno.EACCES, errno.EPERM}
)


def _is_skippable_slot_error(path: Path, exc: OSError) -> bool:
    if exc.errno not in _CORRUPT_SLOT_ERRNOS:
        return False
    if exc.errno in (errno.EACCES, errno.EPERM):
        return os.path.lexists(path)
    return True


def _is_claimed(st: os.stat_result) -> bool:
    return 0 <= time.time() - st.st_mtime < CLAIM_S


def _parse_slot_index(name: str, cap: int) -> int | None:
    if not (name.startswith("slot-") and name.endswith(".lock")):
        return None
    raw = name[5:-5]
    if not raw.isascii() or not raw.isdigit():
        return None
    slot = int(raw)
    if raw != str(slot) or not 0 <= slot < cap:
        return None
    return slot


def _take_claimed(slots: Path, cap: int) -> SlotLease | None:
    claimed: list[tuple[int, int]] = []
    try:
        ensure_slots_dir(slots)
        with os.scandir(slots) as entries:
            for entry in entries:
                slot = _parse_slot_index(entry.name, cap)
                if slot is None:
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode) and _is_claimed(st):
                    claimed.append((st.st_mtime_ns, slot))
    except OSError:
        return None
    claimed.sort()
    for _, slot in claimed:
        try:
            fd = open_private_file(slots / f"slot-{slot}.lock", create=False)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not _is_claimed(os.fstat(fd)):
                os.close(fd)
                continue
            os.utime(fd, (0, 0))
        except BlockingIOError:
            os.close(fd)
            continue
        except BaseException:
            os.close(fd)
            raise
        return SlotLease(slot=slot, cap=cap, wait_ms=0, _fd=fd)
    return None


def take_worker(state_root: Path, cap: int) -> SlotLease | None:
    """Take a worker slot for this process, preferring claimed slots, and end its claim."""
    from agentkit.helper._slots import try_acquire_slot

    slots = state_root / "workers"
    if cap > 0:
        lease = _take_claimed(slots, cap)
        if lease is not None:
            return lease
    lease = try_acquire_slot(slots, cap)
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
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "must be a regular file", str(path))
        if _is_claimed(st):
            return None
        fd = open_private_file(path, create=False)
    except FileNotFoundError:
        try:
            fd = os.open(path, flags, 0o600)
        except FileExistsError:
            return None
        try:
            return os.fstat(fd).st_mtime_ns
        finally:
            os.close(fd)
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
        slot_path = slots / f"slot-{slot}.lock"
        try:
            mtime_ns = _claim(slot_path)
            any_usable = True
            if mtime_ns is not None:
                claimed.append((slot, mtime_ns))
        except OSError as exc:
            if not _is_skippable_slot_error(slot_path, exc):
                for claimed_slot, claimed_mtime in claimed:
                    release_claim(state_root, claimed_slot, claimed_mtime)
                raise
            last_err = exc
    if not claimed and not any_usable and last_err is not None:
        raise last_err
    return claimed


def claim_workers(state_root: Path, cap: int, wanted: int) -> int:
    """Claim up to `wanted` free worker slots for workers that start now.

    The modification time of a slot file is the time of its claim.
    """
    return len(claim_slots(state_root, cap, wanted))


def release_claim(state_root: Path, slot: int, claimed_mtime_ns: int) -> bool:
    """Clear a slot claim if this claim is still active and unlocked."""
    if slot < 0 or claimed_mtime_ns <= 0:
        return False
    slots = state_root / "workers"
    try:
        if not stat.S_ISDIR(os.lstat(slots).st_mode):
            return False
        fd = open_private_file(slots / f"slot-{slot}.lock", create=False)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.fstat(fd).st_mtime_ns == claimed_mtime_ns:
            os.utime(fd, (0, 0))
            return True
    except OSError:
        pass
    finally:
        os.close(fd)
    return False
