"""Slots that limit the worker processes of a state folder."""

from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

from agentkit._slots import SlotLease, open_private_file

# How long a claimed worker slot waits for its worker. hooks-rs/helper/src/io.rs has the same value.
CLAIM_S = 30.0


def take_worker(state_root: Path, cap: int) -> SlotLease | None:
    """Take a worker slot for this process, and end the claim on it."""
    from agentkit.helper._slots import try_acquire_slot

    slots = state_root / "workers"
    lease = try_acquire_slot(slots, cap)
    if lease is not None and lease.slot >= 0:
        os.utime(slots / f"slot-{lease.slot}.lock", (0, 0))
    return lease


def _is_claimed(st: os.stat_result) -> bool:
    return 0 <= time.time() - st.st_mtime < CLAIM_S


def _claim(path: Path) -> bool:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC
    try:
        os.close(os.open(path, flags, 0o600))
        return True
    except FileExistsError:
        pass
    # Do not lock a claimed slot, because its worker can need it at this moment.
    if _is_claimed(os.lstat(path)):
        return False
    fd = open_private_file(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if _is_claimed(os.fstat(fd)):
            return False
        os.utime(fd)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def claim_workers(state_root: Path, cap: int, wanted: int) -> int:
    """Claim up to `wanted` free worker slots for workers that start now.

    The modification time of a slot file is the time of its claim.
    """
    if cap == 0:
        return wanted
    slots = state_root / "workers"
    slots.mkdir(mode=0o700, parents=True, exist_ok=True)
    claimed = 0
    for slot in range(cap):
        if claimed == wanted:
            break
        claimed += _claim(slots / f"slot-{slot}.lock")
    return claimed
