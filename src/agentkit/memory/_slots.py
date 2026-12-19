"""Fixed-file nonblocking flock concurrency slots."""

from __future__ import annotations

import errno
import fcntl
import os
import random
import stat
import time
from dataclasses import dataclass
from pathlib import Path

from agentkit.memory._locks import _open_rw_file

__all__ = ["SlotLease", "acquire_slot_blocking"]


@dataclass
class SlotLease:
    """Active or exempt concurrency slot lease; call `release()` in `finally`."""

    slot: int
    wait_ms: int
    _fd: int | None

    def release(self) -> None:
        """Idempotently unlock and close the slot lock file descriptor."""
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN | fcntl.LOCK_NB)
        finally:
            os.close(fd)


def _ensure_slots_dir(slots_dir: Path) -> None:
    if slots_dir.is_symlink():
        raise OSError(
            errno.ELOOP, "slots directory cannot be a symlink", str(slots_dir)
        )
    slots_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if slots_dir.is_symlink():
        raise OSError(
            errno.ELOOP, "slots directory cannot be a symlink", str(slots_dir)
        )
    st = os.lstat(slots_dir)
    if not stat.S_ISDIR(st.st_mode):
        raise OSError(errno.ENOTDIR, "slots path is not a directory", str(slots_dir))
    os.chmod(slots_dir, 0o700)


def acquire_slot_blocking(
    slots_dir: Path,
    cap: int,
    *,
    poll_interval: float = 0.5,
) -> SlotLease:
    """Poll `slot-0.lock..slot-(cap-1).lock` until an exclusive nonblocking flock succeeds."""
    if cap <= 0:
        return SlotLease(slot=-1, wait_ms=0, _fd=None)
    interval = max(0.01, float(poll_interval))
    _ensure_slots_dir(slots_dir)
    flags = (
        os.O_CREAT
        | os.O_RDWR
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    t0 = time.monotonic()
    while True:
        last_err: OSError | None = None
        usable = 0
        for i in range(cap):
            lock_path = slots_dir / f"slot-{i}.lock"
            try:
                fd = _open_rw_file(lock_path, flags)
            except OSError as exc:
                last_err = exc
                continue
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise OSError(
                        errno.EINVAL,
                        "slot lock must be a regular file",
                        str(lock_path),
                    )
                if (st.st_mode & 0o600) != 0o600:
                    os.fchmod(fd, 0o600)
                usable += 1
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            except OSError as exc:
                os.close(fd)
                last_err = exc
                continue
            except BaseException:
                os.close(fd)
                raise
            wait_ms = max(0, int((time.monotonic() - t0) * 1000))
            return SlotLease(slot=i, wait_ms=wait_ms, _fd=fd)
        if usable == 0 and last_err is not None:
            raise last_err
        time.sleep(interval * random.uniform(0.8, 1.2))
