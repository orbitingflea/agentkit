"""Durable v2 name reconciler ledger (`names.json`), GCRA pacer, and I/O helpers."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import logging
import math
import os
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

from agentkit.chat._fsio import atomic_write_text
from agentkit.chat._names_model import LedgerState, Limits
from agentkit.chat._names_thread import Effect
from agentkit.chat._validate import check_seconds, positive_int

logger = logging.getLogger(__name__)
_T = TypeVar("_T")
_Task = asyncio.Task[Any]
_Cancel = asyncio.CancelledError | None


def _num(val: object, default: float) -> float:
    ok = not isinstance(val, bool) and isinstance(val, (int, float))
    return float(val) if ok and math.isfinite(val) else default


def _fmap(raw: object) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    return {
        k: t for k, v in raw.items() if isinstance(k, str) and (t := _num(v, 0.0)) > 0
    }


def clamp_ledger(st: LedgerState, now: float, lim: Limits) -> LedgerState:
    lo = now - lim.window
    hi_s = now + max(lim.unclear_window, lim.io_timeout + lim.slot_pad)
    hi_u, hi_r = now + lim.unclear_window, now + max(lim.window, 3600.0)
    g = min(st.global_retry_at, hi_r) if st.global_retry_at > now else -math.inf
    slots = {
        k: live
        for k, ts in st.slots.items()
        if (live := sorted(min(t, hi_s) for t in ts if t >= lo)[-lim.cap :])
    }
    unc = {k: min(t, hi_u) for k, t in st.unclear_retry_at.items() if t > now}
    pat = {k: min(t, hi_r) for k, t in st.patch_retry_at.items() if t > now}
    return LedgerState(g, slots, unc, pat)


def reserve_slot(ld: LedgerState, lim: Limits, k: str, slot: float, at: float) -> None:
    kept = [t for t in ld.slots.get(k, ()) if t > at - lim.window]
    ld.slots[k] = sorted([*kept, slot])[-lim.cap :]
    ld.unclear_retry_at[k] = max(ld.unclear_retry_at.get(k, 0.0), slot)


def release_slot(
    ld: LedgerState,
    lim: Limits,
    k: str,
    slot: float,
    eff: Effect | None = None,
    done: float = 0.0,
) -> None:
    commit = eff is not None and eff.kind == "commit"
    if (cur := ld.slots.get(k)) is not None:
        with contextlib.suppress(ValueError):
            cur.remove(slot)
        if not cur and not commit:
            ld.slots.pop(k, None)
    if commit and eff is not None:
        kept = [t for t in ld.slots.get(k, ()) if t > done - lim.window]
        ld.slots[k] = sorted([*kept, eff.until])[-lim.cap :]
        ld.unclear_retry_at.pop(k, None)
        ld.patch_retry_at.pop(k, None)
        return
    if ld.unclear_retry_at.get(k) == slot:
        ld.unclear_retry_at.pop(k, None)
    if eff is not None and eff.until > 0.0:
        if eff.is_global:
            ld.global_retry_at = max(ld.global_retry_at, eff.until)
        else:
            ld.patch_retry_at[k] = max(ld.patch_retry_at.get(k, 0.0), eff.until)


class Ledger:
    """Single-writer durable ledger (`names.json` v2) guarded by `names.lock`."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.path = None if data_dir is None else Path(data_dir) / "names.json"
        self._lock_path = (
            None if self.path is None else self.path.with_name("names.lock")
        )
        self._lock_fd: int | None = None
        self._io_lock = threading.Lock()

    @property
    def is_locked(self) -> bool:
        return self._lock_fd is not None

    def acquire(self) -> None:
        if self._lock_path is None or self._lock_fd is not None:
            return
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            msg = f"Another process holds the name reconciler lock: {self._lock_path}"
            raise RuntimeError(msg) from None
        except BaseException:
            os.close(fd)
            raise
        self._lock_fd = fd

    def release(self) -> None:
        fd, self._lock_fd = self._lock_fd, None
        if fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)

    def load(self, now: float, lim: Limits) -> LedgerState:
        if self.path is None or not self.path.exists():
            return LedgerState()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable name ledger %s: %s", self.path, exc)
            return LedgerState()
        if not isinstance(data, dict) or data.get("v") != 2:
            return LedgerState()
        rs = data.get("slots")
        slots = {
            k: [t for x in v if (t := _num(x, -math.inf)) != -math.inf]
            for k, v in (rs.items() if isinstance(rs, dict) else ())
            if isinstance(k, str) and isinstance(v, list)
        }
        g = _num(data.get("global_retry_at"), -math.inf)
        u, p = _fmap(data.get("unclear_retry_at")), _fmap(data.get("patch_retry_at"))
        return clamp_ledger(LedgerState(g, slots, u, p), now, lim)

    def save(self, st: LedgerState) -> None:
        if self.path is None:
            return
        g = 0.0 if st.global_retry_at == -math.inf else st.global_retry_at
        obj = {
            "v": 2,
            "global_retry_at": g,
            "slots": st.slots,
            "unclear_retry_at": st.unclear_retry_at,
            "patch_retry_at": st.patch_retry_at,
        }
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        with self._io_lock:
            atomic_write_text(self.path, text)


class Pacer:
    """GCRA token-bucket pacer shared across all threads (default 1 req/s, burst 5)."""

    def __init__(
        self,
        rate: float = 1.0,
        burst: int = 5,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        self._iv = 1.0 / check_seconds(rate, "pacer_rate", allow_zero=False)
        self._bw = (positive_int(burst, "pacer_burst") - 1) * self._iv
        self._clock, self._sleep = clock, sleep
        self._next = self._last = -math.inf

    async def acquire(self) -> None:
        now = self._clock()
        if self._last != -math.inf and now < self._last:
            self._next += now - self._last
        self._last, self._next = now, max(self._next, now - self._bw)
        wait, self._next = self._next - now, self._next + self._iv
        if wait > 0:
            await self._sleep(wait)


async def thread_io(fn: Callable[..., _T], *args: Any, uncond: bool = False) -> _T:
    """Run blocking `fn` off-loop while shielding executor completion on cancel."""
    fut = asyncio.get_running_loop().run_in_executor(None, fn, *args)
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        while not fut.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(fut)
        if uncond:
            return fut.result()
        raise


async def gather_tasks(tasks: Sequence[_Task]) -> _Cancel:
    """Await `tasks`, cancelling remaining ones across repeated cancellations."""
    cancelled: _Cancel = None
    while pending := [t for t in tasks if not t.done()]:
        try:
            await asyncio.gather(*pending, return_exceptions=True)
        except asyncio.CancelledError as exc:
            cancelled = exc
            for t in pending:
                t.cancel()
    return cancelled
