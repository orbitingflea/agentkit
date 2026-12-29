"""Platform-neutral single-loop REST thread-name reconciler (`NameSync`)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import agentkit.chat._names_ledger as led
import agentkit.chat._names_model as m
import agentkit.chat._names_thread as nt
from agentkit.chat._names_model import EntryView, LedgerState, Limits

__all__ = ["EntryView", "Limits", "NameSync"]
logger = logging.getLogger(__name__)
_MAX_SKEW = 1.0
_ERR = object()
_ReadyFn = Callable[[], Awaitable[Any]] | None
_S = nt.NameState
_P = m.ParkReason | None
_IW = nt.InflightWrite
_W = _IW | None
_Port = m.NamePort
_Fn = Callable[..., Any]
_MutFn = Callable[[_S, bool, float], tuple[_S, bool]]
_B = bool


@dataclass(slots=True, eq=False)
class _Entry:
    st: _S
    parked: float | None = None
    read_at: float = 0.0
    dgen: int = 0
    adopting: bool = False
    io_n: int = 0
    patching: bool = False
    task: asyncio.Task[None] | None = None
    wake: asyncio.Event | None = None


def _log(key: str, out: object) -> None:
    d = getattr(out, "detail", "") or getattr(out, "error", "") or out
    k = out.kind if isinstance(out, m.WriteRefused) else ""
    if isinstance(out, m.Forbidden) or k == "forbidden":
        logger.warning("Cannot rename thread %s: %s", key, d)
    elif isinstance(out, (m.ReadFailed, m.WriteUnclear)) or k == "error":
        op = "read" if isinstance(out, m.ReadFailed) else "rename"
        logger.warning("Failed to %s thread %s: %s", op, key, d)


class NameSync:
    """Platform-neutral single-loop REST thread-name reconciler."""

    def __init__(
        self,
        codec: m.NameCodec,
        source: m.TitleSource,
        *,
        limits: Limits | None = None,
        data_dir: str | Path | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        reconcile_status: bool = False,
    ) -> None:
        lim = limits or Limits()
        self._source, self._clock, self._lim = source, clock, lim
        self._reconcile, self._gen, self._stopping = reconcile_status, 0, False
        self._auto = nt.NameAutomaton(lim, codec)
        self._ledger, self._ld = led.Ledger(data_dir), LedgerState()
        self._pacer = led.Pacer(
            lim.pacer_rate, lim.pacer_burst, clock=clock, sleep=sleep
        )
        self._lock, self._persist_lock = threading.Lock(), threading.Lock()
        self._entries: dict[str, _Entry] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._port: _Port | None = None
        self._ready: _ReadyFn = None

    @property
    def limits(self) -> Limits:
        return self._lim

    def now(self) -> float:
        return self._clock()

    def entry_keys(self) -> set[str]:
        with self._lock:
            return set(self._entries)

    def has_entry(self, key: str) -> bool:
        with self._lock:
            return key in self._entries

    def wants(self, key: str) -> bool:
        with self._lock:
            return (e := self._entries.get(key)) is not None and e.st.badge is not None

    def is_busy(self, key: str) -> bool:
        with self._lock:
            e = self._entries.get(key)
            return e is not None and (e.adopting or e.io_n > 0)

    def inspect(self, key: str) -> EntryView | None:
        with self._lock:
            if (e := self._entries.get(key)) is None:
                return None
            s, ld = e.st, self._ld
            u, p = ld.unclear_retry_at.get(key, 0.0), ld.patch_retry_at.get(key, 0.0)
            live = e.task is not None and not e.task.done()
            a = (s.badge, tuple(ld.slots.get(key, ())), u, p, s.patch_backoff, s.park)
            b = (s.need_read, s.need_write, s.sleep_until, e.adopting, live)
            return EntryView(*a, *b)

    def _due(self, k: str, st: _S, read_at: float = 0.0) -> float:
        ld = self._ld
        ra = max(ld.unclear_retry_at.get(k, 0.0), ld.global_retry_at, read_at)
        pa = max(ld.patch_retry_at.get(k, 0.0), ld.global_retry_at)
        return st.next_read_at(ra, pa)

    def _init_st(self, nr: bool = True, nw: bool = True, park: _P = None) -> _S:
        b, bs = ("", self._clock()) if self._reconcile else (None, -math.inf)
        return _S(b, bs, need_read=nr, need_write=nw, park=park)

    def _mut(self, k: str, fn: _MutFn, mk: _B = True, des: _B = False) -> tuple[_B, _P]:
        with self._lock:
            new = mk and k not in self._entries
            e = self._entries.get(k)
            if e is None:
                if not mk:
                    return False, None
                e = self._entries.setdefault(k, _Entry(self._init_st()))
            nxt, poke = fn(e.st, new, self._clock())
            mut = nxt is not e.st
            e.st, e.dgen = nxt, e.dgen + int(des and mut)
            e.parked = None if nxt.park is None else e.parked
            park, kick = nxt.park, poke or (new and self._due(k, nxt) < math.inf)
        if kick:
            self._notify(k)
        return (new and des) or mut, park

    def desire(self, key: str, badge: str) -> bool:
        return self._mut(key, lambda s, _, n: s.on_desire(badge, n), des=True)[0]

    def desire_if_absent(self, key: str, badge: str) -> bool:
        return self._mut(key, lambda s, c, n: s.on_desire(badge, n, not c), des=True)[0]

    def title_changed(self, key: str) -> None:
        if park := self._mut(key, lambda s, _, n: s.on_title(n), des=True)[1]:
            logger.info("Thread %s title deferred: %s", key, park)

    def wake(self, key: str) -> None:
        self._mut(key, lambda s, _, _n: s.on_activity(sync=False), mk=False)

    def thread_update(self, key: str, *, archived: bool | None = None) -> None:
        self._mut(key, lambda s, _, _n: s.on_thread_update(archived=archived))

    def created(self, key: str, initial_name: str) -> None:
        d = self._reconcile and bool(self._auto.codec.split(initial_name, True)[0])
        with self._lock:
            if (e := self._entries.get(key)) is None:
                self._entries[key] = _Entry(self._init_st(d, d))
            else:
                s = e.st
                nr, nw = s.need_read or d, s.need_write or d
                st = replace(s, park=None, write_gen=s.write_gen + 1, need_read=nr)
                e.st, e.parked = replace(st, need_write=nw), None
        if d:
            self._notify(key)

    def park(
        self,
        key: str,
        reason: m.ParkReason,
        *,
        if_exists: _B = False,
        at: float | None = None,
    ) -> None:
        ts, kick = self._clock() if at is None else at, False
        with self._lock:
            e = self._entries.get(key)
            if not if_exists:
                if e is None:
                    self._entries[key] = _Entry(self._init_st(False, False, reason), ts)
                elif e.st.park != reason:
                    e.st, e.parked = replace(e.st, park=reason), ts
            elif e and e.st.park is None and (e.parked is None or e.parked < ts):
                kick = e.st.need_read or self._ld.unclear_retry_at.get(key, 0.0) > ts
                e.st, e.parked = replace(e.st, park=reason, need_read=kick), ts
        if kick:
            self._notify(key)

    def on_active(self, key: str, *, at: float | None = None) -> None:
        ts = self._clock() if at is None else at
        with self._lock:
            e = self._entries.setdefault(key, _Entry(self._init_st()))
            if e.st.park in nt.UNPARK_REASONS:
                if e.parked is not None and e.parked >= ts:
                    return
                e.parked = None
            st, poke = e.st.on_activity(sync=True)
            e.st = replace(st, need_write=True)
        if poke:
            self._notify(key)

    def start(self, port: m.NamePort, *, wait_ready: _ReadyFn = None) -> None:
        now = self._clock()
        self._ledger.acquire()
        try:
            ld, loop = self._ledger.load(now, self._lim), asyncio.get_running_loop()
            with self._lock:
                self._gen, self._stopping, self._ld = self._gen + 1, False, ld
                self._loop, self._port, self._ready = loop, port, wait_ready
                for k in {*ld.slots, *ld.unclear_retry_at, *ld.patch_retry_at}:
                    u = ld.unclear_retry_at.get(k, 0.0) > now
                    e = self._entries.setdefault(k, _Entry(self._init_st(u, u)))
                    if u:
                        e.st = replace(e.st, need_read=True, need_write=True)
                es = self._entries
                kick = [k for k, e in es.items() if self._due(k, e.st) < math.inf]
        except BaseException:
            self._ledger.release()
            raise
        for k in kick:
            self._kick(k)

    async def stop(self) -> None:
        loop, tasks = asyncio.get_running_loop(), []
        with self._lock:
            self._stopping, port = True, self._port
            self._loop = self._port = self._ready = None
            for e in self._entries.values():
                t, e.task, e.wake = e.task, None, None
                if t is not None and not t.done():
                    if not e.patching:
                        t.cancel()
                    if t.get_loop() is loop:
                        tasks.append(t)
        cancelled: asyncio.CancelledError | None = None
        try:
            cancelled = await led.gather_tasks(tasks)
            with self._lock:
                self._gen += 1
            if callable(close_port := getattr(port, "close", None)):
                close_port()
            if self._ledger.is_locked:
                try:
                    await led.thread_io(self._persist, None)
                except asyncio.CancelledError as exc:
                    cancelled = exc
        finally:
            with self._lock:
                self._entries.clear()
                self._stopping, self._ld = False, LedgerState()
            self._ledger.release()
        if cancelled is not None:
            raise cancelled

    def _alive(self, k: str, e: _Entry, g: int) -> bool:
        return not self._stopping and self._gen == g and self._entries.get(k) is e

    def _stale(self, k: str, e: _Entry, g: int, dg: int, *, lock: bool = False) -> bool:
        if lock:
            with self._lock:
                return self._stale(k, e, g, dg)
        return not self._alive(k, e, g) or e.st.need_read or e.dgen != dg

    def _notify(self, k: str) -> None:
        with self._lock:
            loop, g = self._loop, self._gen
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._kick, k, g)

    def _kick(self, k: str, g: int | None = None) -> None:
        with self._lock:
            e, p = self._entries.get(k), self._port
            cur, stop = self._gen, self._stopping
        if e is None or p is None or stop or g not in (None, cur):
            return
        if e.task is None or e.task.done() or e.wake is None:
            e.wake = asyncio.Event()
            e.task = asyncio.get_running_loop().create_task(self._drive(k, e, p, cur))
        else:
            e.wake.set()

    def _persist(self, gen: int | None) -> None:
        with self._persist_lock:
            with self._lock:
                if not self._ledger.is_locked or (gen is not None and self._gen != gen):
                    return
                clamped = led.clamp_ledger(self._ld, self._clock(), self._lim)
            self._ledger.save(clamped)

    async def _io(
        self, e: _Entry, fn: _Fn, *a: Any, u: _B = False, tag: str = ""
    ) -> Any:
        with self._lock:
            e.io_n += 1
        try:
            return await led.thread_io(fn, *a, uncond=u)
        except Exception:
            if not tag:
                raise
            logger.warning("Failed %s", tag, exc_info=True)
            return _ERR
        finally:
            with self._lock:
                e.io_n -= 1

    async def _src(self, e: _Entry, op: str, k: str, t: str, u: _B = True) -> Any:
        fn = getattr(self._source, f"{op}_title_shown")
        return await self._io(e, fn, k, t, u=u, tag=f"{op} {k}")

    async def _save(self, e: _Entry, g: int, u: _B = False, tag: str = "persist") -> _B:
        if self._ledger.path is None:
            return False
        await self._io(e, self._persist, g, u=u, tag=tag)
        return True

    def _bo(
        self, k: str, e: _Entry, nr: _B = False, nw: _B = False, rt: _B = False
    ) -> None:
        d, bo = self._auto.backoff(e.st.patch_backoff)
        s, until = e.st, self._clock() + d
        nr2, nw2 = s.need_read or nr, s.need_write or nw
        e.st = replace(s, need_read=nr2, need_write=nw2, patch_backoff=bo)
        if rt:
            self._ld.patch_retry_at[k] = max(self._ld.patch_retry_at.get(k, 0.0), until)
        e.read_at = max(e.read_at, until)

    async def _snap(
        self, k: str, e: _Entry, g: int, nr: _B = False, nw: _B = False
    ) -> tuple[_S | None, int, nt.Snap]:
        with self._lock:
            if not self._alive(k, e, g):
                return None, 0, None
            ss, dg = e.st, e.dgen
        sn = await self._io(e, self._source.snapshot, k, tag=f"snapshot {k}")
        if sn is not _ERR:
            return ss, dg, sn
        with self._lock:
            self._bo(k, e, nr, nw)
        return None, 0, None

    def _plan(self, k: str, e: _Entry, live: str, ss: _S, sn: nt.Snap) -> _W:
        ld = self._ld
        rt = max(ld.patch_retry_at.get(k, 0.0), ld.global_retry_at)
        sl, now = ld.slots.get(k, ()), self._clock()
        e.st, w = self._auto.plan_write(e.st, live, ss, sn, sl, now, rt)
        return w

    async def _drive(self, k: str, e: _Entry, p: m.NamePort, g: int) -> None:
        if self._ready is not None:
            await self._ready()
        while (wake := e.wake) is not None:
            with self._lock:
                if not self._alive(k, e, g):
                    return
                wake.clear()
                due, now = self._due(k, e.st, e.read_at), self._clock()
            if due == math.inf:
                return
            if due > now:
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(due - now):
                        await wake.wait()
                continue
            await self._pacer.acquire()
            with self._lock:
                if not self._alive(k, e, g):
                    return
                if self._due(k, e.st, e.read_at) > self._clock():
                    continue
                e.st, gw = e.st.begin_read()
            await self._step(k, e, p, g, gw)

    async def _step(self, k: str, e: _Entry, p: m.NamePort, g: int, gw: int) -> None:
        out, ss, dg, sn = await p.read(k), None, 0, None
        if isinstance(out, m.Live) or (isinstance(out, m.Archived) and out.name):
            ss, dg, sn = await self._snap(k, e, g, nr=True)
            if ss is None:
                return
        with self._lock:
            if not self._alive(k, e, g):
                return
            prev = e.st.park
            e.st, effs, live = self._auto.on_read(e.st, out, gw, sn)
            if e.st.park != prev:
                e.parked = self._clock() if e.st.park is not None else None
        _log(k, out)
        if effs:
            eff = effs[0]
            if eff.kind == "sleep":
                u = self._clock() + eff.delay
                e.read_at = max(e.read_at, u)
                if eff.is_global:
                    with self._lock:
                        self._ld.global_retry_at = max(self._ld.global_retry_at, u)
                    await self._save(e, g)
                return
            if eff.kind == "adopt":
                with self._lock:
                    e.adopting = True
                try:
                    await self._source.adopt(k, eff.text)
                except Exception:
                    logger.warning("Failed adopt %s", k, exc_info=True)
                    with self._lock:
                        self._bo(k, e, nr=True)
                    return
                finally:
                    with self._lock:
                        e.adopting = False
            else:
                res = await self._src(e, "confirm", k, eff.text, u=False)
                if res is _ERR and sn is not None and len(sn.title_shown) > 1:
                    with self._lock:
                        self._bo(k, e, nr=True)
                    return
        if live is None:
            return
        if effs or ss is None:
            ss, dg, sn = await self._snap(k, e, g, nw=True)
            if ss is None:
                return
        with self._lock:
            if not self._alive(k, e, g) or self._plan(k, e, live, ss, sn) is None:
                return
        await self._pacer.acquire()
        with self._lock:
            w = None if self._stale(k, e, g, dg) else self._plan(k, e, live, ss, sn)
        if w is not None:
            await self._patch(k, e, p, g, w, dg)

    async def _patch(
        self, k: str, e: _Entry, p: _Port, g: int, w: _IW, dg: int
    ) -> None:
        rec = res = saved = bo = False
        exc_c: asyncio.CancelledError | None = None
        try:
            if w.added:
                fn = self._source.record_title_shown
                rec = await self._io(e, fn, k, w.base, u=True)
            with self._lock:
                if not self._stale(k, e, g, dg):
                    led.reserve_slot(self._ld, self._lim, k, w.slot, w.started_at)
                    res = True
            if res:
                saved = await self._save(e, g, tag="")
            with self._lock:
                skew = abs(self._clock() - w.started_at) > _MAX_SKEW
                e.patching = res and not self._stale(k, e, g, dg) and not skew
                bo = res and skew
        except asyncio.CancelledError as exc:
            exc_c = exc
        except Exception:
            logger.warning("Failed prepare write %s", k, exc_info=True)
            bo = True
        if not e.patching:
            if rec:
                await self._src(e, "unrecord", k, w.base)
            with self._lock:
                if res:
                    led.release_slot(self._ld, self._lim, k, w.slot)
                if bo:
                    self._bo(k, e, nw=True, rt=True)
            if saved and exc_c is None:
                await self._save(e, g)
            if exc_c is not None:
                raise exc_c
            return
        try:
            r = await p.write(
                k, w.target, is_stale=lambda: self._stale(k, e, g, dg, lock=True)
            )
            done = self._clock()
            with self._lock:
                prev, sl = e.st.park, self._ld.slots.get(k, ())
                e.st, effs = self._auto.on_write(e.st, w, r, sl, done)
                if e.st.park is not None and e.st.park != prev:
                    e.parked = done
            _log(k, r)
            persist = False
            for eff in effs:
                if eff.kind in ("confirm", "unrecord"):
                    out_io = await self._src(e, eff.kind, k, eff.text)
                    if eff.kind == "confirm" and out_io is _ERR:
                        with self._lock:
                            e.st = replace(e.st, need_read=True)
                else:
                    with self._lock:
                        led.release_slot(self._ld, self._lim, k, eff.slot, eff, done)
                    persist = True
            if persist:
                await self._save(e, g, u=True)
        finally:
            e.patching = False
