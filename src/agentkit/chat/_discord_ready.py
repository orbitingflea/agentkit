"""Discord READY snapshot, failed-guild retry, inactive reconcile, and slash-command sync."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any, NamedTuple

import agentkit.chat._discord_catchup as cu
from agentkit.chat._discord_directory import ThreadIndex
from agentkit.chat._discord_events import ReconcileInactiveEvent, SyncEvent
from agentkit.chat._discord_ingest import QueueItem, ThreadIngest
from agentkit.chat._discord_loop import LoopBridge
from agentkit.chat._discord_names import (
    THREAD_CHANNEL_TYPES,
    Place,
    has_status_prefix,
    type_value,
)
from agentkit.chat._discord_settings import DiscordSettings
from agentkit.chat._names import NameSync

if TYPE_CHECKING:
    from agentkit.chat._core import Core
    from agentkit.chat._types import Thread

logger = logging.getLogger("agentkit.chat.discord")


class _Snap(NamedTuple):
    active: set[str]
    known: set[str]
    sync_targets: list[tuple[str, Any]]
    inactive_open: list[tuple[str, str]]


class ReadySync:
    """Composed READY reconciler: never cancels an in-flight `guild.active_threads()`."""

    __slots__ = (
        "_bridge",
        "_cmd_task",
        "_cmd_tree",
        "_index",
        "_ingest",
        "_names",
        "_ready_idle",
        "_ready_in_flight",
        "_retry_sleep",
        "_retry_task",
        "_settings",
        "_synced_guilds",
    )

    def __init__(
        self,
        settings: DiscordSettings,
        index: ThreadIndex,
        names: NameSync,
        bridge: LoopBridge,
        ingest: ThreadIngest,
    ) -> None:
        self._settings, self._index = settings, index
        self._names, self._bridge, self._ingest = names, bridge, ingest
        self._synced_guilds: set[int] = set()
        self.reset()

    def reset(self, *, command_tree: Any = None) -> None:
        self._ready_in_flight = 0
        self._ready_idle = asyncio.Event()
        self._ready_idle.set()
        self._retry_task: asyncio.Task[None] | None = None
        self._retry_sleep: asyncio.Task[None] | None = None
        self._cmd_tree, self._cmd_task = command_tree, None
        self._synced_guilds.clear()

    async def wait_ready(self, client: Any) -> None:
        await client.wait_until_ready()
        await asyncio.sleep(0)
        await self._ready_idle.wait()

    def _stale(self, ep: int) -> bool:
        return self._ingest.stopping or ep != self._ingest.epoch

    async def aclose(self) -> None:
        self._cmd_tree = None
        if self._retry_sleep is not None and not self._retry_sleep.done():
            self._retry_sleep.cancel()
        tasks = [t for t in (self._retry_task, self._cmd_task) if t and not t.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._retry_task = self._cmd_task = None

    async def handle_ready(self) -> None:
        core, client = self._index.core, self._bridge.client
        if self._ingest.stopping or core is None or client is None:
            return
        ep, mono, wall = (
            self._ingest.consume_ready_epoch(),
            time.monotonic(),
            self._names.now(),
        )
        self._ready_in_flight += 1
        self._ready_idle.clear()
        pending: list[QueueItem] = []
        failed: list[int] = []
        try:
            pre_keys = self._names.entry_keys()
            merged, all_ok, seen = _Snap(set(), set(), [], []), True, set()
            for guild in client.guilds:
                if guild.id not in self._settings.guild_ids:
                    continue
                seen.add(guild.id)
                try:
                    snap = await self._snapshot_guild(core, guild)
                except Exception:
                    all_ok = False
                    failed.append(guild.id)
                    logger.exception(
                        "Failed to reconcile Discord threads for guild %s", guild.id
                    )
                    continue
                merged.active.update(snap.active)
                merged.known.update(snap.known)
                merged.sync_targets.extend(snap.sync_targets)
                merged.inactive_open.extend(snap.inactive_open)
            all_ok = all_ok and seen == self._settings.guild_ids
            if self._stale(ep):
                return
            pending = self._publish(ep, mono, wall, merged, pre_keys, all_ok)
        finally:
            self._ready_in_flight -= 1
            if self._ready_in_flight == 0:
                self._ready_idle.set()
        self._start_command_sync()
        if failed and not self._stale(ep):
            if self._retry_sleep is not None and not self._retry_sleep.done():
                self._retry_sleep.cancel()
            prev = self._retry_task
            self._retry_task = asyncio.get_running_loop().create_task(
                self._retry_guilds(ep, failed, prev)
            )
        if pending and not self._stale(ep):
            await asyncio.gather(*((it.settled or it.done).wait() for it in pending))
            dones = [
                d
                for it in pending
                if isinstance(it.ev, SyncEvent)
                for d in it.dispatch_dones
            ]
            if dones:
                await asyncio.gather(*(d.wait() for d in dones))

    def _publish(
        self,
        ep: int,
        mono: float,
        wall: float,
        snap: _Snap,
        pre_keys: set[str],
        all_ok: bool,
    ) -> list[QueueItem]:
        archived = self._ingest.recently_archived(mono)
        pending: list[QueueItem] = []
        seen_sync: set[int] = set()
        for proj, live in snap.sync_targets:
            key = str(live.id)
            if live.id in seen_sync or key in archived:
                continue
            seen_sync.add(live.id)
            if self._settings.reconcile_status and has_status_prefix(live.name):
                self._names.desire_if_absent(key, "")
            ev = SyncEvent(ep, mono, proj, live.id, live)
            pending.append(self._ingest.enqueue(live.id, ev))
        seen_inact: set[int] = set()
        for proj, key in snap.inactive_open:
            tid = int(key)
            if tid not in seen_inact and tid not in seen_sync:
                seen_inact.add(tid)
                rec = ReconcileInactiveEvent(ep, mono, proj, key)
                pending.append(self._ingest.enqueue(tid, rec))
        active = snap.active - archived
        for key in active:
            self._names.on_active(key, at=wall)
        base = (snap.known | pre_keys) if all_ok else snap.known
        for key in base - active - self._ingest.recently_active(mono):
            self._names.park(key, "archived", if_exists=True, at=wall)
        return pending

    async def _sleep_retry(self, delay: float) -> None:
        sleep = self._retry_sleep = asyncio.create_task(asyncio.sleep(delay))
        try:
            await sleep
        except asyncio.CancelledError:
            if (cur := asyncio.current_task()) is not None and cur.cancelling():
                sleep.cancel()
                raise
        finally:
            if self._retry_sleep is sleep:
                self._retry_sleep = None

    async def _retry_guilds(
        self, ep: int, failed: list[int], prev: asyncio.Task[None] | None
    ) -> None:
        if prev is not None and not prev.done():
            with contextlib.suppress(BaseException):
                await prev
        remaining, attempt = list(dict.fromkeys(failed)), 0
        try:
            while remaining and not self._stale(ep):
                delay = min(cu.RETRY_BASE * (2.0 ** min(attempt, 20)), cu.RETRY_MAX)
                attempt += 1
                await self._sleep_retry(delay)
                core, client = self._index.core, self._bridge.client
                if self._stale(ep) or core is None or client is None:
                    return
                nxt: list[int] = []
                for gid in remaining:
                    if self._stale(ep):
                        return
                    guild = next((g for g in client.guilds if g.id == gid), None)
                    if guild is None:
                        continue
                    mono, wall = time.monotonic(), self._names.now()
                    try:
                        snap = await self._snapshot_guild(core, guild)
                    except Exception:
                        logger.exception(
                            "Failed to reconcile Discord threads for guild %s", gid
                        )
                        nxt.append(gid)
                        continue
                    if self._stale(ep):
                        return
                    self._publish(ep, mono, wall, snap, set(), False)
                attempt = 0 if len(nxt) < len(remaining) else attempt
                remaining = nxt
        finally:
            if self._retry_task is asyncio.current_task():
                self._retry_task = None

    async def _snapshot_guild(self, core: Core, guild: Any) -> _Snap:
        snaps: list[tuple[str, Place, list[Thread]]] = []
        for ch in guild.channels:
            place = (guild.id, ch.id)
            proj = self._index.channel_project(*place)
            ts = await asyncio.to_thread(
                self._index.load_project_threads, core, proj, place
            )
            snaps.append((proj, place, ts))
        active = await guild.active_threads()
        active_ids = {str(t.id) for t in active}
        known_map = {t.key: p for p, _, ts in snaps for t in ts}
        inactive = [
            (p, t.key)
            for p, _, ts in snaps
            for t in ts
            if t.key not in active_ids and t.status == "open"
        ]
        targets, active_keys = [], set()
        for live in active:
            if (proj := known_map.get(key := str(live.id))) is None:
                continue
            active_keys.add(key)
            if type_value(getattr(live, "type", None)) in THREAD_CHANNEL_TYPES:
                targets.append((proj, live))
        return _Snap(active_keys, set(known_map), targets, inactive)

    def _start_command_sync(self) -> None:
        tree = self._cmd_tree
        if (
            tree is None
            or (self._cmd_task is not None and not self._cmd_task.done())
            or self._synced_guilds.issuperset(self._settings.guild_ids)
        ):
            return
        self._cmd_task = asyncio.get_running_loop().create_task(
            self._sync_commands(tree)
        )

    async def _sync_commands(self, tree: Any) -> None:
        import discord

        try:
            for gid in sorted(set(self._settings.guild_ids) - self._synced_guilds):
                if self._ingest.stopping:
                    return
                try:
                    await tree.sync(guild=discord.Object(id=gid))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Failed to sync Discord slash commands for guild %s", gid
                    )
                else:
                    self._synced_guilds.add(gid)
        finally:
            if self._cmd_task is asyncio.current_task():
                self._cmd_task = None
