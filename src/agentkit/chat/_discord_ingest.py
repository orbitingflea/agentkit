"""Discord per-thread FIFO ingest, off-queue adopt, and shutdown drain."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import agentkit.chat._discord_catchup as cu
import agentkit.chat._discord_events as ev_mod
from agentkit.chat._bounded import BoundedDict
from agentkit.chat._discord_backfill import run_catchup
from agentkit.chat._discord_create import ThreadCreator
from agentkit.chat._discord_directory import ThreadIndex
from agentkit.chat._discord_loop import (
    DispatchQueue,
    LoopBridge,
    TypingLoops,
    drain_futures,
)
from agentkit.chat._discord_names import (
    has_status_prefix,
    strip_status_prefix,
    type_value,
)
from agentkit.chat._discord_settings import DiscordSettings
from agentkit.chat._discord_wire import (
    Inbound,
    close_thread_if_older,
    is_reply_to_agent,
)
from agentkit.chat._names import NameSync
from agentkit.chat._router import Ingested

DISPATCH_FAILED_NOTICE = "Failed to dispatch message to runtime."
BACKFILL_CONCURRENCY = 4
THREAD_SYNC_MAX = 4096

logger = logging.getLogger("agentkit.chat.discord")


@dataclass(slots=True)
class QueueItem:
    ev: ev_mod.ThreadEvent
    hinted: bool = False
    settled: asyncio.Event | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    dispatch_dones: list[asyncio.Event] = field(default_factory=list)


@dataclass(slots=True)
class _Worker:
    queue: deque[QueueItem] = field(default_factory=deque)
    task: asyncio.Task[None] | None = None
    backoff_wake: asyncio.Event | None = None


def _opt_int(val: object) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _finish(item: QueueItem) -> None:
    if item.settled is not None:
        item.settled.set()
    item.done.set()


class ThreadIngest:
    """Sole owner of gateway `epoch`, 3-scalar sync state, and per-thread FIFO queues."""

    __slots__ = (
        "_adopt_futs",
        "_bridge",
        "_creator",
        "_dispatch",
        "_epoch",
        "_ingest_futs",
        "_names",
        "_stopping",
        "_sync",
        "_unhandled_connect",
        "_workers",
        "backfill_sem",
        "index",
        "settings",
    )

    def __init__(
        self,
        settings: DiscordSettings,
        index: ThreadIndex,
        names: NameSync,
        bridge: LoopBridge,
        *,
        sync_max: int = THREAD_SYNC_MAX,
    ) -> None:
        self.settings, self.index = settings, index
        self._names, self._bridge = names, bridge
        self._creator: ThreadCreator | None = None
        self._sync: BoundedDict[int, cu.ThreadSyncState] = BoundedDict(sync_max)
        self._workers: dict[int, _Worker] = {}
        self._ingest_futs: dict[asyncio.Future[Ingested], Any] = {}
        self._adopt_futs: set[asyncio.Future[Any]] = set()
        self._dispatch = DispatchQueue(
            lambda: self.index.router, lambda: self.stopping, DISPATCH_FAILED_NOTICE
        )
        self.reset()

    def attach_creator(self, creator: ThreadCreator) -> None:
        self._creator = creator

    def reset(self) -> None:
        self._epoch, self._unhandled_connect, self._stopping = 1, False, False
        self._sync.clear()
        self._workers.clear()
        self._dispatch.clear()
        self._ingest_futs.clear()
        self._adopt_futs.clear()
        self.backfill_sem = asyncio.Semaphore(BACKFILL_CONCURRENCY)

    @property
    def client(self) -> Any:
        return self._bridge.client

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def stopping(self) -> bool:
        return self._stopping or self._bridge.is_stopping

    def mark_stopping(self) -> None:
        self._stopping = True

    def consume_ready_epoch(self) -> int:
        if self._unhandled_connect:
            self._unhandled_connect = False
            return self._epoch
        self._epoch += 1
        return self._epoch

    def sync_state(self, tid: int) -> cu.ThreadSyncState:
        return self._sync.get(tid, cu.ThreadSyncState())

    def set_sync(self, tid: int, st: cu.ThreadSyncState) -> None:
        self._sync[tid] = st

    def sync_keys(self) -> tuple[int, ...]:
        return tuple(self._sync)

    def mark_created(self, tid: int, epoch: int, mono: float) -> None:
        self._sync[tid] = self.sync_state(tid).mark_created(epoch, mono)

    def clear_sync_state(self) -> None:
        self._sync.clear()

    def recently_archived(self, mono: float) -> set[str]:
        return {
            str(tid)
            for tid, st in self._sync.items()
            if st.last_archived_mono > mono
            and st.last_archived_mono >= st.last_activity_mono
        }

    def recently_active(self, mono: float) -> set[str]:
        return {
            str(tid)
            for tid, st in self._sync.items()
            if st.last_activity_mono >= mono
            and st.last_activity_mono > st.last_archived_mono
        }

    def schedule_dispatch(self, thread: Any, ingested: Ingested) -> asyncio.Event:
        return self._dispatch.schedule(thread, ingested)

    def _clear_prefix(self, key: str, name: object) -> None:
        if (
            self.settings.reconcile_status
            and isinstance(name, str)
            and has_status_prefix(name)
        ):
            self._names.desire_if_absent(key, "")

    def enqueue(
        self, tid: int, ev: ev_mod.ThreadEvent, *, hinted: bool = False
    ) -> QueueItem:
        cur = self.sync_state(tid)
        if (nxt := cur.on_enqueue(ev)) != cur:
            self._sync[tid] = nxt
        settled = (
            asyncio.Event()
            if isinstance(ev, (ev_mod.SyncEvent, ev_mod.ReconcileInactiveEvent))
            else None
        )
        item = QueueItem(ev=ev, hinted=hinted, settled=settled)
        worker = self._workers.setdefault(tid, _Worker())
        worker.queue.append(item)
        if worker.backoff_wake is not None:
            worker.backoff_wake.set()
        if worker.task is None or worker.task.done():
            worker.task = asyncio.get_running_loop().create_task(
                self._run_worker(tid, worker)
            )
        return item

    async def handle_connect(self) -> None:
        self._epoch += 1
        self._unhandled_connect = True

    async def handle_message(self, message: Any) -> None:
        bot = getattr(self._bridge.client, "user", None)
        if self.stopping or self.index.core is None or bot is None:
            return
        ev = ev_mod.parse_message_event(
            message,
            bot.id,
            self.settings.guild_ids,
            self.settings.allowed_user_ids,
            self._epoch,
            time.monotonic(),
        )
        if ev is None:
            return
        item = self.enqueue(ev.queue_id, ev)
        await item.done.wait()
        if item.dispatch_dones:
            await asyncio.gather(*(d.wait() for d in item.dispatch_dones))

    async def handle_raw_thread_update(self, payload: Any) -> None:
        if self.stopping or self.index.core is None:
            return
        ev = ev_mod.parse_thread_update_event(
            payload, self.settings.guild_ids, self._epoch, time.monotonic()
        )
        if ev is None:
            return
        proj, key = self.index.channel_project(ev.guild_id, ev.parent_id), str(
            ev.thread_id
        )
        creating = self._creator is not None and self._creator.is_creating(ev.parent_id)
        eligible = (
            self.index.is_cached_hint_eligible(proj, key)
            or key in self._names.entry_keys()
        )
        hinted = ev.name is not None and not creating and eligible
        if hinted:
            self.index.remember_place(key, (ev.guild_id, ev.parent_id))
            self._names.thread_update(key, archived=ev.archived)
        await self.enqueue(ev.thread_id, ev, hinted=hinted).done.wait()

    def _discard_adopt(self, fut: asyncio.Future[Any]) -> None:
        self._adopt_futs.discard(fut)
        if not fut.cancelled():
            with contextlib.suppress(BaseException):
                fut.exception()

    async def adopt_rename(
        self, key: str, base: str, keep_shown: Sequence[str] = ()
    ) -> None:
        """Apply human rename directly via `Core.adopt_title` off-queue (Spec B2)."""
        if self.stopping or not self._bridge.is_running:
            raise asyncio.CancelledError
        core, place = self.index.core, self.index.place_of(key)
        if core is None or place is None:
            return
        fn = functools.partial(
            core.adopt_title,
            self.index.channel_project(*place),
            key,
            base,
            shown=tuple(keep_shown),
            thread_id=self.index.thread_id_of(key),
        )
        fut = asyncio.get_running_loop().run_in_executor(None, fn)
        self._adopt_futs.add(fut)
        fut.add_done_callback(self._discard_adopt)
        await asyncio.shield(fut)

    async def _run_worker(self, tid: int, worker: _Worker) -> None:
        try:
            while worker.queue:
                item = worker.queue[0]
                try:
                    await self._process(tid, worker, item)
                except asyncio.CancelledError:
                    _finish(item)
                    raise
                except Exception:
                    logger.exception(
                        "Failed to process Discord event for thread %s", tid
                    )
                finally:
                    if worker.queue and worker.queue[0] is item:
                        worker.queue.popleft()
                    _finish(item)
        finally:
            if self._workers.get(tid) is worker:
                del self._workers[tid]
            while worker.queue:
                _finish(worker.queue.popleft())

    async def is_addressed(
        self, core: Any, project: str, key: str, parsed: Inbound
    ) -> bool:
        if self.settings.respond == "all" or parsed.mentioned or parsed.replied_to_bot:
            return True
        if parsed.reply_ref_unresolved and (
            ref_ext := parsed.fields.get("reply_to_ext_id")
        ):
            return await asyncio.to_thread(
                is_reply_to_agent, core, project, key, ref_ext
            )
        return False

    async def ingest_message(
        self,
        thread: Any,
        project: str,
        tid: int,
        name: str,
        body: str,
        fields: dict[str, str],
        *,
        addressed: bool = True,
        title_fixed: bool = False,
        adoption_floor: int | None = None,
        backfill_msg_id: int | None = None,
    ) -> Ingested | None:
        title = (
            strip_status_prefix(name)
            if (self.settings.reconcile_status or self._names.wants(str(tid)))
            else name
        )
        try:
            if (router := self.index.router) is None:
                raise RuntimeError("Discord adapter is not bound to a Router")
            fn = functools.partial(
                router.ingest_message,
                project,
                str(tid),
                body,
                title,
                addressed=addressed,
                title_fixed=title_fixed,
                adoption_floor=adoption_floor,
                **fields,
            )
            fut = asyncio.get_running_loop().run_in_executor(None, fn)
            self._ingest_futs[fut] = thread
            try:
                res = await asyncio.shield(fut)
            except asyncio.CancelledError:
                raise
            except BaseException:
                self._ingest_futs.pop(fut, None)
                raise
            self._ingest_futs.pop(fut, None)
            return res
        except asyncio.CancelledError:
            raise
        except OSError:
            if backfill_msg_id is not None:
                raise
            logger.exception("Failed to dispatch Discord thread %s", tid)
        except Exception:
            if backfill_msg_id is not None:
                logger.warning(
                    "Skipping invalid Discord message %s during backfill of thread %s",
                    backfill_msg_id,
                    tid,
                    exc_info=True,
                )
                return None
            logger.exception("Failed to dispatch Discord thread %s", tid)
        if not self.stopping:
            with contextlib.suppress(Exception):
                await thread.send(DISPATCH_FAILED_NOTICE)
        return None

    async def _process(self, tid: int, worker: _Worker, item: QueueItem) -> None:
        ev, core, client = item.ev, self.index.core, self._bridge.client
        if isinstance(ev, ev_mod.ReconcileInactiveEvent):
            if core and self.sync_state(tid).should_reconcile_close(ev, self._epoch):
                self._names.park(ev.key, "archived")
                await asyncio.to_thread(core.on_close, ev.project, ev.key)
            return
        if core is None:
            return
        bot = getattr(client, "user", None)
        if isinstance(ev, ev_mod.SyncEvent):
            if client is None or bot is None:
                return
            if (
                isinstance(pid := getattr(ev.live, "parent_id", None), int)
                and self._creator
            ):
                await self._creator.await_creations(pid)
            known = await self.index.is_known_key(core, ev.project, str(tid))
            if self.sync_state(tid).decide_sync(ev, self._epoch, known) == "catchup":
                await run_catchup(self, tid, worker, ev.project, item, channel=ev.live)
            return
        if isinstance(ev, ev_mod.ThreadUpdateEvent):
            proj, key = self.index.channel_project(ev.guild_id, ev.parent_id), str(
                ev.thread_id
            )
            if self._creator:
                await self._creator.await_creations(ev.parent_id)
            if not await self.index.is_known_key(core, proj, key):
                return
            self.index.remember_place(key, (ev.guild_id, ev.parent_id))
            if not item.hinted and ev.name is not None:
                self._names.thread_update(key, archived=ev.archived)
            act = self.sync_state(tid).decide_update(ev, self._epoch, True)
            if act in ("unarchive_catchup", "unarchive"):
                if act == "unarchive_catchup":
                    await run_catchup(self, tid, worker, proj, item, name=ev.name)
                self._sync[tid] = self.sync_state(tid).mark_activity(ev.received_mono)
                if not item.hinted:
                    self._clear_prefix(key, ev.name)
                    self._names.wake(key)
                elif (
                    v := self._names.inspect(key)
                ) is not None and v.park == "archived":
                    self._names.wake(key)
            elif act == "archive" and await asyncio.to_thread(
                close_thread_if_older, core, proj, key, ev.archive_ts
            ):
                self._sync[tid] = self.sync_state(tid).mark_archived(ev.received_mono)
                self._names.park(key, "archived")
            return
        if client is None or bot is None:
            return
        if ev_mod.classify_channel_kind(ev.raw_kind) == "uncached":
            try:
                ch = await client.fetch_channel(ev.channel_id)
            except Exception:
                logger.warning(
                    "Failed to fetch uncached Discord channel %s",
                    ev.channel_id,
                    exc_info=True,
                )
                return
            ev = ev._replace(
                channel=ch,
                parent_id=_opt_int(getattr(ch, "parent_id", None)),
                raw_kind=_opt_int(type_value(getattr(ch, "type", None))),
            )
            item.ev = ev
        kind = ev_mod.classify_channel_kind(ev.raw_kind)
        if kind == "parent":
            if ev.parsed.mentioned and self._creator is not None:
                ch, ing = await self._creator.handle_starter(
                    core,
                    ev,
                    lambda c, pr, t, n, b, f, fl: self.ingest_message(
                        c, pr, t, n, b, f, adoption_floor=fl
                    ),
                )
                if ing is not None:
                    item.dispatch_dones.append(self.schedule_dispatch(ch, ing))
            return
        if kind != "thread" or ev.parent_id is None:
            return
        ch, p = ev.channel, ev.parsed
        proj, key = self.index.channel_project(p.guild_id, ev.parent_id), str(
            ev.channel_id
        )
        if self._creator:
            await self._creator.await_creations(ev.parent_id)
        known = await self.index.is_known_key(core, proj, key)
        act = self.sync_state(tid).decide_message(ev, self._epoch, known)
        if act == "ignore":
            return
        if act == "adopt":
            ing = await self.ingest_message(
                ch,
                proj,
                ch.id,
                ch.name,
                p.body,
                p.fields,
                title_fixed=True,
                adoption_floor=ev.msg_id,
            )
            if ing is not None:
                self.index.remember_place(key, (p.guild_id, ev.parent_id))
                self.index.add_known_key(proj, key)
                self._names.created(key, ch.name)
                self._sync[tid] = self.sync_state(tid).mark_adopted(
                    ev.epoch, ev.received_mono
                )
                self._clear_prefix(key, ch.name)
                item.dispatch_dones.append(self.schedule_dispatch(ch, ing))
            return
        if act == "catchup":
            await run_catchup(self, tid, worker, proj, item, channel=ch)
        if self.stopping or self.sync_state(tid).caught < ev.epoch:
            return
        self._sync[tid] = self.sync_state(tid).mark_activity(ev.received_mono)
        if self.settings.reconcile_status and has_status_prefix(ch.name):
            self.index.remember_place(key, (p.guild_id, ev.parent_id))
            self._names.desire_if_absent(key, "")
        addressed = await self.is_addressed(core, proj, key, p)
        if (
            ing := await self.ingest_message(
                ch, proj, ch.id, ch.name, p.body, p.fields, addressed=addressed
            )
        ) is not None:
            item.dispatch_dones.append(self.schedule_dispatch(ch, ing))

    async def aclose(
        self,
        *,
        typing: TypingLoops,
        names: NameSync,
        taskboard: Any = None,
        ready_sync: Any = None,
    ) -> None:
        self._stopping = True
        workers, self._workers = self._workers, {}
        bg = [w.task for w in workers.values() if w.task is not None]
        for task in bg:
            task.cancel()
        cancelled: asyncio.CancelledError | None = None
        for coro in (
            typing.aclose(),
            *([] if taskboard is None else [taskboard.aclose()]),
            *([] if ready_sync is None else [ready_sync.aclose()]),
            *([] if not bg else [asyncio.gather(*bg, return_exceptions=True)]),
        ):
            try:
                await coro
            except asyncio.CancelledError as exc:
                cancelled = exc
        pending = list(self._ingest_futs.items())
        self._ingest_futs.clear()
        cancelled = await drain_futures(f for f, _ in pending) or cancelled
        for fut, thread in pending:
            if not fut.cancelled():
                if (exc := fut.exception()) is not None:
                    logger.warning(
                        "In-flight Discord ingest failed during shutdown: %s", exc
                    )
                elif cancelled is None:
                    self.schedule_dispatch(thread, fut.result())
        cancelled = await self._dispatch.drain(cancelled)
        cancelled = await drain_futures(self._adopt_futs) or cancelled
        try:
            await names.stop()
        except asyncio.CancelledError as exc:
            cancelled = exc
        if cancelled is not None:
            raise cancelled
