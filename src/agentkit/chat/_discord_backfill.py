"""Discord B2 history catch-up I/O runner (`run_catchup`) with backoff abandonment."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import agentkit.chat._discord_catchup as cu
import agentkit.chat._discord_events as ev_mod
from agentkit.chat._discord_wire import parse_inbound, user_snowflakes
from agentkit.chat._router import Ingested

if TYPE_CHECKING:
    from agentkit.chat._core import Core

logger = logging.getLogger("agentkit.chat.discord")


def _load_meta(
    core: Core, project: str, key: str
) -> tuple[int | None, int | None, list[int]] | None:
    if (thread := core.find_thread_by_key(project, key)) is None:
        return None
    sfs = user_snowflakes(core.list_message_records(project, key))
    return thread.adoption_floor, thread.title_auto, sfs


async def _history_target(
    ing: Any, core: Core, client: Any, proj: str, tid: int, ch: Any, name: str | None
) -> tuple[Any, Any, str] | None:
    hist = ch if ch is not None else client.get_channel(tid)
    if hist is None:
        get_pm = getattr(client, "get_partial_messageable", None)
        if not callable(get_pm):
            return None
        try:
            hist = get_pm(tid)
        except KeyError:
            return None
    gid = ing.index.project_place(proj)[0]
    guild = (
        getattr(hist, "guild", None)
        or (client.get_guild(gid) if hasattr(client, "get_guild") else None)
        or SimpleNamespace(id=gid)
    )
    eff = getattr(hist, "name", None) or name
    if not eff:
        eff = (
            await asyncio.to_thread(ing.index.core_title_of, core, proj, str(tid)) or ""
        )
    return hist, guild, eff


async def _sleep_backoff(
    ingest: Any, worker: Any, delay: float, user_sfs: Sequence[int] | None
) -> bool:
    def abandon() -> bool:
        if user_sfs is None:
            return False
        evs: tuple[ev_mod.ThreadEvent, ...] = tuple(i.ev for i in worker.queue)
        return cu.should_abandon_backoff(evs, ingest.epoch, user_sfs)

    if abandon():
        return True
    wake = worker.backoff_wake = asyncio.Event()
    st, wt = asyncio.create_task(asyncio.sleep(delay)), asyncio.create_task(wake.wait())
    try:
        while not st.done():
            await asyncio.wait((st, wt), return_when=asyncio.FIRST_COMPLETED)
            if st.done():
                return False
            if abandon():
                return True
            wake.clear()
            wt = asyncio.create_task(wake.wait())
        return False
    finally:
        if worker.backoff_wake is wake:
            worker.backoff_wake = None
        for t in (st, wt):
            if not t.done():
                t.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(st, wt, return_exceptions=True)


async def run_catchup(
    ingest: Any,
    tid: int,
    worker: Any,
    project: str,
    item: Any,
    *,
    channel: Any = None,
    name: str | None = None,
    max_retries: int | None = cu.MAX_SYNC_RETRIES,
) -> None:
    """Page Discord history for `tid` until EOF, permanent 4xx, exhaustion, or abandon."""
    core, client = ingest.index.core, ingest.client
    bot = getattr(client, "user", None)
    if core is None or client is None or bot is None:
        return
    key, attempt, scan = str(tid), 0, None
    user_sfs: list[int] | None = None
    import discord

    while not ingest.stopping:
        ep = ingest.epoch
        if ingest.sync_state(tid).caught >= ep:
            return
        if scan is not None and scan.target_epoch != ep:
            scan, attempt = None, 0
        delay: float | None = None
        async with ingest.backfill_sem:
            if ingest.stopping or ingest.sync_state(tid).caught >= ep:
                return
            try:
                if scan is None:
                    meta = await asyncio.to_thread(_load_meta, core, project, key)
                    if meta is None:
                        ingest.set_sync(tid, ingest.sync_state(tid).mark_caught(ep))
                        return
                    fl, auto, user_sfs = meta
                    after = cu.catchup_after(
                        tid,
                        cu.resolve_adoption_floor(tid, fl, auto, user_sfs),
                        user_sfs,
                    )
                    scan = ingest.sync_state(tid).begin_catchup(
                        ep, after, cu.DEFAULT_PAGE_SIZE
                    )
                    if scan is None:
                        return
                target = await _history_target(
                    ingest, core, client, project, tid, channel, name
                )
                if target is None:
                    ingest.set_sync(tid, ingest.sync_state(tid).mark_caught(ep))
                    return
                hist, guild, eff_name = target
                while scan is not None and not ingest.stopping:
                    pids: list[int] = []
                    last: Ingested | None = None
                    try:
                        async for msg in hist.history(
                            after=discord.Object(id=scan.after),
                            oldest_first=True,
                            limit=scan.page_size,
                        ):
                            pids.append(msg.id)
                            if msg.id <= scan.after:
                                continue
                            p = parse_inbound(
                                msg,
                                bot.id,
                                guild_ids=ingest.settings.guild_ids,
                                allowed_user_ids=ingest.settings.allowed_user_ids,
                                guild=guild,
                            )
                            if p is None:
                                continue
                            addressed = await ingest.is_addressed(core, project, key, p)
                            if ing := await ingest.ingest_message(
                                hist,
                                project,
                                tid,
                                eff_name,
                                p.body,
                                p.fields,
                                addressed=addressed,
                                backfill_msg_id=msg.id,
                            ):
                                last = ing
                                if user_sfs is not None:
                                    user_sfs.append(msg.id)
                    finally:
                        if last is not None:
                            item.dispatch_dones.append(
                                ingest.schedule_dispatch(hist, last)
                            )
                    ns, scan = scan.advance_page(ingest.sync_state(tid), pids)
                    ingest.set_sync(tid, ns)
                    if scan is None:
                        return
                    attempt = 0
                    await asyncio.sleep(0)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to backfill Discord thread %s", tid, exc_info=True
                )
                cur = scan or cu.CatchupScan(ep, tid, cu.DEFAULT_PAGE_SIZE)
                ns, dec = cur.on_error(
                    ingest.sync_state(tid),
                    getattr(exc, "status", None),
                    attempt,
                    max_retries,
                )
                ingest.set_sync(tid, ns)
                if dec.action == "permanent_done":
                    return
                if item.settled is not None:
                    item.settled.set()
                if dec.action == "exhausted":
                    logger.warning(
                        "Giving up Discord backfill for thread %s in epoch %s (%s tries)",
                        tid,
                        ep,
                        dec.next_attempt,
                    )
                    return
                attempt, delay = dec.next_attempt, dec.delay
        if delay is not None and await _sleep_backoff(ingest, worker, delay, user_sfs):
            return
