"""Serialized per-thread Discord chunk send/edit/delete I/O (Spec B3)."""

from __future__ import annotations

import asyncio
import os
import stat
import sys
import threading
from collections.abc import AsyncGenerator, Iterable, Sequence
from contextlib import ExitStack, asynccontextmanager, closing, suppress
from typing import Any
from weakref import WeakValueDictionary

from agentkit.chat._attachments import Attachment
from agentkit.chat._discord_wire import plan_edit
from agentkit.chat._types import DeliveryUnknown, PartialDelivery

DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 25 * 1024 * 1024
_TAIL_SCAN_LIMIT = 10
_Ids = Sequence[int]
_Files = Sequence[Attachment]
_Exp = threading.Event | None
_Err = Exception | None
_Visible = list[str | None] | None


def _record_visible(visible: _Visible, ids: _Ids) -> None:
    if visible is not None:
        visible[0] = ",".join(map(str, ids)) or None


def is_uncertain_error(exc: BaseException) -> bool:
    """Return True when an RPC failure leaves Discord state uncertain."""
    if isinstance(exc, (TimeoutError, OSError)):
        return True
    if (aio := sys.modules.get("aiohttp")) and isinstance(exc, aio.ClientError):
        return True
    if (dsc := sys.modules.get("discord")) and isinstance(exc, dsc.RateLimited):
        return True
    st = getattr(exc, "status", None)
    return isinstance(st, int) and (st == 429 or st >= 500)


def _wrap(exc: Exception, visible: _Ids, mut: bool, orig: _Err = None) -> _Err:
    ext = ",".join(map(str, visible))
    if is_uncertain_error(exc):
        return DeliveryUnknown(exc, visible_ext_id=ext or None)
    return PartialDelivery(ext, orig or exc) if mut else None


def dup_attachments(attachments: _Files) -> list[Attachment]:
    duped: list[Attachment] = []
    try:
        for name, fp in attachments:
            fd = os.dup(fp.fileno())
            try:
                duped.append((name, os.fdopen(fd, "rb")))
            except BaseException:
                os.close(fd)
                raise
    except BaseException:
        close_attachments(duped)
        raise
    return duped


def close_attachments(attachments: _Files) -> None:
    for _, fp in attachments:
        if not fp.closed:
            fp.close()


def _uploads(c: Any, gid: int, files: _Files, stack: ExitStack) -> list[Any]:
    if not files:
        return []
    limit = getattr(c.get_guild(gid), "filesize_limit", None) or DEFAULT_MAX_FILE_BYTES
    total_limit, total = max(limit, DEFAULT_MAX_TOTAL_BYTES), 0
    for name, fp in files:
        st = os.fstat(fp.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Cannot attach {name!r}: not a regular file")
        if st.st_size > limit:
            msg = f"Cannot attach {name!r}: {st.st_size} bytes exceeds the Discord limit of {limit} bytes"
            raise ValueError(msg)
        total += st.st_size
    if total > total_limit:
        msg = f"Cannot attach files: total size {total} bytes exceeds the Discord limit of {total_limit} bytes"
        raise ValueError(msg)
    import discord

    for _, fp in files:
        fp.seek(0)
    return [
        stack.enter_context(closing(discord.File(fp, filename=name)))
        for name, fp in files
    ]


async def _delete_seq(
    ch: Any,
    targets: Iterable[int],
    surv: list[int],
    mut: bool,
    orig: _Err = None,
    visible: _Visible = None,
) -> None:
    for mid in targets:
        try:
            await ch.get_partial_message(mid).delete()
        except Exception as exc:
            dsc = sys.modules.get("discord")
            is_404 = getattr(exc, "status", None) == 404
            if not is_404 and not (dsc and isinstance(exc, dsc.NotFound)):
                if err := _wrap(exc, surv, mut, orig):
                    raise err from (orig or exc)
                raise
        surv.remove(mid)
        _record_visible(visible, surv)
        mut = True


class ChunkIO:
    """Per-thread serialized outbound Discord chunk writer with no-cancel semantics."""

    __slots__ = ("_active", "_idle_waiters", "_locks")

    def __init__(self) -> None:
        self._locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()
        self._active = 0
        self._idle_waiters: set[asyncio.Event] = set()

    @asynccontextmanager
    async def _acquire(self, c: Any, tid: int, exp: _Exp) -> AsyncGenerator[Any]:
        await c.wait_until_ready()
        lock = self._locks.get(tid) or asyncio.Lock()
        self._locks[tid] = lock
        self._active += 1
        try:
            async with lock:
                ch = None if exp and exp.is_set() else c.get_partial_messageable(tid)
                yield ch
        finally:
            self._active -= 1
            if not self._active:
                for waiter in tuple(self._idle_waiters):
                    waiter.set()

    async def wait_idle(self, *, timeout: float) -> None:
        if self._active:
            idle = asyncio.Event()
            self._idle_waiters.add(idle)
            try:
                with suppress(TimeoutError):
                    await asyncio.wait_for(idle.wait(), timeout=timeout)
            finally:
                self._idle_waiters.discard(idle)

    async def send(
        self,
        client: Any,
        tid: int,
        chunks: Sequence[str],
        guild_id: int,
        reply_to: int | None = None,
        attachments: _Files = (),
        expired: _Exp = None,
        visible: _Visible = None,
    ) -> str:
        with ExitStack() as stack:
            for _, fp in attachments:
                stack.enter_context(fp)
            async with self._acquire(client, tid, expired) as ch:
                if ch is None:
                    return ""
                uploads = _uploads(client, guild_id, attachments, stack)
                ref_kw: dict[str, Any] = {}
                if reply_to is not None:
                    import discord

                    ref = discord.MessageReference(
                        message_id=reply_to, channel_id=tid, fail_if_not_exists=False
                    )
                    ref_kw = {"reference": ref, "mention_author": False}
                items: Sequence[str | None] = chunks or (None,)
                sent: list[int] = []
                for idx, chunk in enumerate(items):
                    kw: dict[str, Any] = dict(ref_kw) if idx == 0 else {}
                    if idx == len(items) - 1 and uploads:
                        kw["files"] = uploads
                    try:
                        msg = await ch.send(*(() if chunk is None else (chunk,)), **kw)
                    except Exception as exc:
                        if err := _wrap(exc, sent, bool(sent)):
                            raise err from exc
                        raise
                    sent.append(int(msg.id))
                    _record_visible(visible, sent)
                return ",".join(map(str, sent))

    async def edit(
        self,
        client: Any,
        tid: int,
        old_ids: _Ids,
        chunks: Sequence[str],
        has_files: bool = False,
        allow_append: bool = False,
        expired: _Exp = None,
        visible: _Visible = None,
    ) -> str:
        grow = len(chunks) > (k := len(old_ids)) and allow_append and not has_files
        plan = None if grow else plan_edit(old_ids, chunks, has_files=has_files)
        async with self._acquire(client, tid, expired) as ch:
            if ch is None:
                return ""
            added: list[int] = []
            if plan is None:
                newest = False
                async for msg in ch.history(limit=_TAIL_SCAN_LIMIT):
                    if not (callable(fn := getattr(msg, "is_system", None)) and fn()):
                        newest = msg.id == old_ids[-1]
                        break
                if not newest:
                    err_msg = f"Discord edit text needs {len(chunks)} messages, exceeding the original {k}; only the thread's newest message can grow"
                    raise ValueError(err_msg)
                for chunk in chunks[k:]:
                    try:
                        sent_msg = await ch.send(chunk)
                    except Exception as exc:
                        surv_now = [*old_ids, *added]
                        if err := _wrap(exc, surv_now, False):
                            raise err from exc
                        await _delete_seq(
                            ch, reversed(added), surv_now, True, exc, visible
                        )
                        raise
                    added.append(int(sent_msg.id))
                    _record_visible(visible, (*old_ids, *added))
            edits = plan.edits if plan else tuple(zip(old_ids, chunks[:k], strict=True))
            surv = [*old_ids, *added]
            for idx, (mid, chunk) in enumerate(edits):
                try:
                    await ch.get_partial_message(mid).edit(content=chunk)
                except Exception as exc:
                    if err := _wrap(exc, surv, idx > 0):
                        raise err from exc
                    if added:
                        await _delete_seq(ch, reversed(added), surv, True, exc, visible)
                    raise
            if plan and plan.drops:
                await _delete_seq(ch, plan.drops, surv, True, visible=visible)
            return ",".join(map(str, surv))

    async def delete(
        self,
        c: Any,
        tid: int,
        mids: _Ids,
        expired: _Exp = None,
        visible: _Visible = None,
    ) -> None:
        async with self._acquire(c, tid, expired) as ch:
            if ch is not None:
                await _delete_seq(ch, mids, list(mids), False, visible=visible)
