"""Pure Discord inbound event records and gateway payload parsers."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, Literal, NamedTuple

import agentkit.chat._discord_wire as w
from agentkit.chat._discord_names import THREAD_CHANNEL_TYPES, type_value

ChannelKind = Literal["parent", "thread", "uncached", "ignore"]


class MessageEvent(NamedTuple):
    epoch: int
    received_mono: float
    queue_id: int
    msg_id: int
    channel_id: int
    parent_id: int | None
    raw_kind: int | None
    parsed: w.Inbound
    channel: Any = None
    message: Any = None


class ThreadUpdateEvent(NamedTuple):
    epoch: int
    received_mono: float
    guild_id: int
    parent_id: int
    thread_id: int
    name: str | None
    archived: bool | None
    archive_ts: float | None


class SyncEvent(NamedTuple):
    epoch: int
    received_mono: float
    project: str
    thread_id: int
    live: Any = None


class ReconcileInactiveEvent(NamedTuple):
    ready_epoch: int
    ready_mono: float
    project: str
    key: str


ThreadEvent = MessageEvent | ThreadUpdateEvent | SyncEvent | ReconcileInactiveEvent


def opt_int(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def classify_channel_kind(raw_kind: object) -> ChannelKind:
    k = type_value(raw_kind)
    if k is None:
        return "uncached"
    if k in w.PARENT_CHANNEL_TYPES:
        return "parent"
    return "thread" if k in THREAD_CHANNEL_TYPES else "ignore"


def parse_message_event(
    msg: Any,
    bot_id: int,
    guild_ids: Collection[int],
    allowed: Collection[int] | None,
    epoch: int,
    mono: float,
) -> MessageEvent | None:
    p = w.parse_inbound(msg, bot_id, guild_ids=guild_ids, allowed_user_ids=allowed)
    if p is None:
        return None
    ch, rt = msg.channel, getattr(msg.channel, "type", None)
    kind = classify_channel_kind(rt)
    if kind == "ignore" or (kind == "parent" and not p.mentioned):
        return None
    qid = msg.id if kind == "parent" else ch.id
    pid, rk = opt_int(getattr(ch, "parent_id", None)), opt_int(type_value(rt))
    return MessageEvent(epoch, mono, qid, msg.id, ch.id, pid, rk, p, ch, msg)


def parse_thread_update_event(
    payload: Any, guild_ids: Collection[int], epoch: int, mono: float
) -> ThreadUpdateEvent | None:
    gid, pid, tid = payload.guild_id, payload.parent_id, payload.thread_id
    if gid not in guild_ids:
        return None
    if classify_channel_kind(getattr(payload, "thread_type", None)) != "thread":
        return None
    data = d if isinstance(d := getattr(payload, "data", None), Mapping) else {}
    name = rn if isinstance(rn := data.get("name"), str) and rn else None
    m = meta if isinstance(meta := data.get("thread_metadata"), Mapping) else {}
    arch = ra if isinstance(ra := m.get("archived"), bool) else None
    ts = w.parse_archive_timestamp(m.get("archive_timestamp")) if m else None
    return ThreadUpdateEvent(epoch, mono, gid, pid, tid, name, arch, ts)
