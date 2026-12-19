"""Pure Discord inbound event records and gateway payload parsers."""

from __future__ import annotations

from collections.abc import Mapping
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


def _opt_int(v: object) -> int | None:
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
    guild_ids: frozenset[int],
    allowed: frozenset[int] | None,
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
    pid, rk = _opt_int(getattr(ch, "parent_id", None)), _opt_int(type_value(rt))
    return MessageEvent(epoch, mono, qid, msg.id, ch.id, pid, rk, p, ch, msg)


def parse_thread_update_event(
    payload: Any, guild_ids: frozenset[int], epoch: int, mono: float
) -> ThreadUpdateEvent | None:
    gid, pid, tid = (
        _opt_int(getattr(payload, k, None))
        for k in ("guild_id", "parent_id", "thread_id")
    )
    if gid is None or pid is None or tid is None or gid not in guild_ids:
        return None
    if classify_channel_kind(getattr(payload, "thread_type", None)) != "thread":
        return None
    data = d if isinstance(d := getattr(payload, "data", None), Mapping) else {}
    name = rn if isinstance(rn := data.get("name"), str) and rn else None
    m = meta if isinstance(meta := data.get("thread_metadata"), Mapping) else {}
    arch = ra if isinstance(ra := m.get("archived"), bool) else None
    ts = w.parse_archive_timestamp(m.get("archive_timestamp")) if m else None
    return ThreadUpdateEvent(epoch, mono, gid, pid, tid, name, arch, ts)
