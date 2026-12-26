"""Zulip topic lifecycle operations (rename, resolve, merge) and offline sync."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from agentkit.chat._validate import opt_int
from agentkit.chat._zulip_events import RealmState, is_merge_tombstone
from agentkit.chat._zulip_http import ZulipApiError, ZulipClient
from agentkit.chat._zulip_settings import ZulipSettings, stream_project
from agentkit.chat._zulip_typing import TypingManager
from agentkit.chat._zulip_wire import (
    is_positive_id,
    is_resolved_topic,
    merge_tombstone_key,
    normalize_topic,
    topic_fold,
    topic_title,
)

if TYPE_CHECKING:
    from agentkit.chat._core import Core
    from agentkit.chat._router import Router
    from agentkit.chat._types import Thread

logger = logging.getLogger("agentkit.chat.zulip")

_BATCH_FEATURE_LEVEL = 300
_BATCH_IDS_LIMIT = 100
_CATCHUP_PAGE_SIZE = 100
_CATCHUP_MAX_PAGES = 100

MessageHandler = Callable[[Mapping[str, Any], Any, "Core", "Router"], None]

__all__ = [
    "catch_up_streams",
    "handle_update_message",
    "reconcile_offline_renames",
]


def thread_anchor_id(core: Core, project: str, thread: Thread) -> int | None:
    if thread.adoption_floor is not None and thread.adoption_floor > 0:
        return thread.adoption_floor
    for msg, ext_id in core.list_message_records(project, thread.key):
        if msg.role == "user" and is_positive_id(ext_id):
            return int(ext_id)
    return None


def _merge_into_existing(
    stream_id: int,
    project: str,
    source: Thread,
    target_topic: str,
    anchor_id: int,
    core: Core,
    router: Router,
    state: RealmState,
    typing: TypingManager,
) -> None:
    old_key = source.key
    tombstone = merge_tombstone_key(old_key, anchor_id)
    suffix = 2
    while core.find_thread_by_key(project, tombstone) is not None:
        tombstone = f"{old_key} [merged-{anchor_id}-{suffix}]"
        suffix += 1
    has_subs = bool(router.subscribers_of(source.id))
    core.on_rename(
        project, old_key, tombstone, new_title=topic_title(tombstone), adopt_title=True
    )
    state.untrack_key(stream_id, old_key)
    typing.set_busy(stream_id, old_key, False)
    if has_subs:
        notice = (
            f"[Zulip] Topic {old_key!r} was merged into {target_topic!r}; "
            "this thread is now closed and future messages route to the target topic."
        )
        router.ingest_message(
            project,
            tombstone,
            notice,
            title=topic_title(tombstone),
            ext_id=f"merge-{anchor_id}",
            addressed=True,
            title_fixed=True,
        )
    core.on_close(project, tombstone)
    if has_subs:
        router.wake(source.id, sync=False)


def apply_same_stream_rename(
    stream_id: int,
    project: str,
    thread: Thread,
    new_topic: str,
    anchor_id: int,
    core: Core,
    router: Router,
    state: RealmState,
    typing: TypingManager,
) -> None:
    old_key = thread.key
    if new_topic == old_key:
        return
    target_key = state.tracked_key(stream_id, new_topic)
    target_thread = (
        core.find_thread_by_key(project, target_key)
        if target_key is not None
        else core.find_thread_by_key(project, new_topic)
    )
    if target_thread is not None and target_thread.id != thread.id:
        _merge_into_existing(
            stream_id,
            project,
            thread,
            new_topic,
            anchor_id,
            core,
            router,
            state,
            typing,
        )
        return
    core.on_rename(
        project, old_key, new_topic, new_title=topic_title(new_topic), adopt_title=True
    )
    state.untrack_key(stream_id, old_key)
    state.track_key(stream_id, new_topic)
    typing.rename(stream_id, old_key, new_topic)
    was_resolved = is_resolved_topic(old_key)
    now_resolved = is_resolved_topic(new_topic)
    if now_resolved and not was_resolved:
        core.on_close(project, new_topic)
    elif was_resolved and not now_resolved:
        core.update_thread(project, new_topic, status="open")


def _update_covers_thread(
    mode: str,
    msg_ids: Sequence[int],
    anchor_id: int,
    core: Core,
    project: str,
    thread: Thread,
) -> bool:
    if mode == "change_all":
        return True
    if mode != "change_later":
        return False
    floor = thread_anchor_id(core, project, thread)
    if floor is None:
        return False
    earliest = min(msg_ids) if msg_ids else anchor_id
    return earliest > 0 and earliest <= floor


def handle_update_message(
    event: Mapping[str, Any],
    core: Core,
    router: Router,
    settings: ZulipSettings,
    state: RealmState,
    typing: TypingManager,
) -> None:
    if "subject" not in event and "new_stream_id" not in event:
        return
    orig_sid = opt_int(event.get("stream_id"))
    if orig_sid is None or state.stream_policy(settings, orig_sid) is None:
        return
    new_sid = opt_int(event.get("new_stream_id"))
    if new_sid is None:
        new_sid = orig_sid
    empty_name = state.empty_topic_display_name
    orig_topic = normalize_topic(str(event.get("orig_subject") or ""), empty_name)
    new_topic = normalize_topic(str(event.get("subject", orig_topic) or ""), empty_name)
    if new_sid == orig_sid and new_topic == orig_topic:
        return
    project = stream_project(settings.project, orig_sid)
    old_key = state.tracked_key(orig_sid, orig_topic)
    if old_key is None:
        return
    thread = core.find_thread_by_key(project, old_key)
    if thread is None:
        state.untrack_key(orig_sid, old_key)
        return
    mode = str(event.get("propagate_mode") or "change_one")
    raw_ids = event.get("message_ids")
    msg_ids = (
        [mid for x in raw_ids if (mid := opt_int(x)) is not None and mid > 0]
        if isinstance(raw_ids, list)
        else []
    )
    anchor_id = opt_int(event.get("message_id")) or (min(msg_ids) if msg_ids else 0)
    if not _update_covers_thread(mode, msg_ids, anchor_id, core, project, thread):
        return
    if new_sid != orig_sid:
        core.on_close(project, old_key)
        return
    apply_same_stream_rename(
        orig_sid, project, thread, new_topic, anchor_id, core, router, state, typing
    )


def _fetch_anchor_messages(
    anchor_ids: Sequence[int],
    client: ZulipClient,
    settings: ZulipSettings,
    state: RealmState,
    stop: threading.Event,
) -> dict[int, dict[str, Any]]:
    fetched: dict[int, dict[str, Any]] = {}
    if state.feature_level >= _BATCH_FEATURE_LEVEL:
        for idx in range(0, len(anchor_ids), _BATCH_IDS_LIMIT):
            chunk = anchor_ids[idx : idx + _BATCH_IDS_LIMIT]
            msgs, _ = client.get_messages(
                message_ids=chunk, timeout=settings.send_timeout
            )
            for m in msgs:
                if (mid := opt_int(m.get("id"))) is not None:
                    fetched[mid] = m
        return fetched
    for mid in anchor_ids:
        if stop.is_set():
            break
        try:
            fetched[mid] = client.get_message(mid, timeout=settings.send_timeout)
        except ZulipApiError as exc:
            if exc.status in (400, 404):
                continue
            raise
    return fetched


def _left_behind(
    core: Core,
    client: ZulipClient,
    settings: ZulipSettings,
    state: RealmState,
    stream_id: int,
    project: str,
    key: str,
) -> bool:
    """Return whether recorded messages of the thread are still in its old topic."""
    recorded = {
        part
        for _, ext_id in core.list_message_records(project, key)
        for part in ext_id.split(",")
        if is_positive_id(part)
    }
    if not recorded:
        return False
    try:
        msgs, _ = client.get_messages(
            anchor=min(map(int, recorded)),
            num_before=0,
            num_after=_CATCHUP_PAGE_SIZE,
            narrow=[
                {"operator": "stream", "operand": stream_id},
                {"operator": "topic", "operand": key},
            ],
            timeout=settings.send_timeout,
        )
    except ZulipApiError as exc:
        if exc.status != 400:
            raise
        return False
    empty_name = state.empty_topic_display_name
    return any(
        str(m.get("id")) in recorded
        and normalize_topic(str(m.get("subject", "")), empty_name) == key
        for m in msgs
    )


def reconcile_offline_renames(
    core: Core,
    router: Router,
    client: ZulipClient,
    settings: ZulipSettings,
    state: RealmState,
    typing: TypingManager,
    stop: threading.Event,
) -> None:
    targets: list[tuple[int, str, Thread, int]] = []
    for sid in sorted(state.allowed_stream_ids(settings)):
        project = stream_project(settings.project, sid)
        for _, thread in core.list_all_threads(channel=project):
            if is_merge_tombstone(thread.key) and thread.status == "done":
                continue
            if (anchor := thread_anchor_id(core, project, thread)) is not None:
                targets.append((sid, project, thread, anchor))
    if not targets:
        return
    unique_ids = list(dict.fromkeys(anchor for _, _, _, anchor in targets))
    fetched = _fetch_anchor_messages(unique_ids, client, settings, state, stop)
    renames: list[tuple[int, str, Thread, str, int]] = []
    for sid, project, thread, anchor in targets:
        msg = fetched.get(anchor)
        if msg is None or (new_sid := opt_int(msg.get("stream_id"))) is None:
            continue
        new_topic = normalize_topic(
            str(msg.get("subject", "")), state.empty_topic_display_name
        )
        if new_sid != sid and thread.status == "done":
            continue
        if (new_sid, new_topic) == (sid, thread.key) or _left_behind(
            core, client, settings, state, sid, project, thread.key
        ):
            continue
        if new_sid != sid:
            core.on_close(project, thread.key)
        else:
            renames.append((sid, project, thread, new_topic, anchor))
    moving = {(sid, topic_fold(t.key)) for sid, _, t, _, _ in renames}
    ordered = sorted(renames, key=lambda item: (item[0], topic_fold(item[3])) in moving)
    for sid, project, thread, new_topic, anchor in ordered:
        apply_same_stream_rename(
            sid, project, thread, new_topic, anchor, core, router, state, typing
        )


def _missed_messages(
    client: ZulipClient,
    settings: ZulipSettings,
    stream_id: int,
    after: int,
    stop: threading.Event,
) -> list[Mapping[str, Any]]:
    missed: list[Mapping[str, Any]] = []
    for _ in range(_CATCHUP_MAX_PAGES):
        if stop.is_set():
            break
        msgs, found_newest = client.get_messages(
            anchor=after,
            num_before=0,
            num_after=_CATCHUP_PAGE_SIZE,
            narrow=[{"operator": "stream", "operand": stream_id}],
            timeout=settings.send_timeout,
        )
        newer = [m for m in msgs if (opt_int(m.get("id")) or 0) > after]
        missed += newer
        if found_newest or not newer:
            break
        after = max(int(m["id"]) for m in newer)
    return missed


def catch_up_streams(
    core: Core,
    router: Router,
    client: ZulipClient,
    settings: ZulipSettings,
    state: RealmState,
    stop: threading.Event,
    on_message: MessageHandler,
    *,
    marks: Mapping[int, int] | None = None,
) -> None:
    """Read the messages the bridge missed, then handle them in ID order.

    Message IDs grow across the whole server, so a stream with no saved message
    starts after the newest message saved for any stream. That is safe because no
    message is handled before every stream is read.
    """
    resolved_marks = {
        sid: (
            marks[sid]
            if marks is not None and sid in marks
            else state.highest_user_ext_id(core, stream_project(settings.project, sid))
            or 0
        )
        for sid in sorted(state.allowed_stream_ids(settings))
    }
    newest = max(resolved_marks.values(), default=0)
    if not newest:
        return
    missed: list[Mapping[str, Any]] = []
    for sid, mark in resolved_marks.items():
        try:
            missed += _missed_messages(client, settings, sid, mark or newest, stop)
        except ZulipApiError as exc:
            if exc.status != 400:
                raise
            logger.warning("Zulip channel %s cannot be read (%s)", sid, exc)
    for msg in sorted(missed, key=lambda m: int(m["id"])):
        if stop.is_set():
            return
        on_message(msg, msg.get("flags"), core, router)
