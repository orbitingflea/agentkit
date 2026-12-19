"""Zulip outbound coordination: local_id echo tracker, create-topic gate, uploads/replies."""

from __future__ import annotations

import logging
import os
import stat
import threading
import time
import uuid
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from agentkit.chat._attachments import Attachment
from agentkit.chat._types import DeliveryUnknown, PartialDelivery
from agentkit.chat._zulip_events import RealmState, opt_int
from agentkit.chat._zulip_http import (
    ZulipApiError,
    ZulipClient,
    ZulipTransportError,
    is_not_found_delete_error,
)
from agentkit.chat._zulip_wire import (
    extract_reply_prefix,
    extract_upload_links,
    format_reply_prefix,
    format_upload_link,
    format_user_mention,
    has_user_mention,
    message_permalink,
    pick_topic_name,
    topic_fold,
)

logger = logging.getLogger("agentkit.chat.zulip")
_T = TypeVar("_T")

__all__ = [
    "LocalEchoTracker",
    "TopicCreateGate",
    "build_reply_prefix",
    "compose_outbound_body",
    "delete_message_ids",
    "format_operator_ping",
    "is_uncertain_write_error",
    "resolve_edit_decorations",
    "send_chunk_with_reconcile",
    "upload_attachments",
    "write_with_429_retry",
]


def is_uncertain_write_error(exc: BaseException) -> bool:
    if isinstance(exc, ZulipTransportError):
        return True
    return isinstance(exc, ZulipApiError) and exc.status >= 500


def write_with_429_retry(
    op: Callable[[float], _T],
    deadline: float,
    *,
    sleep: Callable[[float], None],
) -> _T:
    """Run one write; retry once on HTTP 429 within budget, never on 5xx/transport."""
    remaining = max(0.1, deadline - time.monotonic())
    try:
        return op(remaining)
    except ZulipApiError as exc:
        if exc.status != 429:
            raise
        delay = exc.retry_after if exc.retry_after is not None else 1.0
        left = deadline - time.monotonic()
        if delay >= left or left <= 0:
            raise
        sleep(delay)
        return op(max(0.1, deadline - time.monotonic()))


def send_chunk_with_reconcile(
    *,
    client: ZulipClient,
    echo: LocalEchoTracker,
    queue_id: str | None,
    stream_id: int,
    topic: str,
    chunk: str,
    deadline: float,
    echo_timeout: float,
    sent: Sequence[int],
    sleep: Callable[[float], None],
) -> int:
    """Send one stream chunk, reconciling uncertain 5xx/transport errors via `local_id`."""
    local_id = f"ac-{uuid.uuid4().hex}" if queue_id else None
    if local_id is not None:
        echo.register(local_id)
    try:
        try:
            return write_with_429_retry(
                lambda t: client.send_stream_message(
                    stream_id,
                    topic,
                    chunk,
                    queue_id=queue_id,
                    local_id=local_id,
                    timeout=t,
                ),
                deadline,
                sleep=sleep,
            )
        except ZulipApiError as exc:
            if queue_id and exc.status == 400 and exc.code == "BAD_EVENT_QUEUE_ID":
                return write_with_429_retry(
                    lambda t: client.send_stream_message(
                        stream_id, topic, chunk, timeout=t
                    ),
                    deadline,
                    sleep=sleep,
                )
            raise
    except Exception as exc:
        if local_id is not None and is_uncertain_write_error(exc):
            reconciled = echo.wait(local_id, timeout=echo_timeout)
            if reconciled is not None:
                return reconciled
        vis = ",".join(map(str, sent))
        if is_uncertain_write_error(exc):
            raise DeliveryUnknown(exc, visible_ext_id=vis or None) from exc
        if sent:
            raise PartialDelivery(vis, exc) from exc
        raise
    finally:
        if local_id is not None:
            echo.unregister(local_id)


def delete_message_ids(
    targets: Sequence[int],
    surv: list[int],
    *,
    client: ZulipClient,
    mutated: bool,
    deadline: float,
    sleep: Callable[[float], None],
) -> None:
    """Delete Zulip chunk IDs in order, ignoring already-deleted messages."""
    for mid in targets:
        try:
            write_with_429_retry(
                lambda t, m=mid: client.delete_message(m, timeout=t),
                deadline,
                sleep=sleep,
            )
        except Exception as exc:
            if isinstance(exc, ZulipApiError) and is_not_found_delete_error(exc):
                surv.remove(mid)
                mutated = True
                continue
            vis = ",".join(map(str, surv))
            if is_uncertain_write_error(exc):
                raise DeliveryUnknown(exc, visible_ext_id=vis or None) from exc
            if mutated:
                raise PartialDelivery(vis, exc) from exc
            raise
        surv.remove(mid)
        mutated = True


@dataclass(slots=True)
class _EchoSlot:
    event: threading.Event = field(default_factory=threading.Event)
    msg_id: int | None = None
    cancelled: bool = False


class LocalEchoTracker:
    """Thread-safe `local_id -> server msg_id` echo waiter for uncertain sends."""

    __slots__ = ("_lock", "_slots")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: dict[str, _EchoSlot] = {}

    def register(self, local_id: str) -> None:
        with self._lock:
            self._slots[local_id] = _EchoSlot()

    def resolve(self, local_id: str, msg_id: int) -> bool:
        if not local_id or msg_id <= 0:
            return False
        with self._lock:
            slot = self._slots.get(local_id)
            if slot is None:
                return False
            slot.msg_id = msg_id
            slot.event.set()
            return True

    def wait(self, local_id: str, *, timeout: float) -> int | None:
        with self._lock:
            slot = self._slots.get(local_id)
        if slot is None:
            return None
        if timeout > 0:
            slot.event.wait(timeout=timeout)
        with self._lock:
            return slot.msg_id

    def unregister(self, local_id: str) -> None:
        with self._lock:
            self._slots.pop(local_id, None)

    def cancel_all(self) -> None:
        with self._lock:
            for slot in self._slots.values():
                slot.cancelled = True
                slot.event.set()


class TopicCreateGate:
    """Serializes bot-opened topics against inbound ingest and tracks operator pings."""

    __slots__ = ("_creating", "_lock", "_pending_op")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._creating: dict[tuple[int, str], threading.Event] = {}
        self._pending_op: set[tuple[int, str]] = set()

    def reserve(
        self,
        stream_id: int,
        title: str,
        existing_folds: Collection[str],
        *,
        max_length: int,
        pending_operator_ping: bool,
    ) -> tuple[str, threading.Event]:
        with self._lock:
            taken = set(existing_folds)
            taken.update(fold for sid, fold in self._creating if sid == stream_id)
            topic = pick_topic_name(title, taken, max_length=max_length)
            slot = (stream_id, topic_fold(topic))
            gate = threading.Event()
            self._creating[slot] = gate
            if pending_operator_ping:
                self._pending_op.add(slot)
            return topic, gate

    def release(
        self,
        stream_id: int,
        topic: str,
        gate: threading.Event,
        *,
        clear_operator_ping: bool = False,
    ) -> None:
        slot = (stream_id, topic_fold(topic))
        with self._lock:
            if self._creating.get(slot) is gate:
                del self._creating[slot]
            if clear_operator_ping:
                self._pending_op.discard(slot)
            gate.set()

    def wait_if_creating(
        self,
        stream_id: int,
        fold: str,
        stop: threading.Event,
        *,
        timeout: float = 30.0,
    ) -> None:
        slot = (stream_id, fold)
        deadline = time.monotonic() + timeout
        while not stop.is_set():
            with self._lock:
                gate = self._creating.get(slot)
            if gate is None:
                return
            rem = deadline - time.monotonic()
            if rem <= 0:
                return
            gate.wait(timeout=min(rem, 0.2))

    def has_operator_ping(self, stream_id: int, topic: str) -> bool:
        with self._lock:
            return (stream_id, topic_fold(topic)) in self._pending_op

    def consume_operator_ping(self, stream_id: int, topic: str) -> None:
        with self._lock:
            self._pending_op.discard((stream_id, topic_fold(topic)))


def format_operator_ping(
    state: RealmState, operator_user_id: int | None, body_text: str
) -> str | None:
    """Return an active mention for `operator_user_id` unless already in `body_text`."""
    if operator_user_id is None:
        return None
    info = state.user_info(operator_user_id)
    full_name = info.full_name if info is not None else ""
    if has_user_mention(body_text, operator_user_id, full_name):
        return None
    return format_user_mention(operator_user_id, full_name)


def build_reply_prefix(
    *,
    site: str,
    stream_id: int,
    topic: str,
    target_msg_id: int,
    state: RealmState,
    client: ZulipClient,
    timeout: float,
) -> str:
    """Build `@_**Name|id** [↪](permalink)` for `target_msg_id`, using cache then GET."""
    sender = state.message_sender(target_msg_id)
    if sender is None:
        try:
            raw = client.get_message(target_msg_id, timeout=min(timeout, 5.0))
        except (ZulipApiError, ZulipTransportError):
            raw = None
        if raw is not None:
            sid = opt_int(raw.get("sender_id"))
            sname = str(raw.get("sender_full_name") or "")
            if sid is not None and sid > 0:
                if not sname and (info := state.user_info(sid)):
                    sname = info.full_name
                sender = (sid, sname)
                state.record_message_sender(target_msg_id, sid, sname)
    link = message_permalink(
        site, stream_id, state.stream_name(stream_id), topic, target_msg_id
    )
    if sender is not None:
        return format_reply_prefix(link, sender_id=sender[0], sender_name=sender[1])
    return format_reply_prefix(link)


def upload_attachments(
    attachments: Sequence[Attachment],
    *,
    state: RealmState,
    client: ZulipClient,
    sleep: Callable[[float], None],
    deadline: float,
) -> tuple[str, ...]:
    """Validate file sizes, upload each attachment via `/user_uploads`, return links."""
    if not attachments:
        return ()
    max_bytes = state.max_file_upload_bytes
    if max_bytes <= 0:
        raise ValueError("Zulip server has file uploads disabled")
    for name, fp in attachments:
        st = os.fstat(fp.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Cannot attach {name!r}: not a regular file")
        if st.st_size > max_bytes:
            raise ValueError(
                f"Cannot attach {name!r}: {st.st_size} bytes exceeds the Zulip limit "
                f"of {max_bytes} bytes"
            )
    links: list[str] = []
    for name, fp in attachments:
        uploaded_name, url = write_with_429_retry(
            lambda t, n=name, f=fp: client.upload_file(n, f, timeout=t),
            deadline,
            sleep=sleep,
        )
        links.append(format_upload_link(uploaded_name, url))
    return tuple(links)


def resolve_edit_decorations(
    mids: Sequence[int],
    *,
    has_files: bool,
    state: RealmState,
    client: ZulipClient,
    timeout: float,
) -> tuple[str | None, tuple[str, ...]]:
    """Resolve preserved `(reply_prefix, file_links)` for editing `mids`."""
    anchor = mids[0]
    cached_reply = state.get_reply_prefix(anchor)
    reply_prefix: str | None = cached_reply if cached_reply else None
    need_reply_fetch = cached_reply == ""

    cached_files = state.get_file_links(anchor) if has_files else None
    file_links: tuple[str, ...] = cached_files if cached_files else ()
    need_files_fetch = has_files and not file_links

    fetched_anchor: dict[str, object] | None = None
    if need_reply_fetch:
        try:
            fetched_anchor = client.get_message(anchor, timeout=min(timeout, 5.0))
        except (ZulipApiError, ZulipTransportError):
            fetched_anchor = None
        if fetched_anchor is not None:
            raw_content = str(fetched_anchor.get("content") or "")
            if extracted := extract_reply_prefix(raw_content):
                reply_prefix = extracted
                state.record_reply_prefix(anchor, extracted)

    if need_files_fetch:
        collected: list[str] = []
        for mid in reversed(mids):
            raw = (
                fetched_anchor
                if (mid == anchor and fetched_anchor is not None)
                else None
            )
            if raw is None:
                try:
                    raw = client.get_message(mid, timeout=min(timeout, 5.0))
                except (ZulipApiError, ZulipTransportError):
                    raw = None
            if raw is None:
                continue
            if links := extract_upload_links(str(raw.get("content") or "")):
                collected = list(links) + collected
                break
        if collected:
            file_links = tuple(collected)
            state.record_file_links(anchor, file_links)

    return reply_prefix, file_links


def compose_outbound_body(
    text: str,
    *,
    reply_prefix: str | None = None,
    operator_mention: str | None = None,
    file_links: Sequence[str] = (),
) -> str:
    """Assemble final Zulip Markdown content from optional prefix, mention, text, links."""
    parts: list[str] = []
    if reply_prefix:
        parts.append(reply_prefix)
    if operator_mention:
        parts.append(operator_mention)
    if text and text.strip():
        parts.append(text)
    if file_links:
        parts.append("\n".join(file_links))
    return "\n".join(parts)
