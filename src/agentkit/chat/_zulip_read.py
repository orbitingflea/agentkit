"""Read-only `ExternalBackend` for querying Zulip streams outside the listen scope."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any, TypeVar

from agentkit.chat._bounded import BoundedDict
from agentkit.chat._external import (
    ExternalNotFoundError,
    parse_external_channel,
    validate_prefix,
)
from agentkit.chat._listing import (
    ListStatus,
    check_list_status,
    indent_lines,
    validate_limit,
)
from agentkit.chat._types import Channel, ListedThread, Thread, ThreadPage
from agentkit.chat._validate import opt_int
from agentkit.chat._zulip_events import RealmState
from agentkit.chat._zulip_http import ZulipApiError, ZulipClient
from agentkit.chat._zulip_settings import ZulipSettings
from agentkit.chat._zulip_wire import (
    absolutize_upload_urls,
    format_inbound,
    format_speaker_header,
    is_positive_id,
    is_resolved_topic,
    normalize_topic,
    topic_fold,
    topic_title,
)

logger = logging.getLogger("agentkit.chat.zulip")

_MSG_TS_CACHE_MAX = 10_000
_STREAM_TS_WINDOW = 200
_MAX_FALLBACK_TS_FETCHES = 20
_MAX_READ_WORKERS = 6
_READ_PAGE_SIZE = 1000
_MAX_READ_PAGES = 5

_T = TypeVar("_T")
_R = TypeVar("_R")

__all__ = ["ZulipReadBackend"]


def _run_bounded(
    items: Sequence[_T],
    fn: Callable[[_T], _R],
    *,
    on_result: Callable[[_T, _R], None] | None = None,
) -> list[_R]:
    if len(items) <= 1:
        results = [fn(item) for item in items]
        if on_result is not None:
            for item, res in zip(items, results, strict=True):
                on_result(item, res)
            return []
        return results
    max_workers = min(_MAX_READ_WORKERS, len(items))
    pool = ThreadPoolExecutor(max_workers=max_workers)
    futures: list[Future[_R] | None] = [None] * len(items)
    pending: set[Future[_R]] = set()
    failed = False
    cancel = True
    submitted = 0
    next_idx = 0
    try:
        while (next_idx if on_result is not None else submitted) < len(
            items
        ) or pending:
            window_limit = (
                min(len(items), next_idx + max_workers)
                if on_result is not None
                else len(items)
            )
            while submitted < window_limit and len(pending) < max_workers:
                fut = pool.submit(fn, items[submitted])
                futures[submitted] = fut
                pending.add(fut)
                submitted += 1
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            if any(fut.exception() is not None for fut in done):
                failed = True
                break
            if on_result is not None:
                while next_idx < submitted:
                    head = futures[next_idx]
                    if head is None or not head.done() or head.exception() is not None:
                        break
                    on_result(items[next_idx], head.result())
                    futures[next_idx] = None
                    next_idx += 1
        else:
            cancel = False
    finally:
        pool.shutdown(wait=True, cancel_futures=cancel)
    if failed:
        if on_result is not None:
            for idx in range(next_idx, submitted):
                fut = futures[idx]
                if fut is not None and not fut.cancelled() and fut.exception() is None:
                    on_result(items[idx], fut.result())
                    futures[idx] = None
        for idx in range(submitted):
            fut = futures[idx]
            if (
                fut is not None
                and not fut.cancelled()
                and (exc := fut.exception()) is not None
            ):
                raise exc
    return (
        []
        if on_result is not None
        else [fut.result() for fut in futures if fut is not None]
    )


def _parse_timestamp(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    ts = float(value)
    return ts if ts > 0 else None


def _extract_timestamps(
    msgs: Sequence[Mapping[str, Any]],
) -> list[tuple[int, float]]:
    pairs: list[tuple[int, float]] = []
    for msg in msgs:
        mid = opt_int(msg.get("id"))
        ts = _parse_timestamp(msg.get("timestamp"))
        if mid is not None and mid > 0 and ts is not None:
            pairs.append((mid, ts))
    return pairs


class ZulipReadBackend:
    """Read-only `ExternalBackend` backed directly by Zulip REST reads.

    Writes no local JSONL files, never wakes sessions, and rejects writes.
    """

    __slots__ = ("_client", "_lock", "_msg_ts", "_prefix", "_settings", "_state")

    def __init__(
        self,
        settings: ZulipSettings,
        client: ZulipClient,
        state: RealmState,
    ) -> None:
        self._settings = settings
        self._client = client
        self._state = state
        self._prefix = validate_prefix(f"{settings.project}-ro")
        self._lock = threading.Lock()
        self._msg_ts: BoundedDict[int, float] = BoundedDict(_MSG_TS_CACHE_MAX)

    @property
    def prefix(self) -> str:
        """External channel prefix (`f'{project}-ro'`)."""
        return self._prefix

    def _channel_id(self, stream_id: int) -> str:
        return f"{self._prefix}:{stream_id}"

    def _channel_label(self, stream_id: int) -> str:
        name = self._state.stream_name(stream_id)
        return f"#{name} (read-only)" if name else "(read-only)"

    def _require_read_stream(self, channel: str, sub: str) -> int:
        if not is_positive_id(sub):
            raise ValueError(f"Invalid Zulip read-only channel: {channel!r}")
        sid = int(sub)
        if not self._state.is_read_only_stream(self._settings, sid):
            raise ValueError(f"Zulip stream is not in read-only scope: {channel!r}")
        return sid

    def list_channels(self) -> list[Channel]:
        """Return live read-only Zulip channels currently allowed by policy."""
        return [
            Channel(id=self._channel_id(sid), label=self._channel_label(sid))
            for sid in sorted(self._state.read_only_stream_ids(self._settings))
        ]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        """List Zulip topics in allowed read-only stream(s) as `ThreadPage`."""
        checked_status = check_list_status(status)
        validate_limit(limit)
        sub = parse_external_channel(self._prefix, channel)
        if sub is not None:
            assert channel is not None
            stream_ids = [self._require_read_stream(channel, sub)]
            strict = True
        else:
            stream_ids = sorted(self._state.read_only_stream_ids(self._settings))
            strict = False
        if not stream_ids:
            return ThreadPage(threads=(), complete=True)

        topic_lists = _run_bounded(
            stream_ids, lambda sid: self._fetch_stream_topics(sid, strict=strict)
        )
        entries: list[tuple[int, int, str, str]] = []
        for sid, topics in zip(stream_ids, topic_lists, strict=True):
            for topic, max_id in topics:
                topic_status = "done" if is_resolved_topic(topic) else "open"
                if checked_status != "all" and topic_status != checked_status:
                    continue
                entries.append((max_id, sid, topic, topic_status))

        entries.sort(key=lambda item: (-item[0], item[1], item[2]))
        complete = limit is None or len(entries) <= limit
        selected = entries[:limit] if limit is not None else entries
        ts_map = self._resolve_timestamps(selected)
        rows = tuple(
            ListedThread(
                channel_id=self._channel_id(sid),
                channel_label=self._channel_label(sid),
                id=topic,
                key=topic,
                status=topic_status,
                title=topic_title(topic),
                active_at=ts_map.get((sid, max_id), 0.0) if max_id > 0 else 0.0,
                busy=False,
            )
            for max_id, sid, topic, topic_status in selected
        )
        return ThreadPage(threads=rows, complete=complete)

    def read_thread(
        self,
        ref: str,
        channel: str | None = None,
        *,
        limit: int | None = None,
    ) -> str:
        """Read formatted messages from a Zulip topic in the read-only scope."""
        if not isinstance(ref, str):
            raise TypeError("thread must be a string")
        topic_ref = ref.strip()
        if not topic_ref:
            raise ValueError("thread must be non-empty")
        validate_limit(limit)
        sub = parse_external_channel(self._prefix, channel)
        if sub is not None:
            assert channel is not None
            sid = self._require_read_stream(channel, sub)
            msgs = self._fetch_topic_messages(sid, topic_ref, limit=limit)
            if not msgs:
                raise ExternalNotFoundError(
                    f"Unknown thread {topic_ref!r} in channel {channel!r}"
                )
            return self._format_messages(msgs)

        stream_ids = sorted(self._state.read_only_stream_ids(self._settings))
        needle = topic_fold(topic_ref)

        def _find_match(sid: int) -> str | None:
            for name, _ in self._fetch_stream_topics(sid, strict=False):
                if topic_fold(name) == needle:
                    return name
            return None

        found = _run_bounded(stream_ids, _find_match)
        matches = [
            (sid, name)
            for sid, name in zip(stream_ids, found, strict=True)
            if name is not None
        ]
        if not matches:
            raise ExternalNotFoundError(f"Unknown thread: {topic_ref!r}")
        if len(matches) > 1:
            chans = ", ".join(self._channel_id(sid) for sid, _ in matches)
            raise ValueError(
                f"Topic {topic_ref!r} exists in multiple read-only channels "
                f"({chans}); pass --channel"
            )
        sid, matched_topic = matches[0]
        if not self._state.is_read_only_stream(self._settings, sid):
            raise ExternalNotFoundError(f"Unknown thread: {topic_ref!r}")
        msgs = self._fetch_topic_messages(sid, matched_topic, limit=limit)
        if not msgs:
            raise ExternalNotFoundError(f"Unknown thread: {topic_ref!r}")
        return self._format_messages(msgs)

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        """Unconditionally reject opening threads on read-only Zulip channels."""
        _ = (title, text, request_id)
        raise ValueError(
            f"Channel {channel!r} is read-only; open-thread is not allowed"
        )

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        """Unconditionally reject posting messages to read-only Zulip channels."""
        _ = (ref, text, author, request_id)
        raise ValueError(f"Channel {channel!r} is read-only; post is not allowed")

    def _fetch_stream_topics(
        self, stream_id: int, *, strict: bool
    ) -> list[tuple[str, int]]:
        try:
            raw_entries = self._client.get_stream_topic_entries(
                stream_id, timeout=self._settings.send_timeout
            )
        except ZulipApiError as exc:
            if not strict and exc.status in (400, 404):
                logger.warning(
                    "Could not list read-only Zulip topics for stream=%s: %s",
                    stream_id,
                    exc,
                )
                return []
            raise
        empty_name = self._state.empty_topic_display_name
        dedup: dict[str, tuple[str, int]] = {}
        for raw_name, max_id in raw_entries:
            name = normalize_topic(raw_name, empty_name)
            fold = topic_fold(name)
            prev = dedup.get(fold)
            if prev is None or max_id > prev[1]:
                dedup[fold] = (name, max_id)
        return list(dedup.values())

    def _cache_message_timestamps(self, msgs: Sequence[Mapping[str, Any]]) -> None:
        pairs = _extract_timestamps(msgs)
        if not pairs:
            return
        with self._lock:
            for mid, ts in pairs:
                self._msg_ts[mid] = ts

    def _fetch_stream_window(self, stream_id: int) -> list[tuple[int, float]]:
        try:
            msgs, _ = self._client.get_messages(
                anchor="newest",
                num_before=_STREAM_TS_WINDOW,
                num_after=0,
                narrow=[{"operator": "stream", "operand": stream_id}],
                timeout=self._settings.send_timeout,
            )
        except ZulipApiError as exc:
            if exc.status in (400, 404):
                return []
            raise
        return _extract_timestamps(msgs)

    def _fetch_topic_timestamp(
        self, item: tuple[int, int, str]
    ) -> tuple[int, int, float | None, list[tuple[int, float]]]:
        max_id, sid, topic = item
        try:
            msgs, _ = self._client.get_messages(
                anchor="newest",
                num_before=1,
                num_after=0,
                narrow=[
                    {"operator": "stream", "operand": sid},
                    {"operator": "topic", "operand": topic},
                ],
                timeout=self._settings.send_timeout,
            )
        except ZulipApiError as exc:
            if exc.status in (400, 404):
                return (sid, max_id, None, [])
            raise
        pairs = _extract_timestamps(msgs)
        ts = _parse_timestamp(msgs[-1].get("timestamp")) if msgs else None
        return (sid, max_id, ts, pairs)

    def _resolve_timestamps(
        self, selected: Sequence[tuple[int, int, str, str]]
    ) -> dict[tuple[int, int], float]:
        resolved: dict[tuple[int, int], float] = {}
        wanted_by_stream: dict[int, set[int]] = {}
        with self._lock:
            for max_id, sid, _, _ in selected:
                if max_id <= 0:
                    continue
                if (cached := self._msg_ts.get(max_id)) is not None:
                    resolved[(sid, max_id)] = cached
                else:
                    wanted_by_stream.setdefault(sid, set()).add(max_id)

        # Fetch stream-narrow windows (never message_ids, which omit pre-subscription history).
        ordered_streams = sorted(wanted_by_stream)

        def _apply_window(sid: int, pairs: list[tuple[int, float]]) -> None:
            wanted = wanted_by_stream[sid]
            with self._lock:
                for mid, ts in pairs:
                    self._msg_ts[mid] = ts
                    if mid in wanted:
                        resolved[(sid, mid)] = ts

        _run_bounded(
            ordered_streams, self._fetch_stream_window, on_result=_apply_window
        )

        still_missing: list[tuple[int, int, str]] = []
        with self._lock:
            for max_id, sid, topic, _ in selected:
                if max_id <= 0 or (sid, max_id) in resolved:
                    continue
                if (cached := self._msg_ts.get(max_id)) is not None:
                    resolved[(sid, max_id)] = cached
                else:
                    still_missing.append((max_id, sid, topic))

        def _apply_fallback(
            _item: tuple[int, int, str],
            result: tuple[int, int, float | None, list[tuple[int, float]]],
        ) -> None:
            sid, max_id, ts, pairs = result
            with self._lock:
                for mid, mts in pairs:
                    self._msg_ts[mid] = mts
                if ts is not None:
                    self._msg_ts[max_id] = ts
                    resolved[(sid, max_id)] = ts

        _run_bounded(
            still_missing[:_MAX_FALLBACK_TS_FETCHES],
            self._fetch_topic_timestamp,
            on_result=_apply_fallback,
        )
        return resolved

    def _fetch_topic_messages(
        self, stream_id: int, topic: str, *, limit: int | None
    ) -> list[dict[str, Any]]:
        narrow = [
            {"operator": "stream", "operand": stream_id},
            {"operator": "topic", "operand": topic},
        ]
        by_id: dict[int, dict[str, Any]] = {}
        anchor: int | str = "newest"
        max_total = limit if limit is not None else _READ_PAGE_SIZE * _MAX_READ_PAGES
        while len(by_id) < max_total:
            remaining = max_total - len(by_id)
            batch_size = min(remaining, _READ_PAGE_SIZE)
            msgs, _ = self._client.get_messages(
                anchor=anchor,
                num_before=batch_size,
                num_after=0,
                narrow=narrow,
                timeout=self._settings.send_timeout,
            )
            added = 0
            oldest_seen: int | None = None
            for msg in msgs:
                mid = opt_int(msg.get("id"))
                if mid is None or mid <= 0:
                    continue
                if isinstance(anchor, int) and mid >= anchor:
                    continue
                if mid not in by_id:
                    by_id[mid] = msg
                    added += 1
                if oldest_seen is None or mid < oldest_seen:
                    oldest_seen = mid
            if added == 0 or added < batch_size or oldest_seen is None:
                break
            anchor = oldest_seen
        ordered = [by_id[mid] for mid in sorted(by_id)]
        if limit is not None:
            ordered = ordered[-limit:]
        self._cache_message_timestamps(ordered)
        return ordered

    def _format_messages(self, msgs: Sequence[Mapping[str, Any]]) -> str:
        site = self._settings.credentials.site
        bot_id = self._state.bot_user_id
        lines: list[str] = []
        for msg in msgs:
            mid = int(msg["id"])
            sender_id = opt_int(msg.get("sender_id")) or 0
            info = self._state.user_info(sender_id) if sender_id > 0 else None
            sender_name = str(msg.get("sender_full_name") or "")
            if not sender_name and info is not None:
                sender_name = info.full_name
            is_bot = (
                info.is_bot
                if info is not None
                else (bot_id > 0 and sender_id == bot_id)
            )
            role = "agent" if (bot_id > 0 and sender_id == bot_id) else "user"
            content = str(msg.get("content") or "")
            if sender_id > 0:
                body = format_inbound(
                    sender_name, sender_id, content, is_bot=is_bot, site=site
                )
                if not body:
                    body = format_speaker_header(sender_name, sender_id, is_bot=is_bot)
            else:
                body = absolutize_upload_urls(content, site) if site else content
            lines.append(f"[{mid}] {role}: {indent_lines(body)}")
        return "\n".join(lines)
