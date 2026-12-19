"""Zulip realm/user/stream state directory, topic index, and edit-window cache."""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from agentkit.chat._bounded import BoundedDict
from agentkit.chat._zulip_settings import (
    StreamConfig,
    ZulipSettings,
    resolve_read_stream_policy,
    resolve_stream_policy,
    stream_project,
)
from agentkit.chat._zulip_wire import (
    ZULIP_DEFAULT_MAX_CONTENT,
    ZULIP_DEFAULT_MAX_TOPIC,
    ZULIP_DEFAULT_MAX_UPLOAD_MIB,
    is_positive_id,
    parse_message_ids,
    parse_speaker_header,
    topic_fold,
)

if TYPE_CHECKING:
    from agentkit.chat._core import Core

_SENT_CACHE_MAX = 10_000
_GUEST_ROLE = 600
_TOMBSTONE_RE = re.compile(r" \[merged-[0-9]+(?:-[0-9]+)?\]$")

__all__ = ["RealmState", "StreamInfo", "UserInfo", "is_merge_tombstone", "opt_int"]


def is_merge_tombstone(key: str) -> bool:
    return bool(_TOMBSTONE_RE.search(key))


def opt_int(val: object) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _parse_iso_epoch(raw: str) -> float | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


@dataclass(frozen=True, slots=True)
class UserInfo:
    user_id: int
    full_name: str
    is_bot: bool
    is_guest: bool


@dataclass(frozen=True, slots=True)
class StreamInfo:
    stream_id: int
    name: str
    invite_only: bool


def _parse_user(raw: Mapping[str, Any]) -> UserInfo | None:
    uid = opt_int(raw.get("user_id"))
    if uid is None or uid <= 0:
        return None
    name = str(raw.get("full_name") or "")
    is_bot = bool(raw.get("is_bot", False))
    role = opt_int(raw.get("role"))
    is_guest = bool(raw.get("is_guest", False)) or role == _GUEST_ROLE
    return UserInfo(user_id=uid, full_name=name, is_bot=is_bot, is_guest=is_guest)


def _parse_stream(
    raw: Mapping[str, Any], prev: StreamInfo | None = None
) -> StreamInfo | None:
    sid = opt_int(raw.get("stream_id"))
    if sid is None or sid <= 0:
        return None
    name = str(raw.get("name") or (prev.name if prev else ""))
    raw_priv = raw.get("invite_only")
    invite_only = (
        raw_priv
        if isinstance(raw_priv, bool)
        else (prev.invite_only if prev else False)
    )
    return StreamInfo(stream_id=sid, name=name, invite_only=invite_only)


class RealmState:
    """Thread-safe snapshot of Zulip realm config, users, streams, and topic keys."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bot_user_id: int = 0
        self._bot_full_name: str = ""
        self._max_message_length: int = ZULIP_DEFAULT_MAX_CONTENT
        self._max_topic_length: int = ZULIP_DEFAULT_MAX_TOPIC
        self._max_file_upload_size_mib: int = ZULIP_DEFAULT_MAX_UPLOAD_MIB
        self._allow_message_editing: bool = True
        self._edit_limit_seconds: int | None = None
        self._empty_topic_display_name: str = "general chat"
        self._typing_started_wait_ms: int = 10_000
        self._feature_level: int = 0
        self._users: dict[int, UserInfo] = {}
        self._streams: dict[int, StreamInfo] = {}
        self._subscribed_stream_ids: set[int] = set()
        self._sent_ts: BoundedDict[int, float] = BoundedDict(_SENT_CACHE_MAX)
        self._msg_senders: BoundedDict[int, tuple[int, str]] = BoundedDict(
            _SENT_CACHE_MAX
        )
        self._reply_prefixes: BoundedDict[int, str] = BoundedDict(_SENT_CACHE_MAX)
        self._file_links: BoundedDict[int, tuple[str, ...]] = BoundedDict(
            _SENT_CACHE_MAX
        )
        self._topic_keys: dict[tuple[int, str], str] = {}

    @property
    def bot_user_id(self) -> int:
        with self._lock:
            return self._bot_user_id

    @property
    def bot_full_name(self) -> str:
        with self._lock:
            return self._bot_full_name

    @property
    def max_message_length(self) -> int:
        with self._lock:
            return self._max_message_length

    @property
    def max_topic_length(self) -> int:
        with self._lock:
            return self._max_topic_length

    @property
    def max_file_upload_bytes(self) -> int:
        with self._lock:
            return self._max_file_upload_size_mib * 1024 * 1024

    @property
    def allow_message_editing(self) -> bool:
        with self._lock:
            return self._allow_message_editing

    @property
    def edit_limit_seconds(self) -> int | None:
        with self._lock:
            return self._edit_limit_seconds

    @property
    def empty_topic_display_name(self) -> str:
        with self._lock:
            return self._empty_topic_display_name

    @property
    def typing_started_wait_ms(self) -> int:
        with self._lock:
            return self._typing_started_wait_ms

    @property
    def feature_level(self) -> int:
        with self._lock:
            return self._feature_level

    def _apply_realm_limits_locked(
        self, data: Mapping[str, Any], *, prefix: str = ""
    ) -> None:
        if (ml := opt_int(data.get("max_message_length"))) is not None and ml > 0:
            self._max_message_length = ml
        if (tl := opt_int(data.get("max_topic_length"))) is not None and tl > 0:
            self._max_topic_length = tl
        if (
            ul := opt_int(data.get("max_file_upload_size_mib"))
        ) is not None and ul >= 0:
            self._max_file_upload_size_mib = ul
        allow_edit = data.get(f"{prefix}allow_message_editing")
        if isinstance(allow_edit, bool):
            self._allow_message_editing = allow_edit
        lim_key = f"{prefix}message_content_edit_limit_seconds"
        if lim_key in data:
            raw_lim = data[lim_key]
            if raw_lim is None:
                self._edit_limit_seconds = None
            elif (iv := opt_int(raw_lim)) is not None:
                self._edit_limit_seconds = iv if iv > 0 else None
        empty_name = data.get(f"{prefix}empty_topic_display_name")
        if isinstance(empty_name, str) and empty_name:
            self._empty_topic_display_name = empty_name

    def apply_register(self, data: Mapping[str, Any]) -> None:
        with self._lock:
            if (uid := opt_int(data.get("user_id"))) is not None and uid > 0:
                self._bot_user_id = uid
            if (fl := opt_int(data.get("zulip_feature_level"))) is not None and fl >= 0:
                self._feature_level = fl
            self._apply_realm_limits_locked(data, prefix="realm_")
            tw = opt_int(data.get("server_typing_started_wait_period_milliseconds"))
            if tw is not None and tw > 0:
                self._typing_started_wait_ms = tw

            self._users.clear()
            for key in ("realm_users", "realm_non_active_users", "cross_realm_bots"):
                raw_list = data.get(key)
                if isinstance(raw_list, list):
                    for entry in raw_list:
                        if isinstance(entry, Mapping) and (u := _parse_user(entry)):
                            self._users[u.user_id] = u
            if self._bot_user_id in self._users:
                self._bot_full_name = self._users[self._bot_user_id].full_name

            self._streams.clear()
            self._subscribed_stream_ids.clear()
            for s_key in ("streams", "unsubscribed", "never_subscribed"):
                self._upsert_streams_locked(data.get(s_key))
            self._upsert_streams_locked(data.get("subscriptions"), subscribe=True)

    def apply_realm_event(self, event: Mapping[str, Any]) -> None:
        op = event.get("op")
        updates: dict[str, Any] = {}
        if op == "update" and isinstance(event.get("property"), str):
            updates[event["property"]] = event.get("value")
        elif op == "update_dict" and isinstance(event.get("data"), Mapping):
            updates.update(event["data"])
        if updates:
            with self._lock:
                self._apply_realm_limits_locked(updates)

    def apply_realm_user_event(self, event: Mapping[str, Any]) -> None:
        op = event.get("op")
        person = event.get("person")
        if not isinstance(person, Mapping):
            return
        uid = opt_int(person.get("user_id"))
        if uid is None or uid <= 0:
            return
        with self._lock:
            if op == "add":
                if u := _parse_user(person):
                    self._users[u.user_id] = u
                    if u.user_id == self._bot_user_id:
                        self._bot_full_name = u.full_name
            elif op == "update":
                prev = self._users.get(uid)
                name = str(person.get("full_name", prev.full_name if prev else ""))
                is_bot = bool(person.get("is_bot", prev.is_bot if prev else False))
                role = opt_int(person.get("role"))
                is_guest = (
                    role == _GUEST_ROLE
                    if role is not None
                    else bool(person.get("is_guest", prev.is_guest if prev else False))
                )
                self._users[uid] = UserInfo(uid, name, is_bot, is_guest)
                if uid == self._bot_user_id:
                    self._bot_full_name = name

    def _upsert_streams_locked(self, raw: object, *, subscribe: bool = False) -> None:
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            sid = opt_int(item.get("stream_id"))
            if sid is None or sid <= 0:
                continue
            if s := _parse_stream(item, self._streams.get(sid)):
                self._streams[s.stream_id] = s
                if subscribe:
                    self._subscribed_stream_ids.add(s.stream_id)

    def apply_stream_event(self, event: Mapping[str, Any]) -> None:
        op = event.get("op")
        with self._lock:
            if op == "create":
                self._upsert_streams_locked(event.get("streams"))
            elif op == "delete":
                if isinstance(raw := event.get("streams"), list):
                    for item in raw:
                        if isinstance(item, Mapping) and (
                            sid := opt_int(item.get("stream_id"))
                        ):
                            self._streams.pop(sid, None)
                            self._subscribed_stream_ids.discard(sid)
            elif op == "update":
                sid = opt_int(event.get("stream_id"))
                if sid is None or sid <= 0:
                    return
                prev = self._streams.get(sid)
                name = str(event.get("name", prev.name if prev else ""))
                invite_only = (
                    prev.invite_only
                    if prev is not None
                    else bool(event.get("invite_only", False))
                )
                prop, val = event.get("property"), event.get("value")
                if prop == "name" and isinstance(val, str):
                    name = val
                elif prop == "invite_only" and isinstance(val, bool):
                    invite_only = val
                self._streams[sid] = StreamInfo(sid, name, invite_only)

    def apply_subscription_event(self, event: Mapping[str, Any]) -> None:
        op, subs = event.get("op"), event.get("subscriptions")
        if not isinstance(subs, list):
            return
        with self._lock:
            if op == "add":
                self._upsert_streams_locked(subs, subscribe=True)
            elif op == "remove":
                for item in subs:
                    if isinstance(item, Mapping) and (
                        sid := opt_int(item.get("stream_id"))
                    ):
                        self._subscribed_stream_ids.discard(sid)

    def user_info(self, user_id: int) -> UserInfo | None:
        with self._lock:
            return self._users.get(user_id)

    def _policy_locked(
        self, settings: ZulipSettings, stream_id: int
    ) -> StreamConfig | None:
        info = self._streams.get(stream_id)
        return resolve_stream_policy(
            settings,
            stream_id,
            subscribed=stream_id in self._subscribed_stream_ids,
            invite_only=info.invite_only if info is not None else None,
        )

    def stream_policy(
        self, settings: ZulipSettings, stream_id: int
    ) -> StreamConfig | None:
        """Evaluate the single stream policy for `stream_id` against live realm state."""
        with self._lock:
            return self._policy_locked(settings, stream_id)

    def allowed_stream_ids(self, settings: ZulipSettings) -> frozenset[int]:
        """Return all stream IDs currently allowed by `settings` and live subscriptions."""
        with self._lock:
            candidates = settings.stream_ids | self._subscribed_stream_ids
            return frozenset(
                sid
                for sid in candidates
                if self._policy_locked(settings, sid) is not None
            )

    def _read_only_locked(self, settings: ZulipSettings, stream_id: int) -> bool:
        if self._policy_locked(settings, stream_id) is not None:
            return False
        info = self._streams.get(stream_id)
        return resolve_read_stream_policy(
            settings,
            stream_id,
            subscribed=stream_id in self._subscribed_stream_ids,
            invite_only=info.invite_only if info is not None else None,
        )

    def is_read_only_stream(self, settings: ZulipSettings, stream_id: int) -> bool:
        with self._lock:
            return self._read_only_locked(settings, stream_id)

    def read_only_stream_ids(self, settings: ZulipSettings) -> frozenset[int]:
        with self._lock:
            candidates = settings.read_streams | self._subscribed_stream_ids
            return frozenset(
                sid for sid in candidates if self._read_only_locked(settings, sid)
            )

    def stream_name(self, stream_id: int) -> str:
        with self._lock:
            info = self._streams.get(stream_id)
            return info.name if info is not None else ""

    def stream_label(self, stream_id: int) -> str:
        with self._lock:
            info = self._streams.get(stream_id)
            return f"#{info.name}" if (info is not None and info.name) else ""

    def record_sent(self, msg_id: int, ts: float) -> None:
        with self._lock:
            self._sent_ts[msg_id] = ts

    def sent_timestamp(self, msg_id: int) -> float | None:
        with self._lock:
            return self._sent_ts.get(msg_id)

    def is_known_bot_message(self, msg_id: int) -> bool:
        with self._lock:
            return msg_id in self._sent_ts

    def record_message_sender(
        self, msg_id: int, sender_id: int, sender_name: str
    ) -> None:
        if msg_id <= 0 or sender_id <= 0:
            return
        with self._lock:
            self._msg_senders[msg_id] = (sender_id, sender_name)

    def message_sender(self, msg_id: int) -> tuple[int, str] | None:
        with self._lock:
            return self._msg_senders.get(msg_id)

    def record_reply_prefix(self, msg_id: int, prefix: str) -> None:
        if msg_id > 0 and prefix:
            with self._lock:
                self._reply_prefixes[msg_id] = prefix

    def get_reply_prefix(self, msg_id: int) -> str | None:
        with self._lock:
            return self._reply_prefixes.get(msg_id)

    def record_file_links(self, msg_id: int, links: Sequence[str]) -> None:
        if msg_id > 0 and links:
            with self._lock:
                self._file_links[msg_id] = tuple(links)

    def get_file_links(self, msg_id: int) -> tuple[str, ...] | None:
        with self._lock:
            return self._file_links.get(msg_id)

    def tracked_topic_folds(self, stream_id: int) -> set[str]:
        with self._lock:
            return {fold for sid, fold in self._topic_keys if sid == stream_id}

    def rebuild_topic_index(
        self, core: Core, prefix: str, stream_ids: frozenset[int]
    ) -> None:
        """Rebuild `(stream_id, fold) -> key` and seed agent timestamps from Core."""
        new_index: dict[tuple[int, str], str] = {}
        seeded_ts: list[tuple[int, float]] = []
        seeded_senders: list[tuple[int, int, str]] = []
        remote_replies: list[int] = []
        remote_files: list[int] = []
        for sid in sorted(stream_ids):
            project = stream_project(prefix, sid)
            for summary in core.list_threads(project):
                if is_merge_tombstone(summary.key) and summary.status == "done":
                    continue
                slot = (sid, topic_fold(summary.key))
                if slot not in new_index or summary.status == "open":
                    new_index[slot] = summary.key
                for msg, ext_id in core.list_message_records(project, summary.key):
                    if not ext_id:
                        continue
                    try:
                        mids = parse_message_ids(ext_id)
                    except ValueError:
                        continue
                    if msg.role == "user":
                        if parsed := parse_speaker_header(msg.text):
                            seeded_senders.append((mids[0], parsed[0], parsed[1]))
                        continue
                    if msg.reply_to:
                        remote_replies.append(mids[0])
                    if msg.files:
                        remote_files.append(mids[0])
                    epoch = _parse_iso_epoch(msg.ts)
                    if epoch is not None:
                        for mid in mids:
                            seeded_ts.append((mid, epoch))
        with self._lock:
            self._topic_keys = new_index
            for mid, epoch in seeded_ts:
                if mid not in self._sent_ts:
                    self._sent_ts[mid] = epoch
            for mid, uid, name in seeded_senders:
                if mid not in self._msg_senders:
                    self._msg_senders[mid] = (uid, name)
            for mid in remote_replies:
                if mid not in self._reply_prefixes:
                    self._reply_prefixes[mid] = ""
            for mid in remote_files:
                if mid not in self._file_links:
                    self._file_links[mid] = ()

    def tracked_key(self, stream_id: int, topic: str) -> str | None:
        with self._lock:
            return self._topic_keys.get((stream_id, topic_fold(topic)))

    def track_key(self, stream_id: int, key: str) -> None:
        with self._lock:
            self._topic_keys[(stream_id, topic_fold(key))] = key

    def untrack_key(self, stream_id: int, key: str) -> None:
        with self._lock:
            slot = (stream_id, topic_fold(key))
            if self._topic_keys.get(slot) == key:
                del self._topic_keys[slot]

    def highest_user_ext_id(self, core: Core, project: str) -> int | None:
        """Return the highest inbound (`role == 'user'`) numeric `ext_id` in `project`."""
        highest: int | None = None
        for summary in core.list_threads(project):
            for msg, ext_id in core.list_message_records(project, summary.key):
                if msg.role == "user" and is_positive_id(ext_id):
                    mid = int(ext_id)
                    if highest is None or mid > highest:
                        highest = mid
        return highest
