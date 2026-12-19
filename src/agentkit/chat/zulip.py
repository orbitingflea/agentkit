"""Zulip frontend adapter (`ZulipAdapter`) and `agentkit-chat-zulip` runner facade."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from typing import Any

from agentkit.chat._attachments import FileInput, resolve_attachments
from agentkit.chat._bounded import KeyedLocks
from agentkit.chat._router import Router
from agentkit.chat._types import Channel, DeliveryUnknown, PartialDelivery
from agentkit.chat._validate import require_str
from agentkit.chat._zulip_events import RealmState
from agentkit.chat._zulip_http import ZulipApiError, ZulipClient, ZulipTransportError
from agentkit.chat._zulip_ingest import ZulipIngest
from agentkit.chat._zulip_outbound import (
    LocalEchoTracker,
    TopicCreateGate,
    build_reply_prefix,
    compose_outbound_body,
    delete_message_ids,
    format_operator_ping,
    is_uncertain_write_error,
    resolve_edit_decorations,
    send_chunk_with_reconcile,
    upload_attachments,
    write_with_429_retry,
)
from agentkit.chat._zulip_read import ZulipReadBackend
from agentkit.chat._zulip_settings import (
    DEFAULT_ADOPT_HISTORY,
    DEFAULT_LOCAL_ECHO_TIMEOUT,
    DEFAULT_POLL_TIMEOUT,
    DEFAULT_SEND_TIMEOUT,
    ENV_T3_TOKEN,
    ENV_ZULIP_CONFIG,
    ENV_ZULIP_RC,
    StreamConfig,
    ZulipCredentials,
    ZulipSettings,
    check_positive_int,
    load_zuliprc,
    parse_stream_project,
    stream_project,
)
from agentkit.chat._zulip_typing import TypingManager
from agentkit.chat._zulip_wire import (
    ZULIP_DEFAULT_MAX_CONTENT,
    is_positive_id,
    neutralize_outbound_mentions,
    parse_message_ids,
    plan_edit,
    require_text,
    split_message,
    topic_fold,
)

__all__ = [
    "ENV_T3_TOKEN",
    "ENV_ZULIP_CONFIG",
    "ENV_ZULIP_RC",
    "ZULIP_DEFAULT_MAX_CONTENT",
    "StreamConfig",
    "ZulipAdapter",
    "ZulipApiError",
    "ZulipClient",
    "ZulipCredentials",
    "ZulipReadBackend",
    "ZulipTransportError",
    "cli_entrypoint",
    "load_zuliprc",
]

logger = logging.getLogger("agentkit.chat.zulip")


class ZulipAdapter:
    """Zero-dependency Zulip REST + event-queue `Adapter`."""

    __slots__ = (
        "_client",
        "_create_gate",
        "_echo",
        "_ingest",
        "_read_backend",
        "_settings",
        "_sleep",
        "_state",
        "_topic_locks",
        "_typing",
    )

    supports_reply = True
    supports_files = True
    supports_edit_append = False

    def __init__(
        self,
        *,
        credentials: ZulipCredentials,
        streams: Sequence[int | StreamConfig | Mapping[str, Any]] = (),
        listen_public_streams: bool = False,
        listen_private_streams: bool = False,
        blocked_stream_ids: Collection[int] | None = None,
        read_public_streams: bool = False,
        read_private_streams: bool = False,
        read_streams: Collection[int] = (),
        blocked_read_stream_ids: Collection[int] | None = (),
        allowed_user_ids: Collection[int] | None = None,
        allow_guests: bool = False,
        project: str = "zulip",
        adopt_history: int = DEFAULT_ADOPT_HISTORY,
        send_timeout: float = DEFAULT_SEND_TIMEOUT,
        poll_timeout: float = DEFAULT_POLL_TIMEOUT,
        operator_user_id: int | None = None,
        local_echo_timeout: float = DEFAULT_LOCAL_ECHO_TIMEOUT,
        client: ZulipClient | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        settings = ZulipSettings.from_kwargs(
            credentials=credentials,
            streams=streams,
            listen_public_streams=listen_public_streams,
            listen_private_streams=listen_private_streams,
            blocked_stream_ids=blocked_stream_ids,
            read_public_streams=read_public_streams,
            read_private_streams=read_private_streams,
            read_streams=read_streams,
            blocked_read_stream_ids=blocked_read_stream_ids,
            allowed_user_ids=allowed_user_ids,
            allow_guests=allow_guests,
            project=project,
            adopt_history=adopt_history,
            send_timeout=send_timeout,
            poll_timeout=poll_timeout,
            operator_user_id=operator_user_id,
            local_echo_timeout=local_echo_timeout,
            clock=clock,
        )
        self._settings = settings
        self._sleep = sleep
        self._client = (
            client
            if client is not None
            else ZulipClient(credentials, timeout=settings.send_timeout)
        )
        self._state = RealmState()
        self._typing = TypingManager(self._client, self._state)
        self._echo = LocalEchoTracker()
        self._create_gate = TopicCreateGate()
        self._ingest = ZulipIngest(
            settings,
            self._client,
            self._state,
            self._typing,
            self._echo,
            self._create_gate,
        )
        self._read_backend: ZulipReadBackend | None = (
            ZulipReadBackend(settings, self._client, self._state)
            if settings.has_read_only_policy
            else None
        )
        self._topic_locks: KeyedLocks[tuple[int, str]] = KeyedLocks()

    @property
    def read_backend(self) -> ZulipReadBackend | None:
        """Read-only `ExternalBackend` when read-only stream policy is configured."""
        return self._read_backend

    def bind(self, router: Router) -> None:
        """Bind `Router` so inbound Zulip events ingest and wake sessions."""
        self._ingest.bind(router)

    def owns_project(self, project: str) -> bool:
        try:
            self._require_stream(project)
            return True
        except ValueError:
            return False

    def list_channels(self) -> list[Channel]:
        return [
            Channel(
                id=stream_project(self._settings.project, sid),
                label=self._state.stream_label(sid),
            )
            for sid in sorted(self._state.allowed_stream_ids(self._settings))
        ]

    def _require_stream(self, project: str) -> int:
        return parse_stream_project(
            self._settings.project,
            self._state.allowed_stream_ids(self._settings),
            project,
        )

    def resolve_channel_project(self, channel_id: int | str | None = None) -> str:
        """Resolve a stream ID or project name to an allowed Zulip project."""
        if channel_id is None:
            allowed = sorted(self._state.allowed_stream_ids(self._settings))
            if len(allowed) == 1:
                return stream_project(self._settings.project, allowed[0])
            if not allowed:
                raise ValueError("No allowed Zulip streams are currently available")
            raise ValueError("Pass --channel; multiple Zulip streams are configured")
        if isinstance(channel_id, str):
            if channel_id.startswith(f"{self._settings.project}-"):
                self._require_stream(channel_id)
                return channel_id
            if not is_positive_id(channel_id):
                raise ValueError(f"Unknown channel: {channel_id!r}")
            sid = int(channel_id)
        else:
            sid = check_positive_int(channel_id, "channel_id")
        if self._state.stream_policy(self._settings, sid) is None:
            raise ValueError(f"Zulip stream is not in allowed streams: {sid}")
        return stream_project(self._settings.project, sid)

    @contextlib.contextmanager
    def create_thread(self, project: str, title: str) -> Generator[str]:
        """Reserve a unique Zulip topic name and gate inbound ingest until committed."""
        sid = self._require_stream(project)
        clean = " ".join(require_str(title, "title", non_empty=False).split())
        if not clean:
            raise ValueError("title must be non-empty")
        existing = self._state.tracked_topic_folds(sid)
        if (core := self._ingest.core) is not None:
            existing.update(topic_fold(s.key) for s in core.list_threads(project))
        try:
            remote_topics = self._client.get_stream_topics(
                sid, timeout=self._settings.send_timeout
            )
            existing.update(topic_fold(name) for name in remote_topics)
        except ZulipApiError as exc:
            if exc.status not in (400, 404):
                raise
            logger.warning(
                "Could not list existing Zulip topics for stream=%s: %s", sid, exc
            )
        topic, gate = self._create_gate.reserve(
            sid,
            clean,
            existing,
            max_length=self._state.max_topic_length,
            pending_operator_ping=self._settings.operator_user_id is not None,
        )
        succeeded = False
        try:
            yield topic
            succeeded = True
        finally:
            core_now = self._ingest.core
            committed = succeeded or (
                core_now is not None
                and core_now.find_thread_by_key(project, topic) is not None
            )
            if committed:
                self._state.track_key(sid, topic)
            self._create_gate.release(
                sid, topic, gate, clear_operator_ping=not committed
            )

    def send(
        self,
        project: str,
        key: str,
        text: str = "",
        *,
        reply_to: str | None = None,
        files: Sequence[FileInput] = (),
    ) -> str:
        sid = self._require_stream(project)
        topic = require_str(key, "thread key", non_empty=True)
        target_id = parse_message_ids(reply_to)[0] if reply_to is not None else None
        if isinstance(files, str) or not isinstance(files, Sequence):
            raise TypeError(
                "files must be a sequence of path strings or (name, file) pairs"
            )
        deadline = time.monotonic() + self._settings.send_timeout
        with contextlib.ExitStack() as stack:
            atts = resolve_attachments(files, stack)
            raw_text = (
                require_str(text, "text", non_empty=False)
                if atts
                else require_text(text)
            )
            safe_text = (
                neutralize_outbound_mentions(raw_text) if raw_text.strip() else ""
            )
            reply_prefix = (
                build_reply_prefix(
                    site=self._settings.credentials.site,
                    stream_id=sid,
                    topic=topic,
                    target_msg_id=target_id,
                    state=self._state,
                    client=self._client,
                    timeout=max(0.1, deadline - time.monotonic()),
                )
                if target_id is not None
                else None
            )
            needs_op_ping = self._create_gate.has_operator_ping(sid, topic)
            op_mention = (
                format_operator_ping(
                    self._state, self._settings.operator_user_id, safe_text
                )
                if needs_op_ping
                else None
            )
            file_links = upload_attachments(
                atts,
                state=self._state,
                client=self._client,
                sleep=self._sleep,
                deadline=deadline,
            )
        composed = compose_outbound_body(
            safe_text,
            reply_prefix=reply_prefix,
            operator_mention=op_mention,
            file_links=file_links,
        )
        chunks = split_message(composed, limit=self._state.max_message_length)
        self._typing.stop_sync(sid, topic)
        sent: list[int] = []
        with self._topic_locks.acquire((sid, topic_fold(topic))):
            for chunk in chunks:
                try:
                    mid = send_chunk_with_reconcile(
                        client=self._client,
                        echo=self._echo,
                        queue_id=self._ingest.active_queue_id,
                        stream_id=sid,
                        topic=topic,
                        chunk=chunk,
                        deadline=deadline,
                        echo_timeout=self._settings.local_echo_timeout,
                        sent=sent,
                        sleep=self._sleep,
                    )
                except DeliveryUnknown:
                    if needs_op_ping and not sent:
                        self._create_gate.consume_operator_ping(sid, topic)
                    raise
                sent.append(mid)
                self._state.record_sent(mid, self._settings.clock())
                self._state.record_message_sender(
                    mid, self._state.bot_user_id, self._state.bot_full_name
                )
                if needs_op_ping:
                    self._create_gate.consume_operator_ping(sid, topic)
                    needs_op_ping = False
        if reply_prefix:
            self._state.record_reply_prefix(sent[0], reply_prefix)
        if file_links:
            self._state.record_file_links(sent[0], file_links)
        return ",".join(map(str, sent))

    def can_edit(self, msg_id: str, text: str, *, allow_append: bool = False) -> bool:
        _ = allow_append
        if not self._state.allow_message_editing:
            return False
        if not isinstance(text, str) or not text.strip():
            return False
        try:
            mids = parse_message_ids(msg_id)
        except ValueError:
            return False
        safe = neutralize_outbound_mentions(text)
        cached_reply = self._state.get_reply_prefix(mids[0])
        cached_files = self._state.get_file_links(mids[0])
        composed = compose_outbound_body(
            safe,
            reply_prefix=cached_reply if cached_reply else None,
            file_links=cached_files if cached_files else (),
        )
        chunks = split_message(composed, limit=self._state.max_message_length)
        if len(chunks) > len(mids):
            return False
        limit_s = self._state.edit_limit_seconds
        if limit_s is not None and limit_s > 0:
            now = self._settings.clock()
            for mid in mids:
                ts = self._state.sent_timestamp(mid)
                if ts is not None and (now - ts) >= limit_s:
                    return False
        return True

    def edit(
        self,
        project: str,
        key: str,
        msg_id: str,
        text: str,
        *,
        has_files: bool = False,
    ) -> str:
        sid = self._require_stream(project)
        topic = require_str(key, "thread key", non_empty=True)
        mids = parse_message_ids(msg_id)
        if not isinstance(has_files, bool):
            raise TypeError("has_files must be a bool")
        safe = neutralize_outbound_mentions(require_text(text))
        deadline = time.monotonic() + self._settings.send_timeout
        reply_prefix, file_links = resolve_edit_decorations(
            mids,
            has_files=has_files,
            state=self._state,
            client=self._client,
            timeout=max(0.1, deadline - time.monotonic()),
        )
        composed = compose_outbound_body(
            safe, reply_prefix=reply_prefix, file_links=file_links
        )
        chunks = split_message(composed, limit=self._state.max_message_length)
        plan = plan_edit(mids, chunks)
        surv = list(mids)
        with self._topic_locks.acquire((sid, topic_fold(topic))):
            for idx, (mid, chunk) in enumerate(plan.edits):
                try:
                    write_with_429_retry(
                        lambda t, m=mid, c=chunk: self._client.edit_message(
                            m, c, timeout=t
                        ),
                        deadline,
                        sleep=self._sleep,
                    )
                except Exception as exc:
                    vis = ",".join(map(str, surv))
                    if is_uncertain_write_error(exc):
                        raise DeliveryUnknown(exc, visible_ext_id=vis or None) from exc
                    if idx > 0:
                        raise PartialDelivery(vis, exc) from exc
                    raise
            if plan.drops:
                delete_message_ids(
                    plan.drops,
                    surv,
                    client=self._client,
                    mutated=True,
                    deadline=deadline,
                    sleep=self._sleep,
                )
        if reply_prefix:
            self._state.record_reply_prefix(surv[0], reply_prefix)
        if file_links:
            self._state.record_file_links(surv[0], file_links)
        return ",".join(map(str, surv))

    def delete(self, project: str, key: str, msg_id: str) -> None:
        sid = self._require_stream(project)
        topic = require_str(key, "thread key", non_empty=True)
        mids = parse_message_ids(msg_id)
        deadline = time.monotonic() + self._settings.send_timeout
        surv = list(mids)
        with self._topic_locks.acquire((sid, topic_fold(topic))):
            delete_message_ids(
                mids,
                surv,
                client=self._client,
                mutated=False,
                deadline=deadline,
                sleep=self._sleep,
            )

    def set_busy(self, project: str, key: str, busy: bool) -> None:
        sid = self._require_stream(project)
        topic = require_str(key, "thread key", non_empty=True)
        if not isinstance(busy, bool):
            raise TypeError("busy must be a bool")
        self._typing.set_busy(sid, topic, busy)

    def wait_ready(self, timeout: float = 5.0) -> bool:
        """Wait until the initial Zulip `/register` and catch-up sync complete."""
        return self._ingest.wait_ready(timeout=timeout)

    def run(self) -> None:
        """Run the Zulip event loop until `stop()` is called."""
        self._typing.reopen()
        try:
            self._ingest.run()
        finally:
            self._typing.close()

    def stop(self) -> None:
        """Signal the Zulip event loop and typing worker to shut down cleanly."""
        self._ingest.stop()
        self._typing.close()


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit-chat-zulip` bridge connecting Zulip topics to T3 Code."""
    from agentkit.chat._zulip_cli import run

    return run(argv)
