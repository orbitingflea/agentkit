"""Single ordered Zulip event consumer loop and inbound message adoption."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from agentkit.chat._zulip_events import RealmState, opt_int
from agentkit.chat._zulip_http import ZulipApiError, ZulipClient, ZulipTransportError
from agentkit.chat._zulip_outbound import LocalEchoTracker, TopicCreateGate
from agentkit.chat._zulip_settings import ZulipSettings, stream_project
from agentkit.chat._zulip_sync import (
    catch_up_streams,
    handle_update_message,
    reconcile_offline_renames,
)
from agentkit.chat._zulip_typing import TypingManager
from agentkit.chat._zulip_wire import (
    extract_near_message_ids,
    format_inbound,
    is_direct_bot_mention,
    is_empty_topic,
    normalize_topic,
    parse_message_ids,
    topic_fold,
    topic_title,
)

if TYPE_CHECKING:
    from agentkit.chat._core import Core
    from agentkit.chat._router import Router

logger = logging.getLogger("agentkit.chat.zulip")

EVENT_TYPES = (
    "message",
    "update_message",
    "stream",
    "subscription",
    "realm",
    "realm_user",
)
_MAX_BACKOFF_SECONDS = 30.0

__all__ = ["EVENT_TYPES", "ZulipIngest"]


class ZulipIngest:
    """Single-consumer Zulip event loop with gap-free reconnect and topic adoption."""

    def __init__(
        self,
        settings: ZulipSettings,
        client: ZulipClient,
        state: RealmState,
        typing: TypingManager,
        echo: LocalEchoTracker,
        create_gate: TopicCreateGate,
    ) -> None:
        self._settings = settings
        self._client = client
        self._state = state
        self._typing = typing
        self._echo = echo
        self._create_gate = create_gate
        self._router: Router | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._queue_id: str | None = None

    @property
    def active_queue_id(self) -> str | None:
        with self._lock:
            return self._queue_id

    @property
    def core(self) -> Core | None:
        router = self._get_router()
        return router.core if router is not None else None

    def bind(self, router: Router) -> None:
        with self._lock:
            self._router = router
        self._state.rebuild_topic_index(
            router.core,
            self._settings.project,
            self._state.allowed_stream_ids(self._settings),
        )

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready.wait(timeout=timeout)

    def stop(self) -> None:
        self._stop.set()
        self._echo.cancel_all()
        with self._lock:
            qid = self._queue_id
        if qid:
            with contextlib.suppress(ZulipApiError, ZulipTransportError):
                self._client.delete_event_queue(qid, timeout=3.0)

    def run(self) -> None:
        """Run the blocking register -> reconcile -> catch-up -> poll loop until `stop()`."""
        self._stop.clear()
        self._ready.clear()
        backoff = 1.0
        while not self._stop.is_set():
            try:
                queue_id, last_event_id = self._connect_and_sync()
                backoff = 1.0
                self._ready.set()
                self._poll_loop(queue_id, last_event_id)
            except ZulipApiError as exc:
                if exc.status in (401, 403):
                    raise RuntimeError(
                        f"Zulip authentication failed ({exc.status}): {exc.msg}"
                    ) from None
                if self._stop.is_set():
                    break
                delay = (
                    exc.retry_after
                    if (exc.status == 429 and exc.retry_after is not None)
                    else backoff
                )
                logger.warning("Zulip sync failed (%s); retrying in %.1fs", exc, delay)
                self._stop.wait(timeout=delay)
                backoff = min(backoff * 2.0, _MAX_BACKOFF_SECONDS)
            except ZulipTransportError as exc:
                if self._stop.is_set():
                    break
                logger.warning(
                    "Zulip connection failed (%s); retrying in %.1fs", exc, backoff
                )
                self._stop.wait(timeout=backoff)
                backoff = min(backoff * 2.0, _MAX_BACKOFF_SECONDS)
            finally:
                self._echo.cancel_all()
                with self._lock:
                    qid = self._queue_id
                    self._queue_id = None
                if qid and self._stop.is_set():
                    with contextlib.suppress(ZulipApiError, ZulipTransportError):
                        self._client.delete_event_queue(qid, timeout=3.0)

    def _connect_and_sync(self) -> tuple[str, int]:
        reg = self._client.register(
            event_types=EVENT_TYPES, timeout=self._settings.send_timeout
        )
        queue_id = reg.get("queue_id")
        last_event_id = opt_int(reg.get("last_event_id"))
        if not isinstance(queue_id, str) or not queue_id or last_event_id is None:
            raise ZulipTransportError("Zulip /register returned malformed queue_id")
        with self._lock:
            self._queue_id = queue_id
        self._state.apply_register(reg)
        router = self._get_router()
        if router is not None:
            core = router.core
            self._state.rebuild_topic_index(
                core,
                self._settings.project,
                self._state.allowed_stream_ids(self._settings),
            )
            reconcile_offline_renames(
                core,
                router,
                self._client,
                self._settings,
                self._state,
                self._typing,
                self._stop,
            )
            catch_up_streams(
                core,
                router,
                self._client,
                self._settings,
                self._state,
                self._stop,
                self._handle_message,
            )
        return queue_id, last_event_id

    def _poll_loop(self, queue_id: str, last_event_id: int) -> None:
        failures = 0
        while not self._stop.is_set():
            try:
                events = self._client.get_events(
                    queue_id, last_event_id, timeout=self._settings.poll_timeout
                )
                failures = 0
            except ZulipApiError as exc:
                if self._stop.is_set():
                    return
                if exc.code == "BAD_EVENT_QUEUE_ID":
                    logger.warning("Zulip event queue expired; re-registering")
                    return
                if exc.status in (401, 403):
                    raise
                if exc.status == 429:
                    delay = exc.retry_after if exc.retry_after is not None else 1.0
                    self._stop.wait(timeout=delay)
                    continue
                failures += 1
                if failures >= 3:
                    return
                self._stop.wait(timeout=min(2.0**failures, _MAX_BACKOFF_SECONDS))
                continue
            except ZulipTransportError as exc:
                if self._stop.is_set():
                    return
                failures += 1
                logger.warning("Zulip /events poll failed: %s", exc)
                if failures >= 3:
                    return
                self._stop.wait(timeout=min(2.0**failures, _MAX_BACKOFF_SECONDS))
                continue

            for event in events:
                self._resolve_local_echo(event)
            for event in events:
                if self._stop.is_set():
                    return
                ev_id = opt_int(event.get("id"))
                if ev_id is not None and ev_id > last_event_id:
                    last_event_id = ev_id
                self._dispatch_event(event)

    def _resolve_local_echo(self, event: Mapping[str, Any]) -> None:
        if event.get("type") != "message":
            return
        msg = event.get("message")
        if not isinstance(msg, Mapping):
            return
        local_id = event.get("local_message_id")
        if not isinstance(local_id, str) or not local_id:
            local_id = msg.get("local_message_id")
        mid = opt_int(msg.get("id"))
        if isinstance(local_id, str) and local_id and mid is not None and mid > 0:
            self._echo.resolve(local_id, mid)

    def _get_router(self) -> Router | None:
        with self._lock:
            return self._router

    def _dispatch_event(self, event: Mapping[str, Any]) -> None:
        ev_type = event.get("type")
        if ev_type == "heartbeat":
            return
        if ev_type in ("stream", "subscription"):
            before = self._state.allowed_stream_ids(self._settings)
            if ev_type == "stream":
                self._state.apply_stream_event(event)
            else:
                self._state.apply_subscription_event(event)
            after = self._state.allowed_stream_ids(self._settings)
            if after != before and (router := self._get_router()) is not None:
                self._state.rebuild_topic_index(
                    router.core, self._settings.project, after
                )
            return
        if ev_type == "realm":
            self._state.apply_realm_event(event)
            return
        if ev_type == "realm_user":
            self._state.apply_realm_user_event(event)
            return
        router = self._get_router()
        if router is None:
            return
        if ev_type == "message":
            msg = event.get("message")
            raw_flags = event.get("flags")
            flags = (
                [f for f in raw_flags if isinstance(f, str)]
                if isinstance(raw_flags, list)
                else []
            )
            if isinstance(msg, Mapping):
                self._handle_message(msg, flags, router.core, router)
        elif ev_type == "update_message":
            handle_update_message(
                event, router.core, router, self._settings, self._state, self._typing
            )

    def _is_eligible_human(self, sender_id: int) -> tuple[bool, bool]:
        """Return `(eligible, is_bot)` for `sender_id`."""
        info = self._state.user_info(sender_id)
        is_bot = info.is_bot if info is not None else False
        is_guest = info.is_guest if info is not None else False
        if is_bot:
            return False, True
        allow = self._settings.allowed_user_ids
        if allow is not None:
            return sender_id in allow, False
        if is_guest and not self._settings.allow_guests:
            return False, False
        return True, False

    def _is_quote_reply_to_bot(
        self, content: str, records: Sequence[tuple[Any, str]]
    ) -> bool:
        near_ids = extract_near_message_ids(content)
        if not near_ids:
            return False
        for mid in near_ids:
            if self._state.is_known_bot_message(mid):
                return True
        if records:
            agent_ids: set[int] = set()
            for msg, ext_id in records:
                if msg.role != "agent" or not ext_id:
                    continue
                try:
                    agent_ids.update(parse_message_ids(ext_id))
                except ValueError:
                    continue
            if any(mid in agent_ids for mid in near_ids):
                return True
        return False

    def _handle_message(
        self,
        msg: Mapping[str, Any],
        flags: Sequence[str],
        core: Core,
        router: Router,
    ) -> None:
        if msg.get("type") != "stream":
            return
        sid = opt_int(msg.get("stream_id"))
        mid = opt_int(msg.get("id"))
        sender_id = opt_int(msg.get("sender_id"))
        if sid is None or mid is None or sender_id is None:
            return
        stream_cfg = self._state.stream_policy(self._settings, sid)
        if stream_cfg is None:
            return
        if sender_id == self._state.bot_user_id:
            return
        content = str(msg.get("content") or "")
        eligible, is_bot = self._is_eligible_human(sender_id)
        sender_name = str(msg.get("sender_full_name") or "")
        if not sender_name and (u := self._state.user_info(sender_id)):
            sender_name = u.full_name
        self._state.record_message_sender(mid, sender_id, sender_name)
        body = format_inbound(
            sender_name,
            sender_id,
            content,
            is_bot=is_bot,
            site=self._settings.credentials.site,
        )
        if not body:
            return
        empty_name = self._state.empty_topic_display_name
        raw_topic = normalize_topic(str(msg.get("subject") or ""), empty_name)
        self._create_gate.wait_if_creating(sid, topic_fold(raw_topic), self._stop)
        project = stream_project(self._settings.project, sid)
        existing_key = self._state.tracked_key(sid, raw_topic)
        thread = (
            core.find_thread_by_key(project, existing_key)
            if existing_key is not None
            else core.find_thread_by_key(project, raw_topic)
        )
        if thread is not None:
            existing_key = thread.key
            self._state.track_key(sid, existing_key)
            records = core.list_message_records(project, existing_key)
            if any(ext == str(mid) for _, ext in records):
                return
        else:
            existing_key = None
            records = []

        empty_topic = is_empty_topic(existing_key or raw_topic, empty_name)
        near_ids = extract_near_message_ids(content)
        reply_to_ext = str(near_ids[0]) if near_ids else ""
        direct_mention = is_direct_bot_mention(
            flags, content, self._state.bot_user_id, self._state.bot_full_name
        )
        quote_reply = self._is_quote_reply_to_bot(content, records)
        explicit_address = eligible and (direct_mention or quote_reply)

        if thread is None:
            adopt = explicit_address or (
                not empty_topic
                and eligible
                and stream_cfg.respond == "all"
                and stream_cfg.all_topics
            )
            if not adopt:
                return
            self._adopt_topic(
                sid,
                project,
                raw_topic,
                mid,
                body,
                reply_to_ext_id=reply_to_ext,
                explicit_address=explicit_address,
                router=router,
            )
            return

        assert existing_key is not None
        if explicit_address and not thread.follow:
            core.update_thread_by_id(project, thread.id, follow=True)
            thread.follow = True
        addressed = explicit_address or (
            not empty_topic
            and eligible
            and stream_cfg.respond == "all"
            and thread.status == "open"
            and thread.follow
        )
        if addressed:
            if explicit_address:
                self._typing.allow(sid, existing_key)
            else:
                self._typing.suppress(sid, existing_key)
        ing = router.ingest_message(
            project,
            existing_key,
            body,
            title=topic_title(existing_key),
            ext_id=str(mid),
            reply_to_ext_id=reply_to_ext,
            addressed=addressed,
            title_fixed=True,
        )
        if addressed:
            router.wake(ing.thread.id, sync=False)

    def _adopt_topic(
        self,
        stream_id: int,
        project: str,
        topic: str,
        trigger_id: int,
        trigger_body: str,
        *,
        reply_to_ext_id: str = "",
        explicit_address: bool,
        router: Router,
    ) -> None:
        history: list[dict[str, Any]] = []
        if self._settings.adopt_history > 0:
            try:
                msgs, _ = self._client.get_messages(
                    anchor=trigger_id,
                    num_before=self._settings.adopt_history,
                    num_after=0,
                    narrow=[
                        {"operator": "stream", "operand": stream_id},
                        {"operator": "topic", "operand": topic},
                    ],
                    timeout=self._settings.send_timeout,
                )
                history = sorted(
                    (
                        m
                        for m in msgs
                        if (hid := opt_int(m.get("id"))) is not None
                        and hid < trigger_id
                        and opt_int(m.get("sender_id")) != self._state.bot_user_id
                    ),
                    key=lambda m: int(m["id"]),
                )[-self._settings.adopt_history :]
            except (ZulipApiError, ZulipTransportError) as exc:
                logger.warning(
                    "Backfill failed when adopting stream=%s topic=%r: %s",
                    stream_id,
                    topic,
                    exc,
                )
        floor = min([trigger_id, *(int(m["id"]) for m in history)])
        title = topic_title(topic)
        site = self._settings.credentials.site
        for hm in history:
            h_sid = opt_int(hm.get("sender_id"))
            h_mid = opt_int(hm.get("id"))
            if h_sid is None or h_mid is None:
                continue
            _, h_bot = self._is_eligible_human(h_sid)
            h_name = str(hm.get("sender_full_name") or "")
            if not h_name and (u := self._state.user_info(h_sid)):
                h_name = u.full_name
            self._state.record_message_sender(h_mid, h_sid, h_name)
            h_content = str(hm.get("content") or "")
            h_body = format_inbound(h_name, h_sid, h_content, is_bot=h_bot, site=site)
            if not h_body:
                continue
            h_near = extract_near_message_ids(h_content)
            router.ingest_message(
                project,
                topic,
                h_body,
                title=title,
                ext_id=str(h_mid),
                reply_to_ext_id=str(h_near[0]) if h_near else "",
                addressed=False,
                title_fixed=True,
                adoption_floor=floor,
            )
        if explicit_address:
            self._typing.allow(stream_id, topic)
        else:
            self._typing.suppress(stream_id, topic)
        ing = router.ingest_message(
            project,
            topic,
            trigger_body,
            title=title,
            ext_id=str(trigger_id),
            reply_to_ext_id=reply_to_ext_id,
            addressed=True,
            title_fixed=True,
            adoption_floor=floor,
        )
        self._state.track_key(stream_id, topic)
        router.wake(ing.thread.id, sync=False)
