"""Attendee-backed Zoom and Google Meet `Adapter` bridging live meetings to `Core`."""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from agentkit.chat._meeting_attendee import (
    AttendeeClient,
    AttendeeError,
    detect_meeting_platform,
)
from agentkit.chat._router import Ingested, Router
from agentkit.chat._types import Channel, DeliveryUnknown, Thread
from agentkit.chat._validate import opt_str, segment
from agentkit.chat._voice_connector import (
    DEFAULT_MAX_CHAT_CHARS,
    CallChat,
    ingest_clip,
)
from agentkit.chat._voice_segmenter import (
    AudioClip,
    MultiSpeakerSegmenter,
    TurnEndpointFn,
    VoiceSegmenterConfig,
)

__all__ = [
    "MeetingAdapter",
    "cli_entrypoint",
]

logger = logging.getLogger("agentkit.chat.meeting")
_TERMINAL_BOT_STATES = frozenset({"ended", "fatal_error"})
_LAST_MESSAGES_TIMEOUT_S = 10.0
_NAMES_RETRY_S = 30.0
_MAX_PENDING_CLIPS = 32
_MAX_TICK_CLIPS = 4


@dataclass
class _Meeting:
    """One live call. `cond` guards state and close waits; `store_lock` serializes writes."""

    bot_id: str
    segmenter: MultiSpeakerSegmenter
    chat: CallChat
    cond: threading.Condition = field(
        default_factory=lambda: threading.Condition(threading.Lock())
    )
    store_lock: threading.Lock = field(default_factory=threading.Lock)
    pending_clips: deque[AudioClip] = field(default_factory=deque)
    closing: bool = False
    closed: bool = False


class MeetingAdapter:
    """Bridges Attendee Zoom and Google Meet bots to `agentkit.chat` `Core` and `Router`."""

    supports_reply = False
    supports_files = False
    supports_edit_append = False

    def __init__(
        self,
        *,
        client: AttendeeClient,
        webhook_url: str,
        websocket_url: str,
        project: str = "meeting",
        bot_name: str = "MeetBot",
        zoom_oauth_connection_user_id: str | None = None,
        max_message_chars: int = DEFAULT_MAX_CHAT_CHARS,
        voice_config: VoiceSegmenterConfig | None = None,
        turn_endpoint_fn: TurnEndpointFn | None = None,
    ) -> None:
        segment(project, "project")
        self._client = client
        self._webhook_url = webhook_url
        self._websocket_url = websocket_url
        self._project = project
        self._bot_name = " ".join(bot_name.split())
        self._zoom_oauth_user_id = zoom_oauth_connection_user_id
        self._max_message_chars = max_message_chars
        self._voice_config = voice_config or VoiceSegmenterConfig()
        self._turn_endpoint_fn = turn_endpoint_fn

        self._lock = threading.Lock()
        self._join_lock = threading.Lock()
        self._router: Router | None = None
        self._validate_session: Callable[[str], None] | None = None
        self._meetings: dict[str, _Meeting] = {}

    def bind(
        self,
        router: Router,
        *,
        validate_session: Callable[[str], None] | None = None,
    ) -> None:
        """Attach `router` and optional session validator for inbound and join flows."""
        self._validate_session = validate_session
        self._router = router

    def _bound_router(self) -> Router:
        if self._router is None:
            raise RuntimeError("MeetingAdapter is not bound to a Router")
        return self._router

    def owns_project(self, project: str) -> bool:
        return project == self._project

    def list_channels(self) -> list[Channel]:
        return [Channel(self._project, "Meetings")]

    def _find(self, bot_id: str) -> _Meeting | None:
        """Return the live meeting of `bot_id`; its open thread is the only saved state."""
        with self._lock:
            if (meeting := self._meetings.get(bot_id)) is not None:
                return meeting
            if self._router is None:
                return None
            thread = self._router.core.find_thread_by_key(self._project, bot_id)
            if thread is None or thread.status != "open":
                return None
            meeting = self._meetings[bot_id] = _Meeting(
                bot_id,
                MultiSpeakerSegmenter(
                    config=self._voice_config, turn_endpoint_fn=self._turn_endpoint_fn
                ),
                CallChat(self._max_message_chars),
            )
        threading.Thread(target=self._load_names, args=(meeting,), daemon=True).start()
        return meeting

    @contextmanager
    def _live(self, bot_id: object) -> Generator[_Meeting | None]:
        """Hold the lock of a meeting that is still open, or yield `None`."""
        meeting = self._find(bot_id) if isinstance(bot_id, str) and bot_id else None
        if meeting is None:
            yield None
            return
        with meeting.cond:
            yield None if meeting.closing or meeting.closed else meeting

    def _load_names(self, meeting: _Meeting) -> None:
        """Ask who is in the meeting until Attendee answers, while the call goes on."""
        while not meeting.closing and not meeting.closed:
            try:
                names = self._client.participant_names(meeting.bot_id)
            except AttendeeError:
                logger.warning(
                    "No speaker names yet: %s", meeting.bot_id, exc_info=True
                )
                time.sleep(_NAMES_RETRY_S)
                continue
            for speaker_id, name in names.items():
                meeting.segmenter.set_speaker_name(speaker_id, name)
            return

    def join_meeting(
        self,
        meeting_url: str,
        *,
        session_id: str | None = None,
        title: str | None = None,
        bot_name: str | None = None,
    ) -> dict[str, Any]:
        """Dispatch an Attendee bot to `meeting_url` and bind it to a chat thread."""
        platform = detect_meeting_platform(meeting_url)
        router = self._bound_router()
        title = " ".join((title or "").split()) or None
        with self._join_lock:
            if session_id is not None:
                if self._validate_session is not None:
                    self._validate_session(session_id)
                self._leave_ended_meetings(router, session_id)
            created = self._client.create_bot(
                meeting_url,
                bot_name=" ".join((bot_name or "").split()) or self._bot_name,
                webhook_url=self._webhook_url,
                websocket_url=self._websocket_url,
                zoom_oauth_connection_user_id=self._zoom_oauth_user_id,
                sample_rate=self._voice_config.sample_rate,
            )
            bot_id = created.get("id")
            if not isinstance(bot_id, str) or not bot_id:
                raise RuntimeError(
                    "Attendee create_bot response did not include a bot id"
                )
            try:
                if session_id is not None:
                    thread_title = router.bind_thread(
                        self._project, bot_id, session_id, title=title
                    ).title
                else:
                    thread_title = router.core.ensure_thread(
                        self._project,
                        bot_id,
                        title=title,
                        title_auto=0 if title is None else None,
                    )[0].title
            except BaseException:
                self._recall_bot(router, bot_id)
                raise
        return {
            "bot_id": bot_id,
            "platform": platform,
            "thread_key": bot_id,
            "session_id": session_id or "",
            "title": thread_title,
        }

    def _recall_bot(self, router: Router, bot_id: str) -> None:
        router.core.on_close(self._project, bot_id)
        try:
            self._client.leave(bot_id)
        except AttendeeError:
            logger.warning("Could not recall meeting bot %s", bot_id, exc_info=True)

    def _leave_ended_meetings(self, router: Router, session_id: str) -> None:
        """Free `session_id` for a new meeting once it has read all of its ended ones."""
        deadline = time.monotonic() + _LAST_MESSAGES_TIMEOUT_S
        for sub in router.subscriptions_for(session_id):
            found = router.core.find_thread_by_id(sub.thread_id)
            if found and (found[0] != self._project or found[1].status != "done"):
                raise ValueError(f"session_id already bound: {session_id!r}")
            while found and self._has_unread(router, session_id, found[1]):
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        "the last messages of the previous meeting are not delivered yet"
                    )
                try:
                    router.wake(sub.thread_id, sync=True)
                except Exception:
                    logger.warning(
                        "The last messages of meeting %s were not delivered",
                        found[1].key,
                        exc_info=True,
                    )
                    break
                if session_id not in router.snapshot().active_sessions:
                    break
                time.sleep(0.05)
            router.unsubscribe(session_id, sub.thread_id)

    def _has_unread(self, router: Router, session_id: str, thread: Thread) -> bool:
        messages = router.core.list_messages(self._project, thread.key)
        ids = [msg.id for msg in messages]
        for sub in router.subscribers_of(thread.id):
            if sub.session_id == session_id:
                read = (
                    ids.index(sub.cursor_msg_id) + 1 if sub.cursor_msg_id in ids else 0
                )
                return any(msg.role == "user" for msg in messages[read:])
        return False

    def send(self, project: str, key: str, text: str) -> str:
        """Send chat text to everyone in the meeting identified by Attendee `bot_id`."""
        if project != self._project:
            raise ValueError(f"unknown meeting project: {project!r}")

        def send_part(part: str) -> None:
            try:
                self._client.send_chat_message(key, part)
            except AttendeeError as exc:
                if exc.status is None or exc.status >= 500:
                    raise DeliveryUnknown(exc) from exc
                raise

        meeting = self._find(key)
        chat = meeting.chat if meeting else CallChat(self._max_message_chars)
        return chat.send(text, send_part)

    def can_edit(self, ext_id: str, text: str, *, allow_append: bool = False) -> bool:
        """Meeting chat messages cannot be edited in place."""
        return False

    def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
        raise ValueError("Meeting chat does not support editing messages")

    def handle_webhook(self, payload: Mapping[str, Any]) -> None:
        """Process one Attendee webhook event (`bot.state_change`, chat, or participant)."""
        trigger, data = payload.get("trigger"), payload.get("data")
        if not isinstance(data, Mapping):
            return
        closing_meeting: _Meeting | None = None
        with self._live(payload.get("bot_id")) as meeting:
            if meeting is None:
                return
            if trigger == "participant_events.join_leave":
                speaker_id = data.get("participant_uuid")
                name = data.get("participant_name")
                if isinstance(speaker_id, str) and isinstance(name, str):
                    meeting.segmenter.set_speaker_name(speaker_id, name)
            elif trigger == "chat_messages.update":
                metadata = payload.get("bot_metadata")
                saved = isinstance(metadata, Mapping) and metadata.get("bot_name")
                self._store_chat(meeting, data, str(saved or self._bot_name))
            elif (
                trigger == "bot.state_change"
                and data.get("new_state") in _TERMINAL_BOT_STATES
            ):
                meeting.closing = True
                self._enqueue_clips(meeting, meeting.segmenter.flush_all())
                closing_meeting = meeting
        if closing_meeting is not None:
            self._finish_close(closing_meeting, data)

    def handle_audio_frame(self, payload: Mapping[str, Any]) -> None:
        """Ingest one Attendee WebSocket audio frame and queue finalized clips."""
        data = payload.get("data")
        if payload.get("trigger") not in (
            "realtime_audio.per_participant",
            "realtime_audio.mixed",
        ) or not isinstance(data, Mapping):
            return
        chunk = data.get("chunk")
        if not isinstance(chunk, str) or not chunk:
            return
        try:
            pcm = base64.b64decode(chunk)
        except ValueError:
            return
        rate = data.get("sample_rate")
        if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
            rate = self._voice_config.sample_rate
        speaker_id = str(data.get("participant_uuid") or "mixed")
        with self._live(payload.get("bot_id")) as meeting:
            if meeting is not None:
                self._enqueue_clips(
                    meeting,
                    meeting.segmenter.push_pcm16(speaker_id, pcm, sample_rate=rate),
                )

    def tick(self, now: float | None = None) -> None:
        """Advance silence timers on all active meetings and dispatch emitted clips."""
        with self._lock:
            bot_ids = list(self._meetings)
        for bot_id in bot_ids:
            segmenter: MultiSpeakerSegmenter | None = None
            live_meeting: _Meeting | None = None
            with self._live(bot_id) as meeting:
                if meeting is not None:
                    self._enqueue_clips(meeting, meeting.segmenter.tick(now=now))
                    live_meeting = meeting
                    if meeting.segmenter.has_pending_turn_endpoints(now=now):
                        segmenter = meeting.segmenter
            if live_meeting is not None:
                self._drain_clips(live_meeting, max_clips=_MAX_TICK_CLIPS)
            if segmenter is not None:
                segmenter.check_turn_endpoints(now=now)
                live_meeting = None
                with self._live(bot_id) as meeting:
                    if meeting is not None:
                        self._enqueue_clips(meeting, meeting.segmenter.tick(now=now))
                        live_meeting = meeting
                if live_meeting is not None:
                    self._drain_clips(live_meeting, max_clips=_MAX_TICK_CLIPS)

    def _wait_closing(self, meeting: _Meeting) -> None:
        while meeting.closing and not meeting.closed:
            meeting.cond.wait()

    def flush_all(self) -> None:
        """Flush buffered audio across all active meetings on shutdown."""
        with self._lock:
            meetings = list(self._meetings.values())
        for meeting in meetings:
            with meeting.cond:
                self._wait_closing(meeting)
                if meeting.closed:
                    continue
                self._enqueue_clips(meeting, meeting.segmenter.flush_all())
            self._drain_clips(meeting)
            with meeting.cond:
                self._wait_closing(meeting)

    def handle_control_command(
        self, session_id: str, cmd: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Handle local Unix control RPC commands (`join`)."""
        if cmd != "join":
            raise ValueError(f"unsupported meeting control command: {cmd!r}")
        return self.join_meeting(
            opt_str(args, "meeting_url") or "",
            session_id=session_id or None,
            title=opt_str(args, "title"),
            bot_name=opt_str(args, "bot_name"),
        )

    def _store(self, meeting: _Meeting, text: str, **opts: Any) -> Ingested:
        """Save one message, then wake the agent in the background."""
        router = self._bound_router()
        ingested = router.ingest_message(self._project, meeting.bot_id, text, **opts)
        router.wake(ingested.thread.id, sync=False)
        return ingested

    def _enqueue_clips(self, meeting: _Meeting, clips: Iterable[AudioClip]) -> None:
        dropped = 0
        for clip in clips:
            if len(meeting.pending_clips) >= _MAX_PENDING_CLIPS:
                meeting.pending_clips.popleft()
                dropped += 1
            meeting.pending_clips.append(clip)
        if dropped:
            logger.warning(
                "Dropped %d queued audio clip(s) for meeting %s: encoding fell behind",
                dropped,
                meeting.bot_id,
            )

    def _drain_clips(self, meeting: _Meeting, *, max_clips: int | None = None) -> None:
        with meeting.store_lock:
            self._drain_clips_locked(meeting, max_clips=max_clips)

    def _drain_clips_locked(
        self,
        meeting: _Meeting,
        *,
        allow_closing: bool = False,
        max_clips: int | None = None,
    ) -> None:
        budget: int | None = None
        while True:
            with meeting.cond:
                if (
                    meeting.closed
                    or (meeting.closing and not allow_closing)
                    or not meeting.pending_clips
                ):
                    return
                if max_clips is not None:
                    if budget is None:
                        budget = min(max_clips, len(meeting.pending_clips))
                    if budget <= 0:
                        return
                    budget -= 1
                clip = meeting.pending_clips.popleft()
            try:
                ingest_clip(partial(self._store, meeting), clip)
            except BaseException:
                with meeting.cond:
                    meeting.pending_clips.appendleft(clip)
                raise

    def _store_chat(
        self, meeting: _Meeting, data: Mapping[str, Any], bot_name: str
    ) -> None:
        text = data.get("text")
        if not isinstance(text, str) or not (text := text.strip()):
            return
        sender = " ".join(str(data.get("sender_name") or "").split()) or "Participant"
        if sender == bot_name and meeting.chat.is_echo(text):
            return
        meeting.segmenter.set_speaker_name(str(data.get("sender_uuid") or ""), sender)
        self._store(
            meeting, f"[chat] {sender}: {text}", ext_id=str(data.get("id") or "")
        )

    def _finish_close(self, meeting: _Meeting, data: Mapping[str, Any]) -> None:
        state, event = data.get("new_state"), data.get("event_type")
        reasons = (state, event, data.get("event_sub_type"))
        detail = "/".join(part for part in reasons if isinstance(part, str) and part)
        failed = state == "fatal_error" or event == "could_not_join_meeting"
        level = logging.WARNING if failed else logging.INFO
        logger.log(level, "Meeting bot %s left (%s)", meeting.bot_id, detail)
        try:
            with meeting.store_lock:
                self._drain_clips_locked(meeting, allow_closing=True)
                if failed:
                    self._store(
                        meeting,
                        f"[meeting] Bot failed to join or left with error ({detail}).",
                        ext_id=f"meeting-failed:{meeting.bot_id}",
                    )
                self._bound_router().core.on_close(self._project, meeting.bot_id)
                with meeting.cond:
                    meeting.closed = True
            with self._lock:
                self._meetings.pop(meeting.bot_id, None)
        finally:
            with meeting.cond:
                if not meeting.closed:
                    meeting.closing = False
                meeting.cond.notify_all()


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat meeting` bridge or `join` subcommand."""
    from agentkit.chat._meeting_cli import cli_entrypoint as run

    return run(argv)
