"""Attendee-backed Zoom and Google Meet `Adapter` bridging live meetings to `Core`."""

from __future__ import annotations

import base64
import logging
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentkit.chat._meeting_attendee import (
    ENV_ATTENDEE_API_KEY,
    ENV_MEETING_CONFIG,
    ENV_MEETING_SECRET,
    ENV_MEETING_SOCKET,
    ENV_T3_TOKEN,
    AttendeeClient,
    AttendeeError,
    detect_meeting_platform,
    split_meeting_message,
)
from agentkit.chat._router import Router
from agentkit.chat._types import Channel, DeliveryUnknown, PartialDelivery
from agentkit.chat._validate import segment
from agentkit.chat._voice_segmenter import (
    AudioClip,
    MultiSpeakerSegmenter,
    TurnEndpointFn,
    VoiceSegmenterConfig,
    format_voice_message,
)

__all__ = [
    "ENV_ATTENDEE_API_KEY",
    "ENV_MEETING_CONFIG",
    "ENV_MEETING_SECRET",
    "ENV_MEETING_SOCKET",
    "ENV_T3_TOKEN",
    "MeetingAdapter",
    "cli_entrypoint",
]

logger = logging.getLogger("agentkit.chat.meeting")
_ECHO_WINDOW_SECONDS = 30.0
_TERMINAL_BOT_STATES = frozenset({"ended", "fatal_error"})


@dataclass
class _ActiveMeeting:
    bot_id: str
    bot_name: str
    segmenter: MultiSpeakerSegmenter
    clip_seq: int = 0
    sent_echoes: deque[tuple[float, str]] = field(default_factory=deque)


def _safe_filename_part(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)
    return (cleaned[:40] or "speaker").strip("_") or "speaker"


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
        max_message_chars: int = 1000,
        voice_config: VoiceSegmenterConfig | None = None,
        turn_endpoint_fn: TurnEndpointFn | None = None,
    ) -> None:
        segment(project, "project")
        self._client = client
        self._webhook_url = webhook_url
        self._websocket_url = websocket_url
        self._project = project
        self._bot_name = bot_name
        self._zoom_oauth_user_id = zoom_oauth_connection_user_id
        self._max_message_chars = max_message_chars
        self._voice_config = voice_config or VoiceSegmenterConfig()
        self._turn_endpoint_fn = turn_endpoint_fn

        self._lock = threading.Lock()
        self._router: Router | None = None
        self._validate_session: Callable[[str], None] | None = None
        self._meetings: dict[str, _ActiveMeeting] = {}
        self._joining_sessions: set[str] = set()

    def bind(
        self,
        router: Router,
        *,
        validate_session: Callable[[str], None] | None = None,
    ) -> None:
        """Attach `router` and optional session validator for inbound and join flows."""
        with self._lock:
            self._router = router
            self._validate_session = validate_session

    def owns_project(self, project: str) -> bool:
        return project == self._project

    def list_channels(self) -> list[Channel]:
        return [Channel(self._project, "Meetings")]

    def _new_meeting(self, bot_id: str, bot_name: str) -> _ActiveMeeting:
        return _ActiveMeeting(
            bot_id=bot_id,
            bot_name=bot_name,
            segmenter=MultiSpeakerSegmenter(
                config=self._voice_config,
                turn_endpoint_fn=self._turn_endpoint_fn,
            ),
        )

    def _get_or_restore_meeting(
        self, bot_id: str, router: Router
    ) -> _ActiveMeeting | None:
        with self._lock:
            meeting = self._meetings.get(bot_id)
        if meeting is not None:
            return meeting
        thread = router.core.find_thread_by_key(self._project, bot_id)
        if thread is None or thread.status != "open":
            return None
        restored = self._new_meeting(bot_id, self._bot_name)
        with self._lock:
            return self._meetings.setdefault(bot_id, restored)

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
        with self._lock:
            router = self._router
            validate_session = self._validate_session
            if router is None:
                raise RuntimeError("MeetingAdapter is not bound to a Router")
            if session_id is not None:
                if session_id in self._joining_sessions:
                    raise ValueError(f"session_id already bound: {session_id!r}")
                self._joining_sessions.add(session_id)

        try:
            if session_id is not None:
                if router.subscriptions_for(session_id):
                    raise ValueError(f"session_id already bound: {session_id!r}")
                if validate_session is not None:
                    validate_session(session_id)

            effective_name = (bot_name or self._bot_name).strip() or self._bot_name
            created = self._client.create_bot(
                meeting_url,
                bot_name=effective_name,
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

            resolved_title = (
                " ".join(title.split())
                if isinstance(title, str) and title.strip()
                else None
            )
            meeting = self._new_meeting(bot_id, effective_name)
            with self._lock:
                self._meetings[bot_id] = meeting

            try:
                if session_id is not None:
                    summary = router.bind_thread(
                        self._project, bot_id, session_id, title=resolved_title
                    )
                    final_title = summary.title
                else:
                    thread, _ = router.core.ensure_thread(
                        self._project,
                        bot_id,
                        title=resolved_title,
                        title_auto=0 if resolved_title is None else None,
                    )
                    final_title = thread.title
            except BaseException:
                with self._lock:
                    self._meetings.pop(bot_id, None)
                raise
            return {
                "bot_id": bot_id,
                "platform": platform,
                "thread_key": bot_id,
                "session_id": session_id or "",
                "title": final_title,
            }
        finally:
            if session_id is not None:
                with self._lock:
                    self._joining_sessions.discard(session_id)

    def send(self, project: str, key: str, text: str) -> str:
        """Send chat text to everyone in the meeting identified by Attendee `bot_id`."""
        if project != self._project:
            raise ValueError(f"unknown meeting project: {project!r}")
        chunks = split_meeting_message(text, self._max_message_chars)
        if not chunks:
            raise ValueError("Meeting send requires non-empty text")
        now = time.monotonic()
        with self._lock:
            router = self._router
            meeting = self._meetings.get(key)
        if meeting is None and router is not None:
            meeting = self._get_or_restore_meeting(key, router)
        if meeting is not None:
            with self._lock:
                for chunk in chunks:
                    meeting.sent_echoes.append((now, chunk))
        sent_ids: list[str] = []
        for sent_count, chunk in enumerate(chunks):
            try:
                resp = self._client.send_chat_message(key, chunk)
            except AttendeeError as exc:
                visible = ",".join(sent_ids)
                if exc.status is None:
                    raise DeliveryUnknown(exc, visible or None) from exc
                if sent_count > 0:
                    raise PartialDelivery(visible, exc) from exc
                raise
            msg_id = resp.get("id")
            if isinstance(msg_id, str) and msg_id:
                sent_ids.append(msg_id)
        return ",".join(sent_ids)

    def can_edit(self, ext_id: str, text: str, *, allow_append: bool = False) -> bool:
        """Meeting chat messages cannot be edited in place."""
        return False

    def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
        raise ValueError("Meeting chat does not support editing messages")

    def handle_webhook(self, payload: Mapping[str, Any]) -> None:
        """Process one Attendee webhook event (`bot.state_change`, chat, or participant)."""
        bot_id = payload.get("bot_id")
        trigger = payload.get("trigger")
        data = payload.get("data")
        if (
            not isinstance(bot_id, str)
            or not bot_id
            or not isinstance(trigger, str)
            or not isinstance(data, Mapping)
        ):
            return
        with self._lock:
            router = self._router
        if router is None:
            return
        meeting = self._get_or_restore_meeting(bot_id, router)
        if meeting is None:
            return

        if trigger == "participant_events.join_leave":
            uuid_val = data.get("participant_uuid")
            name_val = data.get("participant_name")
            if isinstance(uuid_val, str) and isinstance(name_val, str):
                meeting.segmenter.set_speaker_name(uuid_val, name_val)
            return

        if trigger == "chat_messages.update":
            self._handle_chat_message(meeting, router, data)
            return

        if trigger == "bot.state_change":
            new_state = data.get("new_state")
            if isinstance(new_state, str) and new_state in _TERMINAL_BOT_STATES:
                event_type = data.get("event_type")
                sub_type = data.get("event_sub_type")
                failed = (
                    new_state == "fatal_error" or event_type == "could_not_join_meeting"
                )
                detail = "/".join(
                    part
                    for part in (new_state, event_type, sub_type)
                    if isinstance(part, str) and part
                )
                notice: str | None = None
                if failed:
                    logger.warning("Meeting bot %s failed (%s)", bot_id, detail)
                    notice = (
                        f"[meeting] Bot failed to join or left with error ({detail})."
                    )
                else:
                    logger.info("Meeting bot %s ended (%s)", bot_id, detail)
                self._close_meeting(bot_id, router, failure_notice=notice)

    def handle_audio_frame(self, payload: Mapping[str, Any]) -> None:
        """Ingest one Attendee WebSocket audio frame and dispatch finalized clips."""
        trigger = payload.get("trigger")
        if trigger not in ("realtime_audio.per_participant", "realtime_audio.mixed"):
            return
        bot_id = payload.get("bot_id")
        data = payload.get("data")
        if not isinstance(bot_id, str) or not isinstance(data, Mapping):
            return
        chunk_b64 = data.get("chunk")
        if not isinstance(chunk_b64, str) or not chunk_b64:
            return
        with self._lock:
            router = self._router
        if router is None:
            return
        meeting = self._get_or_restore_meeting(bot_id, router)
        if meeting is None:
            return
        try:
            pcm = base64.b64decode(chunk_b64)
        except ValueError:
            return
        speaker_raw = data.get("participant_uuid")
        speaker_id = str(speaker_raw) if speaker_raw else "mixed"
        sample_rate_raw = data.get("sample_rate")
        sample_rate = (
            sample_rate_raw
            if isinstance(sample_rate_raw, int)
            and not isinstance(sample_rate_raw, bool)
            and sample_rate_raw > 0
            else self._voice_config.sample_rate
        )
        clips = meeting.segmenter.push_pcm16(speaker_id, pcm, sample_rate=sample_rate)
        if clips:
            self._dispatch_clips(meeting, router, clips)

    def tick(self, now: float | None = None) -> None:
        """Advance silence timers on all active meetings and dispatch emitted clips."""
        with self._lock:
            router = self._router
            meetings = list(self._meetings.values())
        if router is None:
            return
        for meeting in meetings:
            clips = meeting.segmenter.tick(now=now)
            if clips:
                self._dispatch_clips(meeting, router, clips)

    def flush_all(self) -> None:
        """Flush buffered audio across all active meetings on shutdown."""
        with self._lock:
            router = self._router
            meetings = list(self._meetings.values())
        if router is None:
            return
        for meeting in meetings:
            clips = meeting.segmenter.flush_all()
            if clips:
                self._dispatch_clips(meeting, router, clips)

    def handle_control_command(
        self, session_id: str, cmd: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Handle local Unix control RPC commands (`join`)."""
        if cmd != "join":
            raise ValueError(f"unsupported meeting control command: {cmd!r}")
        meeting_url = args.get("meeting_url")
        if not isinstance(meeting_url, str) or not meeting_url.strip():
            raise ValueError("meeting_url is required")
        title = args.get("title")
        if title is not None and not isinstance(title, str):
            raise TypeError("title must be a string")
        bot_name = args.get("bot_name")
        if bot_name is not None and not isinstance(bot_name, str):
            raise TypeError("bot_name must be a string")
        new_thread = bool(args.get("new_thread", False))
        bind_sid = None if new_thread or not session_id else session_id
        return self.join_meeting(
            meeting_url,
            session_id=bind_sid,
            title=title,
            bot_name=bot_name,
        )

    def _handle_chat_message(
        self,
        meeting: _ActiveMeeting,
        router: Router,
        data: Mapping[str, Any],
    ) -> None:
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            return
        ext_id = str(data.get("id") or "")
        sender_name = " ".join(str(data.get("sender_name") or "Participant").split())
        sender_name = sender_name or "Participant"
        sender_uuid = str(data.get("sender_uuid") or "")
        if sender_uuid and sender_name:
            meeting.segmenter.set_speaker_name(sender_uuid, sender_name)
        cleaned_text = text.strip()
        if self._is_self_echo(meeting, sender_name, cleaned_text):
            return
        formatted = f"[chat] {sender_name}: {cleaned_text}"
        ingested = router.ingest_message(
            self._project,
            meeting.bot_id,
            formatted,
            ext_id=ext_id,
        )
        router.wake(ingested.thread.id, sync=False)

    def _is_self_echo(
        self, meeting: _ActiveMeeting, sender_name: str, text: str
    ) -> bool:
        now = time.monotonic()
        with self._lock:
            while (
                meeting.sent_echoes
                and now - meeting.sent_echoes[0][0] > _ECHO_WINDOW_SECONDS
            ):
                meeting.sent_echoes.popleft()
            if sender_name != meeting.bot_name:
                return False
            for idx, (_, sent_text) in enumerate(meeting.sent_echoes):
                if sent_text == text:
                    del meeting.sent_echoes[idx]
                    return True
        return False

    def _dispatch_clips(
        self,
        meeting: _ActiveMeeting,
        router: Router,
        clips: Sequence[AudioClip],
        *,
        sync: bool = False,
    ) -> None:
        last_tid: str | None = None
        for clip in clips:
            text = format_voice_message(clip)
            if clip.wav_bytes:
                with self._lock:
                    meeting.clip_seq += 1
                    seq = meeting.clip_seq
                safe_speaker = _safe_filename_part(clip.speaker_name)
                filename = f"{seq:06d}_{safe_speaker}.wav"
                with tempfile.TemporaryFile() as fp:
                    fp.write(clip.wav_bytes)
                    fp.flush()
                    fp.seek(0)
                    ingested = router.ingest_message(
                        self._project,
                        meeting.bot_id,
                        text,
                        blocks_post=False,
                        files=[(filename, fp)],
                    )
            else:
                ingested = router.ingest_message(
                    self._project,
                    meeting.bot_id,
                    text,
                    blocks_post=False,
                )
            last_tid = ingested.thread.id
            if not sync:
                router.wake(last_tid, sync=False)
        if sync and last_tid is not None:
            try:
                router.wake(last_tid, sync=True)
            except Exception:
                logger.warning(
                    "Final meeting wake failed for %s", meeting.bot_id, exc_info=True
                )

    def _close_meeting(
        self,
        bot_id: str,
        router: Router,
        *,
        failure_notice: str | None = None,
    ) -> None:
        with self._lock:
            meeting = self._meetings.pop(bot_id, None)
        if meeting is None:
            return
        clips = meeting.segmenter.flush_all()
        if clips:
            self._dispatch_clips(meeting, router, clips, sync=True)
        if failure_notice:
            ingested = router.ingest_message(self._project, bot_id, failure_notice)
            try:
                router.wake(ingested.thread.id, sync=True)
            except Exception:
                logger.warning(
                    "Delivering failure notice for %s failed", bot_id, exc_info=True
                )
        router.core.on_close(self._project, bot_id)
        if thread := router.core.find_thread_by_key(self._project, bot_id):
            for sub in router.subscribers_of(thread.id):
                router.unsubscribe(sub.session_id, thread.id)


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat meeting` bridge or `join` subcommand."""
    from agentkit.chat._meeting_cli import cli_entrypoint as run

    return run(argv)
