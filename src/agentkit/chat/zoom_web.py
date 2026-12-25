"""Standalone visible-Chrome Zoom Web connector for `agentkit chat`."""

from __future__ import annotations

import contextlib
import functools
import logging
import queue
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any, Protocol

from agentkit._markdown import render
from agentkit.chat._bounded import BoundedDict
from agentkit.chat._prompts import t3_system_prompt
from agentkit.chat._types import Channel, DeliveryUnknown, PartialDelivery
from agentkit.chat._validate import check_seconds, positive_int, segment
from agentkit.chat._voice_segmenter import (
    AudioClip,
    MultiSpeakerSegmenter,
    TurnEndpointFn,
    VoiceSegmenterConfig,
    format_voice_message,
)
from agentkit.chat._zoom_web_audio import PcmAudioCapture
from agentkit.chat._zoom_web_dom import (
    DEFAULT_MAX_CHAT_CHARS,
    ZoomChatMessage,
    ZoomPageState,
    extract_meeting_id_key,
    normalize_speaker_id,
    split_chat_text,
)

__all__ = [
    "DEFAULT_POLL_INTERVAL",
    "DEFAULT_SPEAKER_HOLD_SECONDS",
    "ZoomWebAdapter",
    "ZoomWebDomPort",
    "cli_entrypoint",
    "zoom_web_system_prompt",
]

logger = logging.getLogger("agentkit.chat.zoom_web")

DEFAULT_POLL_INTERVAL = 0.5
DEFAULT_SPEAKER_HOLD_SECONDS = 1.5
_OUTBOUND_ECHO_WINDOW_S = 60.0


class ZoomWebDomPort(Protocol):
    """Minimal DOM bridge interface required by `ZoomWebAdapter`."""

    def poll_state(self) -> ZoomPageState: ...

    def open_chat(self) -> bool: ...

    def send_chat(self, text: str) -> None: ...

    def close(self) -> None: ...


def zoom_web_system_prompt(socket_path: str | Path) -> str:
    """Build the system prompt for a Zoom Web meeting thread."""
    base = t3_system_prompt(
        socket_path,
        supports_edit=False,
        supports_reply=False,
        supports_files=False,
        supports_open_thread=False,
    )
    return render("chat/zoom_web#system", base=base)


def _echo_keys(text: str) -> tuple[str, str]:
    parts = text.split()
    return " ".join(parts).lower(), "".join(parts).lower()


class ZoomWebAdapter:
    """Visible-Chrome Zoom Web `Adapter` routing segmented voice and chat to `Router`."""

    supports_reply = False
    supports_files = False
    supports_edit_append = False

    def __init__(
        self,
        *,
        dom: ZoomWebDomPort,
        project: str = "zoom-web",
        meeting_key: str = "zoom-meeting",
        meeting_title: str | None = None,
        dynamic_meeting_key: bool = False,
        audio_capture: PcmAudioCapture | None = None,
        segmenter_config: VoiceSegmenterConfig | None = None,
        turn_endpoint_fn: TurnEndpointFn | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        speaker_hold_seconds: float = DEFAULT_SPEAKER_HOLD_SECONDS,
        max_chat_chars: int = DEFAULT_MAX_CHAT_CHARS,
        self_names: Collection[str] = (),
        require_in_meeting: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        segment(project, "project")
        self._dom = dom
        self._project = project
        self._meeting_key = meeting_key.strip()
        self._explicit_title = bool(meeting_title and meeting_title.strip())
        self._meeting_title = (
            meeting_title.strip()
            if self._explicit_title and meeting_title
            else self._meeting_key
        )
        self._dynamic_meeting_key = dynamic_meeting_key
        self._audio_capture = audio_capture
        self._poll_interval = check_seconds(
            poll_interval, "poll_interval", allow_zero=False
        )
        self._speaker_hold = check_seconds(
            speaker_hold_seconds, "speaker_hold_seconds", allow_zero=True
        )
        self._max_chat_chars = positive_int(max_chat_chars, "max_chat_chars")
        self._configured_self_names = frozenset(
            " ".join(name.split()).lower() for name in self_names if name.strip()
        )
        self._require_in_meeting = require_in_meeting
        self._clock = clock
        self._run_id = uuid.uuid4().hex[:8]
        self._meeting_epoch = 0
        self._segmenter = MultiSpeakerSegmenter(
            config=segmenter_config, turn_endpoint_fn=turn_endpoint_fn, clock=clock
        )
        self._segmenter.set_speaker_name("meeting", "Meeting")
        self._router: Any = None
        self._lock = threading.Lock()
        self._deliver_lock = threading.Lock()
        self._delivery_q: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self._delivery_thread: threading.Thread | None = None
        self._in_meeting = False
        self._seen_initial_chat = False
        self._chat_open_attempted = False
        self._detected_self_name = ""
        self._speaker_id = "meeting"
        self._speaker_seen_at = 0.0
        self._seen_chat: BoundedDict[str, bool] = BoundedDict(4096)
        self._recent_outbound: deque[tuple[str, str, float]] = deque(maxlen=128)
        self._send_seq = 0
        self._stop = threading.Event()
        self._tick_thread: threading.Thread | None = None

    @property
    def meeting_key(self) -> str:
        """Current Zoom Web meeting thread key."""
        with self._lock:
            return self._meeting_key

    @property
    def in_meeting(self) -> bool:
        """Return whether the visible Chrome tab is currently inside a Zoom meeting."""
        with self._lock:
            return self._in_meeting

    def bind(self, router: Any) -> None:
        """Bind `router` to receive segmented voice clips and meeting chat messages."""
        self._router = router

    def owns_project(self, project: str) -> bool:
        """Return whether `project` belongs to this Zoom Web adapter."""
        return project == self._project

    def list_channels(self) -> list[Channel]:
        """Expose the single Zoom Web meeting channel."""
        return [Channel(id=self._project, label="Zoom Web")]

    def can_edit(self, ext_id: str, text: str, *, allow_append: bool = False) -> bool:
        """Zoom Web in-meeting chat messages cannot be edited after sending."""
        return False

    def edit(self, project: str, key: str, msg_id: str, text: str) -> None:
        """Reject in-place edits because Zoom meeting chat is append-only."""
        raise ValueError("Zoom Web chat does not support editing messages")

    def send(self, project: str, key: str, text: str) -> str:
        """Send text into Zoom Web in-meeting chat without speaking aloud."""
        with self._lock:
            current_key = self._meeting_key
        if project != self._project or key != current_key:
            raise ValueError(f"unknown Zoom Web target {project!r}/{key!r}")
        chunks = split_chat_text(text, max_chars=self._max_chat_chars)
        if not chunks:
            raise ValueError("Zoom Web chat message must be non-empty")
        sent_ids: list[str] = []
        try:
            for chunk in chunks:
                norm, compact = _echo_keys(chunk)
                entry = (norm, compact, self._clock())
                with self._lock:
                    self._recent_outbound.append(entry)
                try:
                    self._dom.send_chat(chunk)
                except DeliveryUnknown:
                    raise
                except Exception:
                    with self._lock:
                        try:
                            self._recent_outbound.remove(entry)
                        except ValueError:
                            pass
                    raise
                with self._lock:
                    self._send_seq += 1
                    sent_ids.append(f"zoom-chat-{self._send_seq}")
        except DeliveryUnknown as exc:
            if sent_ids:
                raise DeliveryUnknown(exc.cause, ",".join(sent_ids)) from exc
            raise
        except Exception as exc:
            if sent_ids:
                raise PartialDelivery(",".join(sent_ids), exc) from exc
            raise
        return ",".join(sent_ids)

    def _update_speaker_locked(self, raw_speaker: str, now: float) -> None:
        cleaned = " ".join(raw_speaker.split())
        if cleaned:
            spk_id = normalize_speaker_id(cleaned)
            self._speaker_id = spk_id
            self._speaker_seen_at = now
            self._segmenter.set_speaker_name(spk_id, cleaned)
        elif (
            self._speaker_id != "meeting"
            and (now - self._speaker_seen_at) >= self._speaker_hold
        ):
            self._speaker_id = "meeting"

    def _is_self_chat_locked(self, msg: ZoomChatMessage, now: float) -> bool:
        cutoff = now - _OUTBOUND_ECHO_WINDOW_S
        while self._recent_outbound and self._recent_outbound[0][2] < cutoff:
            self._recent_outbound.popleft()
        norm, compact = _echo_keys(msg.text)
        matched_echo = False
        for idx, (sent_norm, sent_compact, _) in enumerate(self._recent_outbound):
            if sent_norm == norm or (compact and sent_compact == compact):
                del self._recent_outbound[idx]
                matched_echo = True
                break
        if msg.is_self:
            return True
        sender_norm = " ".join(msg.sender.split()).lower()
        return matched_echo or bool(
            sender_norm
            and (
                sender_norm in self._configured_self_names
                or sender_norm == self._detected_self_name
            )
        )

    def _reset_meeting_state_locked(self) -> None:
        self._seen_initial_chat = False
        self._chat_open_attempted = False
        self._seen_chat.clear()
        self._meeting_epoch += 1

    def _queue_clips(self, clips: list[AudioClip], key: str, title: str) -> None:
        for clip in clips:
            self._enqueue_or_run(
                functools.partial(self._deliver_clip, clip, key, title)
            )

    def poll_once(self, *, now: float | None = None) -> ZoomPageState:
        """Poll Zoom Web DOM once, updating speaker state and delivering new chat."""
        ts = self._clock() if now is None else now
        state = self._dom.poll_state()
        flushed: list[AudioClip] = []
        flushed_key = flushed_title = ""
        to_deliver: list[tuple[ZoomChatMessage, bool]] = []
        with self._lock:
            was_in, prev_key, prev_title = (
                self._in_meeting,
                self._meeting_key,
                self._meeting_title,
            )
            self._in_meeting = state.in_meeting
            if state.in_meeting and self._dynamic_meeting_key and state.url:
                detected = extract_meeting_id_key(state.url)
                if detected and detected != self._meeting_key:
                    if was_in:
                        flushed = self._segmenter.flush_all()
                        flushed_key, flushed_title = prev_key, prev_title
                    self._meeting_key = detected
                    if not self._explicit_title:
                        self._meeting_title = detected
                    self._reset_meeting_state_locked()
            if state.self_name:
                self._detected_self_name = " ".join(state.self_name.split()).lower()
            if (
                state.in_meeting
                and state.title
                and not self._explicit_title
                and self._meeting_title == self._meeting_key
            ):
                self._meeting_title = state.title
            self._update_speaker_locked(state.active_speaker, ts)
            if was_in and not state.in_meeting:
                flushed = self._segmenter.flush_all()
                flushed_key, flushed_title = prev_key, prev_title
                self._reset_meeting_state_locked()
            if state.in_meeting and state.chat_input_ready:
                self._chat_open_attempted = True
            should_open_chat = (
                state.in_meeting
                and not state.chat_input_ready
                and not self._chat_open_attempted
            )
            if state.in_meeting or not self._require_in_meeting:
                first_batch = not self._seen_initial_chat
                if state.chat_messages or state.chat_input_ready:
                    self._seen_initial_chat = True
                for msg in state.chat_messages:
                    if msg.id in self._seen_chat:
                        continue
                    self._seen_chat[msg.id] = True
                    if not self._is_self_chat_locked(msg, ts):
                        to_deliver.append((msg, not first_batch))
            active_key, active_title, active_epoch = (
                self._meeting_key,
                self._meeting_title,
                self._meeting_epoch,
            )
        if should_open_chat:
            try:
                if self._dom.open_chat():
                    with self._lock:
                        if self._meeting_epoch == active_epoch:
                            self._chat_open_attempted = True
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Zoom Web chat open failed: %s", exc)
        self._queue_clips(flushed, flushed_key, flushed_title)
        for msg, addressed in to_deliver:
            self._enqueue_or_run(
                functools.partial(
                    self._deliver_chat,
                    msg,
                    addressed,
                    active_key,
                    active_title,
                    active_epoch,
                )
            )
        return state

    def push_audio_pcm(
        self, pcm: bytes, *, now: float | None = None
    ) -> list[AudioClip]:
        """Feed 16 kHz mono PCM16 into the shared segmenter and deliver ready clips."""
        ts = self._clock() if now is None else now
        with self._lock:
            if self._require_in_meeting and not self._in_meeting:
                return []
            if (
                self._speaker_id != "meeting"
                and (ts - self._speaker_seen_at) >= self._speaker_hold
            ):
                self._speaker_id = "meeting"
            speaker_id, key, title = (
                self._speaker_id,
                self._meeting_key,
                self._meeting_title,
            )
        clips = self._segmenter.push_pcm16(speaker_id, pcm, now=ts)
        self._queue_clips(clips, key, title)
        return clips

    def tick_audio(self, *, now: float | None = None) -> list[AudioClip]:
        """Advance segmenter silence timers and deliver any finalized clips."""
        ts = self._clock() if now is None else now
        with self._lock:
            key, title = self._meeting_key, self._meeting_title
        clips = self._segmenter.tick(now=ts)
        self._queue_clips(clips, key, title)
        return clips

    def flush_audio(self) -> list[AudioClip]:
        """Flush active voice buffers and deliver all resulting clips."""
        with self._lock:
            key, title = self._meeting_key, self._meeting_title
        clips = self._segmenter.flush_all()
        self._queue_clips(clips, key, title)
        return clips

    def _enqueue_or_run(self, task: Callable[[], None]) -> None:
        with self._lock:
            worker = self._delivery_thread
            async_active = worker is not None and worker.is_alive()
        if async_active:
            self._delivery_q.put(task)
        else:
            task()

    def _deliver_chat(
        self, msg: ZoomChatMessage, addressed: bool, key: str, title: str, epoch: int
    ) -> None:
        router = self._router
        if router is None:
            return
        fn = router.on_message if addressed else router.ingest_message
        ext_id = f"zoom-chat-in:{self._run_id}:{epoch}:{msg.id}"
        try:
            with self._deliver_lock:
                fn(
                    self._project,
                    key,
                    f"[chat] {msg.sender}: {msg.text}",
                    title=title,
                    ext_id=ext_id,
                    addressed=addressed,
                    title_fixed=True,
                )
        except Exception:
            if addressed:
                with self._lock:
                    if self._meeting_epoch == epoch:
                        self._seen_chat.pop(msg.id, None)
            logger.warning(
                "Zoom Web chat delivery failed for %s", msg.id, exc_info=True
            )

    def _deliver_clip(self, clip: AudioClip, key: str, title: str) -> None:
        router = self._router
        if router is None:
            return
        ext_id = (
            f"zoom-voice:{self._run_id}:{clip.utterance_id}:"
            f"{clip.chunk_index}:{clip.kind}"
        )
        try:
            with contextlib.ExitStack() as stack:
                kwargs: dict[str, Any] = {
                    "ext_id": ext_id,
                    "title_fixed": True,
                    "blocks_post": False,
                }
                if clip.wav_bytes:
                    wav_name = (
                        f"{self._run_id}_{clip.utterance_id}_"
                        f"{clip.chunk_index:02d}_{clip.kind}.wav"
                    )
                    fp = stack.enter_context(tempfile.TemporaryFile())
                    fp.write(clip.wav_bytes)
                    fp.flush()
                    fp.seek(0)
                    kwargs["files"] = [(wav_name, fp)]
                with self._deliver_lock:
                    router.on_message(
                        self._project,
                        key,
                        format_voice_message(clip),
                        title=title,
                        **kwargs,
                    )
        except Exception:
            logger.warning(
                "Zoom Web voice clip delivery failed for %s", ext_id, exc_info=True
            )

    def _deliver_loop(self) -> None:
        while True:
            item = self._delivery_q.get()
            if item is None:
                return
            item()

    def _audio_tick_loop(self) -> None:
        while not self._stop.wait(0.2):
            try:
                self.tick_audio()
            except (OSError, RuntimeError, ValueError):
                logger.warning("Zoom Web voice tick failed", exc_info=True)

    def run(self) -> None:
        """Start audio capture and poll Zoom Web DOM until `stop()` is called."""
        if self._stop.is_set():
            self._dom.close()
            return
        delivery = threading.Thread(
            target=self._deliver_loop, name="zoom-web-deliver", daemon=True
        )
        with self._lock:
            self._delivery_thread = delivery
        delivery.start()
        try:
            if self._audio_capture is not None:
                self._audio_capture.start()
            self._tick_thread = threading.Thread(
                target=self._audio_tick_loop, name="zoom-web-tick", daemon=True
            )
            self._tick_thread.start()
            while not self._stop.is_set():
                try:
                    self.poll_once()
                except (OSError, RuntimeError, ValueError) as exc:
                    logger.warning("Zoom Web DOM poll failed: %s", exc)
                self._stop.wait(self._poll_interval)
        finally:
            self._stop.set()
            if self._audio_capture is not None:
                self._audio_capture.stop()
            if self._tick_thread is not None:
                self._tick_thread.join(timeout=3.0)
                self._tick_thread = None
            try:
                self.flush_audio()
            except (OSError, RuntimeError, ValueError):
                logger.warning("Zoom Web final voice flush failed", exc_info=True)
            self._delivery_q.put(None)
            delivery.join(timeout=5.0)
            with self._lock:
                self._delivery_thread = None
            self._dom.close()

    def stop(self) -> None:
        """Signal the poll and audio loops to stop cleanly."""
        self._stop.set()


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run `agentkit chat zoom-web`, connecting a visible Chrome Zoom Web tab to T3 Code."""
    from agentkit.chat._zoom_web_cli import run

    return run(argv)


if __name__ == "__main__":
    raise SystemExit(cli_entrypoint())
