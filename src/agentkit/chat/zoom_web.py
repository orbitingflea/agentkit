"""Transitional visible-Chrome Zoom Web `Adapter` and `agentkit chat zoom-web` entry."""

from __future__ import annotations

import inspect
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any, Protocol

from agentkit._markdown import render
from agentkit.chat._bounded import BoundedDict
from agentkit.chat._core_outbox import ReceiveOpts
from agentkit.chat._prompts import t3_system_prompt
from agentkit.chat._router import Router
from agentkit.chat._types import Channel, PartialDelivery
from agentkit.chat._validate import check_seconds, segment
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
    derive_meeting_key,
    normalize_speaker_id,
    split_chat_text,
)

__all__ = [
    "DEFAULT_MAX_CHAT_CHARS",
    "DEFAULT_POLL_INTERVAL",
    "DEFAULT_SPEAKER_HOLD_SECONDS",
    "ZoomWebAdapter",
    "ZoomWebDomPort",
    "cli_entrypoint",
    "derive_meeting_key",
    "normalize_speaker_id",
    "split_chat_text",
    "zoom_web_system_prompt",
]

logger = logging.getLogger("agentkit.chat.zoom_web")

DEFAULT_POLL_INTERVAL = 0.5
DEFAULT_SPEAKER_HOLD_SECONDS = 1.5
_DEDUP_CAP = 4096
_OUTBOUND_ECHO_WINDOW_S = 60.0
_MAX_RETAINED_CLIPS = 200
_SAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ZoomWebDomPort(Protocol):
    """Minimal DOM contract used by `ZoomWebAdapter` for polling and chat sends."""

    def poll_state(self) -> ZoomPageState:
        """Read current meeting presence, active speaker, and chat messages."""
        ...

    def send_chat(self, text: str) -> None:
        """Type and submit one chat message into Zoom Web."""
        ...

    def close(self) -> None:
        """Release underlying browser/CDP resources."""
        ...


def zoom_web_system_prompt(socket_path: str | Path) -> str:
    """Render the Zoom Web meeting prompt with chat-only, no-speech instructions."""
    base = t3_system_prompt(
        socket_path,
        supports_reply=False,
        supports_files=False,
        supports_open_thread=False,
        supports_edit=False,
    )
    return render("chat/zoom_web#system", base=base)


def _receive_opts_supports_files() -> bool:
    keys = getattr(ReceiveOpts, "__optional_keys__", frozenset()) | getattr(
        ReceiveOpts, "__required_keys__", frozenset()
    )
    return "files" in keys


def _router_supports_inbound_files(router: Any) -> bool:
    if isinstance(router, Router):
        return _receive_opts_supports_files()
    try:
        params = inspect.signature(router.on_message).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return False
    return any(
        p.name == "files" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )


def _normalize_echo_text(text: str) -> str:
    return " ".join(text.split())


class ZoomWebAdapter:
    """Visible-Chrome Zoom Web `Adapter` routing segmented voice and chat to `Router`."""

    supports_reply = False
    supports_files = False
    supports_edit_append = False

    def __init__(
        self,
        *,
        data_dir: str | Path,
        dom: ZoomWebDomPort,
        project: str = "zoom-web",
        meeting_key: str = "zoom-meeting",
        meeting_title: str | None = None,
        audio_capture: PcmAudioCapture | None = None,
        segmenter_config: VoiceSegmenterConfig | None = None,
        turn_endpoint_fn: TurnEndpointFn | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        speaker_hold_seconds: float = DEFAULT_SPEAKER_HOLD_SECONDS,
        max_chat_chars: int = DEFAULT_MAX_CHAT_CHARS,
        self_names: Collection[str] = (),
        require_in_meeting: bool = True,
        ingest_initial_chat_addressed: bool = False,
        attach_audio_files: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        segment(project, "project")
        if not isinstance(meeting_key, str) or not meeting_key.strip():
            raise ValueError("meeting_key must be a non-empty string")
        check_seconds(poll_interval, "poll_interval", allow_zero=False)
        check_seconds(speaker_hold_seconds, "speaker_hold_seconds", allow_zero=True)
        if (
            isinstance(max_chat_chars, bool)
            or not isinstance(max_chat_chars, int)
            or max_chat_chars < 1
        ):
            raise ValueError("max_chat_chars must be a positive integer")
        self._data_dir = Path(data_dir).resolve()
        self._audio_dir = self._data_dir / "zoom_web_audio"
        self._dom = dom
        self._project = project
        self._meeting_key = meeting_key.strip()
        self._meeting_title = (meeting_title or self._meeting_key).strip()
        self._audio_capture = audio_capture
        self._poll_interval = float(poll_interval)
        self._speaker_hold = float(speaker_hold_seconds)
        self._max_chat_chars = max_chat_chars
        self._configured_self_names = frozenset(
            " ".join(name.split()).lower() for name in self_names if name.strip()
        )
        self._require_in_meeting = require_in_meeting
        self._ingest_initial_addressed = ingest_initial_chat_addressed
        self._attach_audio_override = attach_audio_files
        self._clock = clock

        self._segmenter = MultiSpeakerSegmenter(
            config=segmenter_config,
            turn_endpoint_fn=turn_endpoint_fn,
            clock=clock,
        )
        self._segmenter.set_speaker_name("meeting", "Meeting")

        self._router: Any = None
        self._state_lock = threading.Lock()
        self._deliver_lock = threading.Lock()
        self._in_meeting = False
        self._seen_initial_chat = False
        self._detected_self_name = ""
        self._speaker_id = "meeting"
        self._speaker_name = "Meeting"
        self._speaker_seen_at = 0.0
        self._seen_chat: BoundedDict[str, bool] = BoundedDict(_DEDUP_CAP)
        self._recent_outbound: deque[tuple[str, float]] = deque(maxlen=128)
        self._send_seq = 0
        self._stop = threading.Event()
        self._tick_thread: threading.Thread | None = None

    @property
    def project(self) -> str:
        """Configured `agentkit chat` project name."""
        return self._project

    @property
    def meeting_key(self) -> str:
        """Thread key representing the active Zoom Web meeting."""
        return self._meeting_key

    @property
    def in_meeting(self) -> bool:
        """Return whether the visible Chrome tab is currently inside a Zoom meeting."""
        with self._state_lock:
            return self._in_meeting

    @property
    def active_speaker(self) -> tuple[str, str]:
        """Return the current `(speaker_id, speaker_name)` attributed to audio."""
        with self._state_lock:
            return self._speaker_id, self._speaker_name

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
        if project != self._project:
            raise ValueError(f"unknown Zoom Web project {project!r}")
        if key != self._meeting_key:
            raise ValueError(f"unknown Zoom Web meeting key {key!r}")
        chunks = split_chat_text(text, max_chars=self._max_chat_chars)
        if not chunks:
            raise ValueError("Zoom Web chat message must be non-empty")
        sent_ids: list[str] = []
        try:
            for chunk in chunks:
                now = self._clock()
                with self._state_lock:
                    self._recent_outbound.append((_normalize_echo_text(chunk), now))
                self._dom.send_chat(chunk)
                with self._state_lock:
                    self._send_seq += 1
                    sent_ids.append(f"zoom-chat-{self._send_seq}")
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
            self._speaker_name = cleaned
            self._speaker_seen_at = now
            self._segmenter.set_speaker_name(spk_id, cleaned)
            return
        if (
            self._speaker_id != "meeting"
            and (now - self._speaker_seen_at) >= self._speaker_hold
        ):
            self._speaker_id = "meeting"
            self._speaker_name = "Meeting"

    def _is_self_chat_locked(self, msg: ZoomChatMessage, now: float) -> bool:
        if msg.is_self:
            return True
        sender_norm = " ".join(msg.sender.split()).lower()
        if sender_norm and (
            sender_norm in self._configured_self_names
            or (self._detected_self_name and sender_norm == self._detected_self_name)
        ):
            return True
        cutoff = now - _OUTBOUND_ECHO_WINDOW_S
        while self._recent_outbound and self._recent_outbound[0][1] < cutoff:
            self._recent_outbound.popleft()
        norm_text = _normalize_echo_text(msg.text)
        for idx, (sent_text, _) in enumerate(self._recent_outbound):
            if sent_text == norm_text:
                del self._recent_outbound[idx]
                return True
        return False

    def poll_once(self, *, now: float | None = None) -> ZoomPageState:
        """Poll Zoom Web DOM once, updating speaker state and delivering new chat."""
        ts = self._clock() if now is None else now
        state = self._dom.poll_state()
        flushed: list[AudioClip] = []
        to_deliver: list[tuple[ZoomChatMessage, bool]] = []
        with self._state_lock:
            was_in = self._in_meeting
            self._in_meeting = state.in_meeting
            if state.self_name:
                self._detected_self_name = " ".join(state.self_name.split()).lower()
            if state.title and self._meeting_title == self._meeting_key:
                self._meeting_title = state.title
            self._update_speaker_locked(state.active_speaker, ts)
            if was_in and not state.in_meeting:
                flushed = self._segmenter.flush_all()
            if state.in_meeting or not self._require_in_meeting:
                first_batch = not self._seen_initial_chat
                self._seen_initial_chat = True
                addressed = self._ingest_initial_addressed if first_batch else True
                for msg in state.chat_messages:
                    if msg.id in self._seen_chat:
                        continue
                    self._seen_chat[msg.id] = True
                    if self._is_self_chat_locked(msg, ts):
                        continue
                    to_deliver.append((msg, addressed))
        if not was_in and state.in_meeting:
            logger.info("Zoom Web meeting active (%s)", self._meeting_key)
        elif was_in and not state.in_meeting:
            logger.info("Zoom Web meeting ended or left (%s)", self._meeting_key)
        for clip in flushed:
            self._deliver_clip(clip)
        for msg, addressed in to_deliver:
            self._deliver_chat(msg, addressed=addressed)
        return state

    def push_audio_pcm(
        self, pcm: bytes, *, now: float | None = None
    ) -> list[AudioClip]:
        """Feed 16 kHz mono PCM16 into the shared segmenter and deliver ready clips."""
        ts = self._clock() if now is None else now
        with self._state_lock:
            if self._require_in_meeting and not self._in_meeting:
                return []
            if (
                self._speaker_id != "meeting"
                and (ts - self._speaker_seen_at) >= self._speaker_hold
            ):
                self._speaker_id = "meeting"
                self._speaker_name = "Meeting"
            speaker_id = self._speaker_id
        clips = self._segmenter.push_pcm16(speaker_id, pcm, now=ts)
        for clip in clips:
            self._deliver_clip(clip)
        return clips

    def tick_audio(self, *, now: float | None = None) -> list[AudioClip]:
        """Advance segmenter silence timers and deliver any finalized clips."""
        ts = self._clock() if now is None else now
        clips = self._segmenter.tick(now=ts)
        for clip in clips:
            self._deliver_clip(clip)
        return clips

    def flush_audio(self) -> list[AudioClip]:
        """Flush all active voice buffers and deliver every resulting clip."""
        clips = self._segmenter.flush_all()
        for clip in clips:
            self._deliver_clip(clip)
        return clips

    def _deliver_chat(self, msg: ZoomChatMessage, *, addressed: bool) -> None:
        router = self._router
        if router is None:
            return
        text = f"[chat] {msg.sender}: {msg.text}"
        ext_id = f"zoom-chat-in:{msg.id}"
        with self._deliver_lock:
            if addressed:
                router.on_message(
                    self._project,
                    self._meeting_key,
                    text,
                    title=self._meeting_title,
                    ext_id=ext_id,
                    addressed=True,
                    title_fixed=True,
                )
            else:
                router.ingest_message(
                    self._project,
                    self._meeting_key,
                    text,
                    title=self._meeting_title,
                    ext_id=ext_id,
                    addressed=False,
                    title_fixed=True,
                )

    def _write_clip_wav(self, clip: AudioClip) -> Path:
        safe_key = _SAFE_FILE_RE.sub("_", self._meeting_key).strip("._") or "meeting"
        target_dir = self._audio_dir / safe_key
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_spk = _SAFE_FILE_RE.sub("_", clip.speaker_id).strip("._") or "speaker"
        name = f"{clip.utterance_id}_{clip.chunk_index:02d}_{clip.kind}_{safe_spk}.wav"
        path = target_dir / name
        path.write_bytes(clip.wav_bytes)
        return path

    def _prune_audio_dir(self, target_dir: Path) -> None:
        files = sorted(
            (p for p in target_dir.glob("*.wav") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        excess = len(files) - _MAX_RETAINED_CLIPS
        for old in files[: max(0, excess)]:
            try:
                old.unlink()
            except OSError:
                pass

    def _deliver_clip(self, clip: AudioClip) -> None:
        router = self._router
        if router is None:
            return
        text = format_voice_message(clip)
        ext_id = f"zoom-voice:{clip.utterance_id}:{clip.chunk_index}:{clip.kind}"
        attach = (
            _router_supports_inbound_files(router)
            if self._attach_audio_override is None
            else self._attach_audio_override
        )
        wav_path: Path | None = None
        if clip.wav_bytes:
            wav_path = self._write_clip_wav(clip)
        opts: dict[str, Any] = {"ext_id": ext_id, "title_fixed": True}
        if wav_path is not None:
            if attach:
                opts["files"] = (str(wav_path),)
            else:
                text = f"{text}\n[audio] {wav_path}"
        with self._deliver_lock:
            router.on_message(
                self._project,
                self._meeting_key,
                text,
                title=self._meeting_title,
                **opts,
            )
        if wav_path is not None:
            if attach:
                try:
                    wav_path.unlink()
                except OSError:
                    pass
            else:
                self._prune_audio_dir(wav_path.parent)

    def _audio_tick_loop(self) -> None:
        while not self._stop.wait(0.2):
            try:
                self.tick_audio()
            except (OSError, RuntimeError, ValueError):
                logger.warning("Zoom Web voice tick failed", exc_info=True)

    def run(self) -> None:
        """Start audio capture and poll Zoom Web DOM until `stop()` is called."""
        self._stop.clear()
        if self._audio_capture is not None:
            self._audio_capture.start()
        self._tick_thread = threading.Thread(
            target=self._audio_tick_loop, name="zoom-web-tick", daemon=True
        )
        self._tick_thread.start()
        try:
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
