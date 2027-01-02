"""Standalone visible-Chrome Zoom Web connector for `agentkit chat`."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from agentkit._markdown import render
from agentkit.chat._bounded import BoundedDict
from agentkit.chat._prompts import t3_system_prompt
from agentkit.chat._router import Router
from agentkit.chat._types import Channel
from agentkit.chat._validate import check_seconds, segment
from agentkit.chat._voice_connector import (
    DEFAULT_MAX_CHAT_CHARS,
    CallChat,
    ingest_clip,
)
from agentkit.chat._voice_segmenter import (
    AudioClip,
    MultiSpeakerSegmenter,
    VoiceSegmenterConfig,
)
from agentkit.chat._zoom_web_audio import PcmAudioCapture
from agentkit.chat._zoom_web_dom import (
    ZoomChatMessage,
    ZoomPageState,
    extract_meeting_id_key,
    normalize_speaker_id,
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
_LAST_MESSAGES_TIMEOUT_S = 10.0


class ZoomWebDomPort(Protocol):
    """Minimal DOM bridge interface required by `ZoomWebAdapter`."""

    def poll_state(self) -> ZoomPageState: ...

    def open_chat(self) -> bool: ...

    def send_chat(self, text: str) -> None: ...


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


def _plain_name(name: str) -> str:
    return " ".join(name.split()).lower()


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
        segmenter_config: VoiceSegmenterConfig | None = None,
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
        self._given_title = (meeting_title or "").strip()
        self._room = (meeting_key.strip(), self._given_title or meeting_key.strip())
        self._dynamic_meeting_key = dynamic_meeting_key
        self._poll_interval = check_seconds(
            poll_interval, "poll_interval", allow_zero=False
        )
        self._speaker_hold = check_seconds(
            speaker_hold_seconds, "speaker_hold_seconds", allow_zero=True
        )
        self._own_names = frozenset(map(_plain_name, self_names)) - {""}
        self._shown_own_name = ""
        self._require_in_meeting = require_in_meeting
        self._clock = clock
        self._segmenter = MultiSpeakerSegmenter(config=segmenter_config, clock=clock)
        self._segmenter.set_speaker_name("meeting", "Meeting")
        self._chat = CallChat(max_chat_chars, clock=clock)
        self._router: Router | None = None
        self._lock = threading.Lock()
        self._drain_lock = threading.Lock()
        self._in_meeting = False
        self._saw_history = False
        self._left_meeting = False
        self._opened_chat = False
        self._speaker_id = "meeting"
        self._speaker_seen_at = 0.0
        self._page_chat_ids: BoundedDict[str, bool] = BoundedDict(4096)
        self._seen_chat: BoundedDict[str, bool] = BoundedDict(4096)
        self._waiting: deque[Callable[[], None]] = deque()

    def bind(self, router: Router) -> None:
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
            current_key = self._room[0]
        if project != self._project or key != current_key:
            raise ValueError(f"unknown Zoom Web target {project!r}/{key!r}")
        return self._chat.send(text, self._dom.send_chat)

    def _find_room(self, state: ZoomPageState) -> tuple[str, str]:
        """Return the thread key and title of the meeting that the page shows."""
        key, title = self._room
        if state.in_meeting:
            if self._dynamic_meeting_key:
                key = extract_meeting_id_key(state.url) or key
            if not self._given_title and (key != self._room[0] or title == key):
                title = state.title or key
        return key, title

    def poll_once(self) -> ZoomPageState:
        """Read the Zoom page once, and keep the new chat messages it shows."""
        state = self._dom.poll_state()
        should_read_chat = (
            state.in_meeting or state.has_ended or not self._require_in_meeting
        )
        with self._lock:
            old_room, room = self._room, self._find_room(state)
            self._room = room
            was_in_meeting = self._in_meeting
            has_left = was_in_meeting and not state.in_meeting
            self._in_meeting = state.in_meeting
            room_changed = old_room[0] != room[0]
            if has_left or room_changed:
                self._keep_clips(self._segmenter.flush_all(), old_room)
                self._opened_chat = False
            is_live = self._advance_chat_state(
                state,
                should_read_chat=should_read_chat,
                has_left=has_left,
                room_changed=room_changed,
            )
            self._shown_own_name = _plain_name(state.self_name) or self._shown_own_name
            if speaker := " ".join(state.active_speaker.split()):
                self._speaker_id = normalize_speaker_id(speaker)
                self._speaker_seen_at = self._clock()
                self._segmenter.set_speaker_name(self._speaker_id, speaker)
        if state.in_meeting and not self._opened_chat:
            self._opened_chat = state.chat_input_ready or self._try_open_chat()
        if should_read_chat:
            self._waiting.append(
                partial(
                    self._store_chat,
                    state.chat_messages,
                    room,
                    is_live=is_live,
                )
            )
        return state

    def _reset_chat_state(self) -> None:
        self._saw_history = False
        self._left_meeting = False
        self._page_chat_ids.clear()

    def _advance_chat_state(
        self,
        state: ZoomPageState,
        *,
        should_read_chat: bool,
        has_left: bool,
        room_changed: bool,
    ) -> bool:
        if room_changed:
            self._reset_chat_state()
        if state.has_ended:
            is_live = self._saw_history
            self._reset_chat_state()
            return is_live
        has_chat = bool(state.chat_messages or state.chat_input_ready)
        if has_left or (self._saw_history and not state.in_meeting and not has_chat):
            self._left_meeting = True
        chat_reloaded = (
            self._left_meeting
            and should_read_chat
            and bool(self._page_chat_ids)
            and bool(state.chat_messages)
            and all(msg.id not in self._page_chat_ids for msg in state.chat_messages)
        )
        if (
            self._require_in_meeting and self._left_meeting and state.in_meeting
        ) or chat_reloaded:
            self._reset_chat_state()
        is_live = self._saw_history
        if should_read_chat and has_chat:
            self._saw_history = True
            if state.chat_messages:
                for msg in state.chat_messages:
                    self._page_chat_ids[msg.id] = True
            elif state.in_meeting:
                self._page_chat_ids.clear()
            if state.in_meeting:
                self._left_meeting = False
        return is_live

    def _try_open_chat(self) -> bool:
        try:
            return self._dom.open_chat()
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Zoom Web chat open failed: %s", exc)
            return False

    def push_audio_pcm(self, pcm: bytes) -> None:
        """Feed 16 kHz mono PCM16 into the shared segmenter and keep ready clips."""
        now = self._clock()
        with self._lock:
            if self._require_in_meeting and not self._in_meeting:
                return
            if now - self._speaker_seen_at >= self._speaker_hold:
                self._speaker_id = "meeting"
            speaker_id, room = self._speaker_id, self._room
        self._keep_clips(self._segmenter.push_pcm16(speaker_id, pcm, now=now), room)

    def tick_audio(self) -> None:
        """Advance segmenter silence timers, then store all that waits.

        A store waits for a chat post that runs, so no other method stores.
        """
        with self._lock:
            room = self._room
        self._keep_clips(self._segmenter.tick(now=self._clock()), room)
        self._store_waiting()

    def flush_audio(self) -> None:
        """Store what everyone has said so far."""
        with self._lock:
            room = self._room
        self._keep_clips(self._segmenter.flush_all(), room)
        self._store_waiting()

    def _store(self, room: tuple[str, str], text: str, **opts: Any) -> None:
        """Save one message, and wake the agent in the background if it is live."""
        if self._router is None:
            raise RuntimeError("ZoomWebAdapter is not bound to a Router")
        key, title = room
        ingested = self._router.ingest_message(
            self._project, key, text, title=title, title_fixed=True, **opts
        )
        if opts.get("addressed", True):
            self._router.wake(ingested.thread.id, sync=False)

    def _keep_clips(self, clips: Iterable[AudioClip], room: tuple[str, str]) -> None:
        self._waiting.extend(partial(self._store_clip, clip, room) for clip in clips)

    def _store_waiting(self) -> None:
        with self._drain_lock:
            while True:
                try:
                    task = self._waiting.popleft()
                except IndexError:
                    return
                task()

    def _store_clip(self, clip: AudioClip, room: tuple[str, str]) -> None:
        try:
            ingest_clip(partial(self._store, room), clip)
        except Exception:
            logger.warning("Zoom Web voice clip was not stored", exc_info=True)

    def _store_chat(
        self,
        messages: Iterable[ZoomChatMessage],
        room: tuple[str, str],
        *,
        is_live: bool,
    ) -> None:
        with self._lock:
            shown_own_name = self._shown_own_name
        for msg in messages:
            if msg.id in self._seen_chat:
                continue
            self._seen_chat[msg.id] = True
            is_echo = self._chat.is_echo(msg.text)
            sender = _plain_name(msg.sender)
            if is_echo or msg.is_self or sender in {*self._own_names, shown_own_name}:
                continue
            try:
                self._store(
                    room,
                    f"[chat] {msg.sender}: {msg.text}",
                    ext_id=f"zoom-chat-in:{msg.id}",
                    addressed=is_live,
                )
            except Exception:
                if is_live:
                    self._seen_chat.pop(msg.id, None)
                logger.warning(
                    "Zoom Web chat message was not stored: %s", msg.id, exc_info=True
                )

    def _tick_until(self, stop: threading.Event) -> None:
        while not stop.wait(0.2):
            self.tick_audio()

    def run(
        self, stop: threading.Event, capture: PcmAudioCapture | None = None
    ) -> bool:
        """Poll the Zoom page and store the audio of `capture` until the meeting ends.

        The end of the meeting sets `stop`, and a caller can set it to stop earlier.
        Returns False when the meeting ended and pending turns timed out.
        """
        has_ended = False
        ticker = threading.Thread(
            target=self._tick_until, args=(stop,), name="zoom-web-tick", daemon=True
        )
        with capture or nullcontext():
            ticker.start()
            while not stop.is_set():
                try:
                    has_ended = self.poll_once().has_ended
                except (OSError, RuntimeError, ValueError) as exc:
                    logger.warning("Zoom Web DOM poll failed: %s", exc)
                if has_ended:
                    logger.info("The Zoom meeting has ended; stopping")
                    stop.set()
                stop.wait(self._poll_interval)
        ticker.join(timeout=3.0)
        self.flush_audio()
        if has_ended:
            return self._wait_for_turns()
        return True

    def _wait_for_turns(self) -> bool:
        """Let the agents get the last messages; what fails waits for the next start."""
        deadline = time.monotonic() + _LAST_MESSAGES_TIMEOUT_S
        while self._router is not None:
            snapshot = self._router.snapshot()
            if not snapshot.active_sessions and not snapshot.spawning_threads:
                return True
            if time.monotonic() > deadline:
                logger.warning("The last messages of the meeting are not delivered yet")
                return False
            time.sleep(0.05)
        return True


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run `agentkit chat zoom-web`, connecting a visible Chrome Zoom Web tab to T3 Code."""
    from agentkit.chat._zoom_web_cli import run

    return run(argv)
