"""What connectors share when they listen to a call and write in its chat."""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from agentkit.chat._types import DeliveryUnknown, MessageMarks, PartialDelivery
from agentkit.chat._validate import positive_int
from agentkit.chat._voice_segmenter import (
    AudioClip,
    TurnEndpointFn,
    format_voice_message,
)

if TYPE_CHECKING:
    from agentkit.chat._t3_runtime import T3Runtime

__all__ = [
    "DEFAULT_MAX_CHAT_CHARS",
    "CallChat",
    "encode_m4a_from_wav",
    "ingest_clip",
    "prepare_turn_endpoint",
    "split_chat_text",
]

DEFAULT_MAX_CHAT_CHARS = 1000
_ECHO_WINDOW_S = 60.0
_FFMPEG_TIMEOUT = 15.0
_M4A_BITRATE = "24k"
_T = TypeVar("_T")

logger = logging.getLogger("agentkit.chat.voice_connector")


def prepare_turn_endpoint(runtime: T3Runtime) -> TurnEndpointFn | None:
    """Warm up T3's end-of-speech detector, or return `None` if T3 has none."""
    try:
        runtime.client.prepare_voice_turn_endpoint()
    except Exception:
        logger.warning(
            "T3 voice turn-endpoint unavailable; falling back to silence threshold",
            exc_info=True,
        )
        return None
    return runtime.client.detect_voice_turn_endpoint


def _is_valid_m4a(data: bytes) -> bool:
    if len(data) < 12 or data[4:8] != b"ftyp":
        return False
    pos = 0
    has_moov = False
    has_mdat = False
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        box_type = data[pos + 4 : pos + 8]
        header = 8
        if size == 1:
            if pos + 16 > len(data):
                return False
            size = int.from_bytes(data[pos + 8 : pos + 16], "big")
            header = 16
        elif size == 0:
            size = len(data) - pos
        if size < header or pos + size > len(data):
            return False
        if box_type == b"moov" and size > header:
            has_moov = True
        elif box_type == b"mdat" and size > header:
            has_mdat = True
        pos += size
    return pos == len(data) and has_moov and has_mdat


def encode_m4a_from_wav(wav_bytes: bytes) -> bytes | None:
    """Compress a WAV payload to M4A (AAC) via `ffmpeg`, returning `None` on failure."""
    if not wav_bytes:
        return None
    with tempfile.TemporaryDirectory(prefix="agentkit-m4a-") as tmp_dir:
        out_path = Path(tmp_dir) / "clip.m4a"
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-threads",
                    "1",
                    "-f",
                    "wav",
                    "-i",
                    "pipe:0",
                    "-vn",
                    "-c:a",
                    "aac",
                    "-b:a",
                    _M4A_BITRATE,
                    "-movflags",
                    "+faststart",
                    "-f",
                    "ipod",
                    str(out_path),
                ],
                input=wav_bytes,
                capture_output=True,
                timeout=_FFMPEG_TIMEOUT,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            logger.warning(
                "ffmpeg unavailable for voice M4A encoding; using WAV: %s", exc
            )
            return None
        if proc.returncode != 0 or not out_path.is_file():
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            logger.warning(
                "ffmpeg failed to encode voice M4A; using WAV: %s",
                err or proc.returncode,
            )
            return None
        try:
            data = out_path.read_bytes()
        except OSError as exc:
            logger.warning("Failed to read encoded voice M4A; using WAV: %s", exc)
            return None
    if not _is_valid_m4a(data):
        logger.warning("ffmpeg produced invalid M4A output; using WAV")
        return None
    return data


def ingest_clip(ingest: Callable[..., _T], clip: AudioClip) -> _T:
    """Pass `clip` to `ingest` as a message with a recording that T3 Code knows is speech."""
    text = format_voice_message(clip)
    marks: MessageMarks = {"blocks_post": False, "voice_part": clip.voice_part}
    if not clip.wav_bytes:
        return ingest(text, **marks)
    recording = f"recording-{time.time_ns() // 1_000_000}"
    m4a_bytes = encode_m4a_from_wav(clip.wav_bytes)
    name, payload = (
        (f"{recording}-{round(clip.duration_s * 1000)}ms.m4a", m4a_bytes)
        if m4a_bytes is not None
        else (f"{recording}.wav", clip.wav_bytes)
    )
    with tempfile.TemporaryFile() as fp:
        fp.write(payload)
        fp.seek(0)
        return ingest(text, files=[(name, fp)], **marks)


def split_chat_text(text: str, max_chars: int = DEFAULT_MAX_CHAT_CHARS) -> list[str]:
    """Split `text` into parts of at most `max_chars`, at line ends or spaces if possible."""
    positive_int(max_chars, "max_chars")
    rest = text.strip("\r\n")
    parts: list[str] = []
    while len(rest) > max_chars:
        cut, skip = rest.rfind("\n", 0, max_chars + 1), 1
        if not rest[: max(cut, 0)].strip():
            cut = rest.rfind(" ", 0, max_chars + 1)
        if not rest[: max(cut, 0)].strip():
            cut, skip = max_chars, 0
        parts.append(rest[:cut])
        rest = rest[cut + skip :]
    return [part.rstrip() for part in (*parts, rest) if part.strip()]


def _echo_key(text: str) -> str:
    return "".join(text.split()).lower()


class CallChat:
    """Writes text of any length in a call's chat and knows its own messages again."""

    def __init__(
        self,
        max_chars: int = DEFAULT_MAX_CHAT_CHARS,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_chars = positive_int(max_chars, "max_chars")
        self._clock = clock
        self._lock = threading.Lock()
        self._sent: deque[tuple[str, float]] = deque(maxlen=128)

    def send(self, text: str, send_part: Callable[[str], object]) -> str:
        """Send `text` in parts and return their made-up ids, joined by commas.

        A failure after the first part raises `PartialDelivery` or `DeliveryUnknown`
        with the ids of the parts that people in the call can already see.
        """
        parts = split_chat_text(text, self._max_chars)
        if not parts:
            raise ValueError("chat message must be non-empty")
        seen: list[str] = []
        for part in parts:
            entry = (_echo_key(part), self._clock())
            with self._lock:
                self._sent.append(entry)
            try:
                send_part(part)
            except DeliveryUnknown as exc:
                raise DeliveryUnknown(exc.cause, ",".join(seen) or None) from exc
            except Exception as exc:
                with self._lock:
                    if entry in self._sent:
                        self._sent.remove(entry)
                if seen:
                    raise PartialDelivery(",".join(seen), exc) from exc
                raise
            seen.append(f"call-chat-{uuid.uuid4().hex}")
        return ",".join(seen)

    def is_echo(self, text: str) -> bool:
        """Return whether `text` is a part sent lately; each part matches once."""
        key, oldest = _echo_key(text), self._clock() - _ECHO_WINDOW_S
        with self._lock:
            for entry in self._sent:
                if entry[0] == key and entry[1] >= oldest:
                    self._sent.remove(entry)
                    return True
        return False
