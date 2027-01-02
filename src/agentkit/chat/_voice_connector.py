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


def _iter_mp4_boxes(
    data: bytes, start: int, end: int
) -> list[tuple[bytes, int, int]] | None:
    boxes: list[tuple[bytes, int, int]] = []
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(data[pos : pos + 4], "big")
        box_type = data[pos + 4 : pos + 8]
        header = 8
        if size == 1:
            if pos + 16 > end:
                return None
            size = int.from_bytes(data[pos + 8 : pos + 16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return None
        boxes.append((box_type, pos + header, pos + size))
        pos += size
    return boxes if pos == end else None


def _read_esds_tag_len(data: bytes, pos: int, end: int) -> tuple[int, int, int] | None:
    if pos >= end:
        return None
    tag = data[pos]
    pos += 1
    length = 0
    for _ in range(4):
        if pos >= end:
            return None
        byte = data[pos]
        pos += 1
        length = (length << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            break
    else:
        return None
    if pos + length > end:
        return None
    return tag, pos, pos + length


_AAC_AUDIO_OBJECT_TYPES = frozenset({1, 2, 3, 4, 5, 29})


def _is_valid_aac_config(data: bytes, start: int, end: int) -> bool:
    length = end - start
    if length < 2:
        return False
    b0, b1 = data[start], data[start + 1]
    if (b0 >> 3) not in _AAC_AUDIO_OBJECT_TYPES:
        return False
    freq_index = ((b0 & 0x07) << 1) | (b1 >> 7)
    if freq_index == 15:
        if length < 5:
            return False
        freq = (
            ((b1 & 0x7F) << 17)
            | (data[start + 2] << 9)
            | (data[start + 3] << 1)
            | (data[start + 4] >> 7)
        )
        if freq == 0:
            return False
        channel_config = (data[start + 4] >> 3) & 0x0F
        return 0 <= channel_config <= 7 and (channel_config > 0 or length > 5)
    if freq_index > 12:
        return False
    channel_config = (b1 >> 3) & 0x0F
    return 0 <= channel_config <= 7 and (channel_config > 0 or length > 2)


def _is_valid_aac_esds(data: bytes, start: int, end: int) -> bool:
    if end - start <= 4 or data[start : start + 4] != b"\x00\x00\x00\x00":
        return False
    es = _read_esds_tag_len(data, start + 4, end)
    if es is None or es[0] != 0x03:
        return False
    _, pos, es_end = es
    if pos + 3 > es_end:
        return False
    flags = data[pos + 2]
    pos += 3
    if flags & 0x80:
        pos += 2
    if flags & 0x40:
        if pos >= es_end:
            return False
        pos += 1 + data[pos]
    if flags & 0x20:
        pos += 2
    if pos > es_end:
        return False
    dc = _read_esds_tag_len(data, pos, es_end)
    if dc is None or dc[0] != 0x04:
        return False
    _, dc_pos, dc_end = dc
    if dc_pos + 13 > dc_end or data[dc_pos] != 0x40:
        return False
    dsi = _read_esds_tag_len(data, dc_pos + 13, dc_end)
    return (
        dsi is not None
        and dsi[0] == 0x05
        and _is_valid_aac_config(data, dsi[1], dsi[2])
    )


def _has_valid_mp4a_entry(data: bytes, stsd_start: int, stsd_end: int) -> bool:
    if stsd_end - stsd_start < 8:
        return False
    entry_count = int.from_bytes(data[stsd_start + 4 : stsd_start + 8], "big")
    if entry_count < 1:
        return False
    entries = _iter_mp4_boxes(data, stsd_start + 8, stsd_end)
    if entries is None or len(entries) != entry_count:
        return False
    for box_type, start, end in entries:
        if box_type != b"mp4a" or end - start < 28:
            continue
        version = int.from_bytes(data[start + 8 : start + 10], "big")
        header_len = {0: 28, 1: 44, 2: 64}.get(version)
        if header_len is None or end - start < header_len:
            continue
        channels = int.from_bytes(data[start + 16 : start + 18], "big")
        sample_rate = int.from_bytes(data[start + 24 : start + 28], "big") >> 16
        if channels < 1 or sample_rate < 1:
            continue
        children = _iter_mp4_boxes(data, start + header_len, end)
        if children is None:
            continue
        if any(
            child_type == b"esds" and _is_valid_aac_esds(data, child_start, child_end)
            for child_type, child_start, child_end in children
        ):
            return True
    return False


def _parse_stsz(data: bytes, start: int, end: int) -> tuple[int, int, list[int]] | None:
    if end - start < 12:
        return None
    sample_size = int.from_bytes(data[start + 4 : start + 8], "big")
    sample_count = int.from_bytes(data[start + 8 : start + 12], "big")
    if sample_count < 1:
        return None
    if sample_size > 0:
        return (sample_count, sample_size, []) if end - start == 12 else None
    if end - start != 12 + 4 * sample_count:
        return None
    sizes = [
        int.from_bytes(data[pos : pos + 4], "big") for pos in range(start + 12, end, 4)
    ]
    return (sample_count, 0, sizes) if sum(sizes) > 0 else None


def _parse_chunk_offsets(
    data: bytes, box_type: bytes, start: int, end: int
) -> list[int] | None:
    width = 4 if box_type == b"stco" else 8
    if end - start < 8:
        return None
    entry_count = int.from_bytes(data[start + 4 : start + 8], "big")
    if entry_count < 1 or end - start != 8 + width * entry_count:
        return None
    return [
        int.from_bytes(data[pos : pos + width], "big")
        for pos in range(start + 8, end, width)
    ]


def _parse_stsc(
    data: bytes, start: int, end: int, chunk_count: int
) -> list[tuple[int, int]] | None:
    if end - start < 8:
        return None
    entry_count = int.from_bytes(data[start + 4 : start + 8], "big")
    if entry_count < 1 or end - start != 8 + 12 * entry_count:
        return None
    entries: list[tuple[int, int]] = []
    prev_first = 0
    for pos in range(start + 8, end, 12):
        first_chunk = int.from_bytes(data[pos : pos + 4], "big")
        samples_per_chunk = int.from_bytes(data[pos + 4 : pos + 8], "big")
        sample_desc_idx = int.from_bytes(data[pos + 8 : pos + 12], "big")
        if (
            (not entries and first_chunk != 1)
            or first_chunk <= prev_first
            or first_chunk > chunk_count
            or samples_per_chunk < 1
            or sample_desc_idx < 1
        ):
            return None
        entries.append((first_chunk, samples_per_chunk))
        prev_first = first_chunk
    return entries


def _chunks_fit_mdat(
    chunk_offsets: list[int],
    stsc_entries: list[tuple[int, int]],
    sample_count: int,
    fixed_size: int,
    sample_sizes: list[int],
    mdats: list[tuple[int, int]],
) -> bool:
    chunk_count = len(chunk_offsets)
    sample_idx = 0
    for i, (first_chunk, samples_per_chunk) in enumerate(stsc_entries):
        next_first = (
            stsc_entries[i + 1][0] if i + 1 < len(stsc_entries) else chunk_count + 1
        )
        for chunk_num in range(first_chunk, next_first):
            end_idx = sample_idx + samples_per_chunk
            if end_idx > sample_count:
                return False
            chunk_bytes = (
                fixed_size * samples_per_chunk
                if fixed_size > 0
                else sum(sample_sizes[sample_idx:end_idx])
            )
            offset = chunk_offsets[chunk_num - 1]
            containing = next(
                (mdat for mdat in mdats if mdat[0] <= offset < mdat[1]), None
            )
            if containing is None or offset + chunk_bytes > containing[1]:
                return False
            sample_idx = end_idx
    return sample_idx == sample_count


def _is_valid_aac_track(
    data: bytes,
    trak_start: int,
    trak_end: int,
    mdats: list[tuple[int, int]],
) -> bool:
    trak_boxes = _iter_mp4_boxes(data, trak_start, trak_end)
    if trak_boxes is None:
        return False
    for box_type, mdia_start, mdia_end in trak_boxes:
        if box_type != b"mdia":
            continue
        mdia_boxes = _iter_mp4_boxes(data, mdia_start, mdia_end)
        if mdia_boxes is None:
            continue
        is_sound = any(
            t == b"hdlr" and e - s >= 12 and data[s + 8 : s + 12] == b"soun"
            for t, s, e in mdia_boxes
        )
        if not is_sound:
            continue
        for mdia_type, minf_start, minf_end in mdia_boxes:
            if mdia_type != b"minf":
                continue
            minf_boxes = _iter_mp4_boxes(data, minf_start, minf_end)
            if minf_boxes is None:
                continue
            for minf_type, stbl_start, stbl_end in minf_boxes:
                if minf_type != b"stbl":
                    continue
                stbl_boxes = _iter_mp4_boxes(data, stbl_start, stbl_end)
                if stbl_boxes is None:
                    continue
                has_mp4a = False
                stsz_data: tuple[int, int, list[int]] | None = None
                stsc_box: tuple[int, int] | None = None
                chunk_offsets: list[int] | None = None
                for stbl_type, s, e in stbl_boxes:
                    if stbl_type == b"stsd":
                        has_mp4a = _has_valid_mp4a_entry(data, s, e)
                    elif stbl_type == b"stsz":
                        stsz_data = _parse_stsz(data, s, e)
                    elif stbl_type == b"stsc":
                        stsc_box = (s, e)
                    elif stbl_type in (b"stco", b"co64"):
                        chunk_offsets = _parse_chunk_offsets(data, stbl_type, s, e)
                if (
                    not has_mp4a
                    or stsz_data is None
                    or stsc_box is None
                    or chunk_offsets is None
                ):
                    continue
                stsc_entries = _parse_stsc(
                    data, stsc_box[0], stsc_box[1], len(chunk_offsets)
                )
                if stsc_entries is not None and _chunks_fit_mdat(
                    chunk_offsets,
                    stsc_entries,
                    stsz_data[0],
                    stsz_data[1],
                    stsz_data[2],
                    mdats,
                ):
                    return True
    return False


def _is_valid_m4a(data: bytes) -> bool:
    if len(data) < 12 or data[4:8] != b"ftyp":
        return False
    top = _iter_mp4_boxes(data, 0, len(data))
    if top is None:
        return False
    mdats = [(s, e) for box_type, s, e in top if box_type == b"mdat" and e > s]
    if not mdats:
        return False
    for box_type, moov_start, moov_end in top:
        if box_type != b"moov" or moov_end <= moov_start:
            continue
        moov_boxes = _iter_mp4_boxes(data, moov_start, moov_end)
        if moov_boxes is None:
            return False
        if any(
            t == b"trak" and _is_valid_aac_track(data, s, e, mdats)
            for t, s, e in moov_boxes
        ):
            return True
    return False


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


def _split_chat_spans(
    text: str, max_chars: int = DEFAULT_MAX_CHAT_CHARS
) -> list[tuple[str, int]]:
    positive_int(max_chars, "max_chars")
    rest = text.strip("\r\n")
    offset = 0
    spans: list[tuple[str, int]] = []
    while len(rest) > max_chars:
        cut, skip = rest.rfind("\n", 0, max_chars + 1), 1
        if not rest[: max(cut, 0)].strip():
            cut = rest.rfind(" ", 0, max_chars + 1)
        if not rest[: max(cut, 0)].strip():
            cut, skip = max_chars, 0
        part = rest[:cut].rstrip()
        if part.strip():
            spans.append((part, offset + len(part)))
        offset += cut + skip
        rest = rest[cut + skip :]
    tail = rest.rstrip()
    if tail.strip():
        spans.append((tail, offset + len(tail)))
    return spans


def split_chat_text(text: str, max_chars: int = DEFAULT_MAX_CHAT_CHARS) -> list[str]:
    """Split `text` into parts of at most `max_chars`, at line ends or spaces if possible."""
    return [part for part, _ in _split_chat_spans(text, max_chars)]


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
        cleaned = text.strip("\r\n")
        spans = _split_chat_spans(text, self._max_chars)
        if not spans:
            raise ValueError("chat message must be non-empty")
        seen: list[str] = []
        delivered_end = 0
        for part, end in spans:
            entry = (_echo_key(part), self._clock())
            with self._lock:
                self._sent.append(entry)
            try:
                send_part(part)
            except DeliveryUnknown as exc:
                raise DeliveryUnknown(
                    exc.cause,
                    ",".join(seen) or None,
                    delivered_text=cleaned[:delivered_end]
                    if seen
                    else exc.delivered_text,
                ) from exc
            except Exception as exc:
                with self._lock:
                    if entry in self._sent:
                        self._sent.remove(entry)
                if seen:
                    raise PartialDelivery(
                        ",".join(seen), exc, delivered_text=cleaned[:delivered_end]
                    ) from exc
                raise
            seen.append(f"call-chat-{uuid.uuid4().hex}")
            delivered_end = end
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
