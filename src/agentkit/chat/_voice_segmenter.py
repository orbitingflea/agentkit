"""Platform-agnostic 16 kHz mono PCM16 voice segmenter for semi-live meeting audio."""

from __future__ import annotations

import io
import logging
import math
import sys
import threading
import time
import wave
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "AudioClip",
    "ClipKind",
    "MultiSpeakerSegmenter",
    "TurnEndpointFn",
    "VoiceSegmenterConfig",
    "encode_wav_pcm16",
    "format_voice_message",
]

logger = logging.getLogger("agentkit.chat.voice_segmenter")

ClipKind = Literal["preliminary", "final"]
TurnEndpointFn = Callable[[bytes], bool]


def _check_positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")


def _check_non_negative(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True, slots=True)
class VoiceSegmenterConfig:
    """Tuning knobs for pause-sliced 16 kHz mono PCM16 speech segmentation."""

    sample_rate: int = 16_000
    frame_ms: int = 20
    speech_rms_start: float = 0.015
    speech_rms_continue: float = 0.008
    pre_roll_s: float = 0.3
    min_speech_s: float = 0.25
    pause_check_s: float = 0.6
    silence_commit_s: float = 1.4
    early_chunk_s: float = 12.0
    max_utterance_s: float = 30.0
    endpoint_window_s: float = 8.0

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if isinstance(self.frame_ms, bool) or self.frame_ms <= 0:
            raise ValueError("frame_ms must be a positive integer")
        if (self.sample_rate * self.frame_ms) % 1000 != 0:
            raise ValueError("sample_rate * frame_ms must be divisible by 1000")
        _check_positive(self.speech_rms_start, "speech_rms_start")
        _check_positive(self.speech_rms_continue, "speech_rms_continue")
        if self.speech_rms_continue > self.speech_rms_start:
            raise ValueError("speech_rms_continue must not exceed speech_rms_start")
        _check_non_negative(self.pre_roll_s, "pre_roll_s")
        _check_positive(self.min_speech_s, "min_speech_s")
        _check_positive(self.pause_check_s, "pause_check_s")
        _check_positive(self.silence_commit_s, "silence_commit_s")
        if self.pause_check_s > self.silence_commit_s:
            raise ValueError("pause_check_s must not exceed silence_commit_s")
        _check_non_negative(self.early_chunk_s, "early_chunk_s")
        _check_positive(self.max_utterance_s, "max_utterance_s")
        if self.min_speech_s > self.max_utterance_s:
            raise ValueError("min_speech_s must not exceed max_utterance_s")
        _check_positive(self.endpoint_window_s, "endpoint_window_s")

    @property
    def frame_samples(self) -> int:
        return (self.sample_rate * self.frame_ms) // 1000

    @property
    def frame_bytes(self) -> int:
        return self.frame_samples * 2

    @property
    def frame_s(self) -> float:
        return self.frame_ms / 1000.0


@dataclass(frozen=True, slots=True)
class AudioClip:
    """One segmented speech clip attributed to a speaker."""

    speaker_id: str
    speaker_name: str
    wav_bytes: bytes
    duration_s: float
    utterance_id: str
    kind: ClipKind
    chunk_index: int = 1


def encode_wav_pcm16(pcm: bytes, sample_rate: int = 16_000) -> bytes:
    """Wrap raw mono little-endian signed 16-bit PCM bytes in a WAV container."""
    if len(pcm) % 2 != 0:
        raise ValueError("PCM16 payload must have an even byte length")
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def format_voice_message(clip: AudioClip) -> str:
    """Format the concise metadata line accompanying a voice clip."""
    if clip.kind == "preliminary":
        return (
            f"[voice] {clip.speaker_name} ({clip.duration_s:.1f}s, "
            f"utterance {clip.utterance_id}, partial {clip.chunk_index}; "
            "still speaking; read-only prep only, do not post yet)"
        )
    if clip.chunk_index > 1:
        return (
            f"[voice] {clip.speaker_name} ({clip.duration_s:.1f}s, "
            f"utterance {clip.utterance_id}, final {clip.chunk_index})"
        )
    return f"[voice] {clip.speaker_name} ({clip.duration_s:.1f}s)"


def _frame_rms(frame: bytes) -> float:
    samples = array("h")
    samples.frombytes(frame)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq) / 32768.0


@dataclass
class _SpeakerTrack:
    pre_roll: deque[bytes]
    pending: bytearray = field(default_factory=bytearray)
    active: bool = False
    utterance_id: str = ""
    frames: list[bytes] = field(default_factory=list)
    sent_frames: int = 0
    speech_frames: int = 0
    silence_frames: int = 0
    chunk_index: int = 0
    last_frame_at: float | None = None
    checked_speech_end: int = -1

    def reset(self) -> None:
        self.active = False
        self.utterance_id = ""
        self.frames.clear()
        self.sent_frames = 0
        self.speech_frames = 0
        self.silence_frames = 0
        self.chunk_index = 0
        self.checked_speech_end = -1


@dataclass(frozen=True, slots=True)
class _EndpointProbe:
    speaker_id: str
    utterance_id: str
    speech_end: int
    wav_bytes: bytes


class MultiSpeakerSegmenter:
    """Per-speaker RMS-VAD, silence-commit, Smart Turn, and early-chunk segmenter."""

    def __init__(
        self,
        *,
        config: VoiceSegmenterConfig | None = None,
        turn_endpoint_fn: TurnEndpointFn | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = config or VoiceSegmenterConfig()
        self._turn_endpoint_fn = turn_endpoint_fn
        self._clock = clock
        self._lock = threading.Lock()
        self._tracks: dict[str, _SpeakerTrack] = {}
        self._speaker_names: dict[str, str] = {}
        self._utterance_seq = 0

        f_s = self._cfg.frame_s
        self._pre_roll_frames = max(0, round(self._cfg.pre_roll_s / f_s))
        self._min_speech_frames = max(1, round(self._cfg.min_speech_s / f_s))
        self._pause_check_frames = max(1, round(self._cfg.pause_check_s / f_s))
        self._silence_commit_frames = max(1, round(self._cfg.silence_commit_s / f_s))
        self._early_chunk_frames = (
            max(1, round(self._cfg.early_chunk_s / f_s))
            if self._cfg.early_chunk_s > 0
            else 0
        )
        self._max_utterance_frames = max(1, round(self._cfg.max_utterance_s / f_s))
        self._endpoint_window_frames = max(1, round(self._cfg.endpoint_window_s / f_s))

    def set_speaker_name(self, speaker_id: str, name: str) -> None:
        cleaned = " ".join(name.split())
        if speaker_id and cleaned:
            with self._lock:
                self._speaker_names[speaker_id] = cleaned

    def push_pcm16(
        self,
        speaker_id: str,
        pcm: bytes,
        *,
        sample_rate: int | None = None,
        now: float | None = None,
    ) -> list[AudioClip]:
        """Ingest mono 16-bit LE PCM bytes for `speaker_id` and return ready clips."""
        if sample_rate is not None and sample_rate != self._cfg.sample_rate:
            raise ValueError(
                f"Expected {self._cfg.sample_rate} Hz PCM16, got {sample_rate} Hz"
            )
        if len(pcm) % 2 != 0:
            raise ValueError("PCM16 chunk must have an even byte length")
        ts = self._clock() if now is None else now
        clips: list[AudioClip] = []
        probe: _EndpointProbe | None = None

        chunk_s = (len(pcm) // 2) / self._cfg.sample_rate
        with self._lock:
            track = self._get_track_locked(speaker_id)
            if track.active and track.last_frame_at is not None:
                gap_s = max(0.0, (ts - chunk_s) - track.last_frame_at)
                if (
                    track.silence_frames * self._cfg.frame_s + gap_s
                    >= self._cfg.silence_commit_s
                    and (clip := self._finalize_locked(speaker_id, track)) is not None
                ):
                    clips.append(clip)
            track.last_frame_at = ts
            track.pending.extend(pcm)
            f_bytes = self._cfg.frame_bytes
            while len(track.pending) >= f_bytes:
                frame = bytes(track.pending[:f_bytes])
                del track.pending[:f_bytes]
                emitted, maybe_probe = self._step_frame_locked(speaker_id, track, frame)
                if emitted is not None:
                    clips.append(emitted)
                if maybe_probe is not None:
                    probe = maybe_probe

        if probe is not None and (clip := self._run_probe(probe)) is not None:
            clips.append(clip)
        return clips

    def tick(self, now: float | None = None) -> list[AudioClip]:
        """Advance wall-clock silence timers (for platforms that drop silent frames)."""
        ts = self._clock() if now is None else now
        clips: list[AudioClip] = []
        probes: list[_EndpointProbe] = []

        with self._lock:
            for speaker_id, track in self._tracks.items():
                if not track.active or track.last_frame_at is None:
                    continue
                gap_s = max(0.0, ts - track.last_frame_at)
                total_silence_s = track.silence_frames * self._cfg.frame_s + gap_s
                if total_silence_s >= self._cfg.silence_commit_s:
                    if (clip := self._finalize_locked(speaker_id, track)) is not None:
                        clips.append(clip)
                elif (
                    self._turn_endpoint_fn is not None
                    and total_silence_s >= self._cfg.pause_check_s
                    and (probe := self._make_probe_locked(speaker_id, track))
                    is not None
                ):
                    probes.append(probe)

        for probe in probes:
            if (clip := self._run_probe(probe)) is not None:
                clips.append(clip)
        return clips

    def flush_all(self) -> list[AudioClip]:
        """Finalize every active speaker buffer (e.g. on meeting end or shutdown)."""
        clips: list[AudioClip] = []
        with self._lock:
            for speaker_id, track in self._tracks.items():
                if (
                    track.active
                    and (clip := self._finalize_locked(speaker_id, track)) is not None
                ):
                    clips.append(clip)
        return clips

    def _get_track_locked(self, speaker_id: str) -> _SpeakerTrack:
        track = self._tracks.get(speaker_id)
        if track is None:
            track = _SpeakerTrack(pre_roll=deque(maxlen=self._pre_roll_frames))
            self._tracks[speaker_id] = track
        return track

    def _step_frame_locked(
        self, speaker_id: str, track: _SpeakerTrack, frame: bytes
    ) -> tuple[AudioClip | None, _EndpointProbe | None]:
        rms = _frame_rms(frame)
        if not track.active:
            if rms < self._cfg.speech_rms_start:
                track.pre_roll.append(frame)
                return None, None
            self._utterance_seq += 1
            track.active = True
            track.utterance_id = f"u-{self._utterance_seq}"
            track.frames = [*track.pre_roll, frame]
            track.pre_roll.clear()
            track.speech_frames = 1
            track.silence_frames = 0
            track.sent_frames = 0
            track.chunk_index = 0
            track.checked_speech_end = -1
            return None, None

        track.frames.append(frame)
        if rms >= self._cfg.speech_rms_continue:
            track.speech_frames += 1
            track.silence_frames = 0
            track.checked_speech_end = -1
        else:
            track.silence_frames += 1

        if len(track.frames) >= self._max_utterance_frames:
            return self._finalize_locked(speaker_id, track), None

        if track.silence_frames >= self._silence_commit_frames:
            return self._finalize_locked(speaker_id, track), None

        if (
            self._turn_endpoint_fn is not None
            and track.silence_frames >= self._pause_check_frames
        ):
            return None, self._make_probe_locked(speaker_id, track)

        if (
            self._early_chunk_frames > 0
            and track.speech_frames >= self._min_speech_frames
            and (len(track.frames) - track.sent_frames) >= self._early_chunk_frames
        ):
            return self._emit_preliminary_locked(speaker_id, track), None

        return None, None

    def _make_probe_locked(
        self, speaker_id: str, track: _SpeakerTrack
    ) -> _EndpointProbe | None:
        if track.speech_frames < self._min_speech_frames and track.chunk_index == 0:
            return None
        speech_end = len(track.frames) - track.silence_frames
        if speech_end <= 0 or track.checked_speech_end == speech_end:
            return None
        track.checked_speech_end = speech_end
        tail = track.frames[-self._endpoint_window_frames :]
        wav = encode_wav_pcm16(b"".join(tail), self._cfg.sample_rate)
        return _EndpointProbe(speaker_id, track.utterance_id, speech_end, wav)

    def _run_probe(self, probe: _EndpointProbe) -> AudioClip | None:
        assert self._turn_endpoint_fn is not None
        try:
            complete = self._turn_endpoint_fn(probe.wav_bytes)
        except Exception:
            logger.warning(
                "Voice turn-endpoint callback failed for %s; falling back to silence",
                probe.speaker_id,
                exc_info=True,
            )
            return None
        if not complete:
            return None
        with self._lock:
            track = self._tracks.get(probe.speaker_id)
            if (
                track is None
                or not track.active
                or track.utterance_id != probe.utterance_id
                or len(track.frames) - track.silence_frames != probe.speech_end
            ):
                return None
            return self._finalize_locked(probe.speaker_id, track)

    def _emit_preliminary_locked(
        self, speaker_id: str, track: _SpeakerTrack
    ) -> AudioClip:
        slice_frames = track.frames[track.sent_frames :]
        track.sent_frames = len(track.frames)
        track.chunk_index += 1
        pcm = b"".join(slice_frames)
        return AudioClip(
            speaker_id=speaker_id,
            speaker_name=self._speaker_names.get(speaker_id, speaker_id),
            wav_bytes=encode_wav_pcm16(pcm, self._cfg.sample_rate),
            duration_s=len(slice_frames) * self._cfg.frame_s,
            utterance_id=track.utterance_id,
            kind="preliminary",
            chunk_index=track.chunk_index,
        )

    def _finalize_locked(
        self, speaker_id: str, track: _SpeakerTrack
    ) -> AudioClip | None:
        if track.speech_frames < self._min_speech_frames and track.chunk_index == 0:
            track.reset()
            return None
        slice_frames = track.frames[track.sent_frames :]
        chunk_index = track.chunk_index + 1
        utterance_id = track.utterance_id
        wav = (
            encode_wav_pcm16(b"".join(slice_frames), self._cfg.sample_rate)
            if slice_frames
            else b""
        )
        duration_s = len(slice_frames) * self._cfg.frame_s
        track.reset()
        return AudioClip(
            speaker_id=speaker_id,
            speaker_name=self._speaker_names.get(speaker_id, speaker_id),
            wav_bytes=wav,
            duration_s=duration_s,
            utterance_id=utterance_id,
            kind="final",
            chunk_index=chunk_index,
        )
