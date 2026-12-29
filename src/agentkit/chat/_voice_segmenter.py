"""Platform-agnostic 16 kHz mono PCM16 voice segmenter for semi-live meeting audio."""

from __future__ import annotations

import io
import logging
import math
import threading
import time
import wave
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from agentkit._markdown import render
from agentkit.chat._validate import check_positive_int, check_seconds

__all__ = [
    "AudioClip",
    "MultiSpeakerSegmenter",
    "TurnEndpointFn",
    "VoiceSegmenterConfig",
    "encode_wav_pcm16",
    "format_voice_message",
]

logger = logging.getLogger("agentkit.chat.voice_segmenter")

ClipKind = Literal["preliminary", "final"]
TurnEndpointFn = Callable[[bytes], bool]
_TIME_EPS = 1e-9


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
        for name in ("sample_rate", "frame_ms"):
            check_positive_int(getattr(self, name), name)
        if (self.sample_rate * self.frame_ms) % 1000 != 0:
            raise ValueError("sample_rate * frame_ms must be divisible by 1000")
        for name in (
            "speech_rms_start",
            "speech_rms_continue",
            "min_speech_s",
            "pause_check_s",
            "silence_commit_s",
            "max_utterance_s",
            "endpoint_window_s",
        ):
            check_seconds(getattr(self, name), name)
        for name in ("pre_roll_s", "early_chunk_s"):
            check_seconds(getattr(self, name), name, allow_zero=True)
        for lo, hi in (
            ("speech_rms_continue", "speech_rms_start"),
            ("pause_check_s", "silence_commit_s"),
            ("min_speech_s", "max_utterance_s"),
        ):
            if getattr(self, lo) > getattr(self, hi):
                raise ValueError(f"{lo} must not exceed {hi}")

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
    check_positive_int(sample_rate, "sample_rate")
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
        section = "voice_preliminary"
    elif clip.chunk_index > 1:
        section = "voice_final_part"
    else:
        section = "voice_final"
    return render(
        f"chat/prompts#{section}",
        speaker=clip.speaker_name,
        duration=f"{clip.duration_s:.1f}",
        utterance_id=clip.utterance_id,
        chunk_index=clip.chunk_index,
    )


def _frame_rms(frame: bytes) -> float:
    samples = array("h")
    samples.frombytes(frame)
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq) / 32768.0


@dataclass
class _SpeakerTrack:
    pre_roll: deque[tuple[float, bytes]]
    pending: bytearray = field(default_factory=bytearray)
    active: bool = False
    is_continuation: bool = False
    utterance_id: str = ""
    frames: list[bytes] = field(default_factory=list)
    sent_frames: int = 0
    speech_frames: int = 0
    last_speech_frame: int = 0
    silence_frames: int = 0
    speech_ended_at: float | None = None
    chunk_index: int = 0
    last_frame_at: float | None = None
    checked_speech_end: int = -1
    turn_complete: bool = False

    def reset(self, *, clear_pending: bool = False) -> None:
        self.active = False
        self.is_continuation = False
        self.utterance_id = ""
        self.frames.clear()
        self.sent_frames = 0
        self.speech_frames = 0
        self.last_speech_frame = 0
        self.silence_frames = 0
        self.speech_ended_at = None
        self.chunk_index = 0
        self.checked_speech_end = -1
        self.turn_complete = False
        if clear_pending:
            self.pending.clear()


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

        chunk_s = (len(pcm) // 2) / self._cfg.sample_rate
        with self._lock:
            track = self._get_track_locked(speaker_id)
            if track.active and track.turn_complete:
                emitted = self._finalize_locked(speaker_id, track, flush_pending=True)
                if emitted is not None:
                    clips.append(emitted)
            gap_s = (
                max(0.0, (ts - chunk_s) - track.last_frame_at)
                if track.last_frame_at is not None
                else 0.0
            )
            if gap_s > 0.0:
                if track.active:
                    emitted = self._check_wall_silence_locked(
                        speaker_id, track, self._silence_s(track, ts - chunk_s)
                    )
                    if emitted is not None:
                        clips.append(emitted)
                    if (
                        track.active
                        and gap_s >= self._cfg.pause_check_s
                        and track.pending
                    ):
                        pad = self._cfg.frame_bytes - len(track.pending)
                        track.frames.append(bytes(track.pending) + b"\x00" * pad)
                        track.pending.clear()
                if not track.active:
                    stale_s = self._cfg.pre_roll_s or self._cfg.pause_check_s
                    if gap_s + _TIME_EPS >= stale_s:
                        track.pre_roll.clear()
                        track.pending.clear()

            track.last_frame_at = (
                ts if track.last_frame_at is None else max(track.last_frame_at, ts)
            )
            track.pending.extend(pcm)
            f_bytes = self._cfg.frame_bytes
            while len(track.pending) >= f_bytes:
                frame = bytes(track.pending[:f_bytes])
                del track.pending[:f_bytes]
                rem_s = (len(track.pending) // 2) / self._cfg.sample_rate
                emitted = self._step_frame_locked(speaker_id, track, frame, ts - rem_s)
                if emitted is not None:
                    clips.append(emitted)
        return clips

    def tick(self, now: float | None = None) -> list[AudioClip]:
        """Commit speakers that went silent or whose turn was found complete."""
        ts = self._clock() if now is None else now
        clips: list[AudioClip] = []
        with self._lock:
            for speaker_id, track in self._tracks.items():
                if not track.active or track.last_frame_at is None:
                    continue
                silence_s = self._silence_s(track, ts)
                emitted = self._check_wall_silence_locked(speaker_id, track, silence_s)
                if emitted is not None:
                    clips.append(emitted)
        return clips

    def has_pending_turn_endpoints(self, now: float | None = None) -> bool:
        """Return True when any speaker is due for a turn-endpoint probe."""
        if self._turn_endpoint_fn is None:
            return False
        ts = self._clock() if now is None else now
        with self._lock:
            return any(self._is_probe_due_locked(t, ts) for t in self._tracks.values())

    def check_turn_endpoints(self, now: float | None = None) -> None:
        """Probe each due pause off-lock so `tick` can commit completed turns."""
        if self._turn_endpoint_fn is None:
            return
        ts = self._clock() if now is None else now
        with self._lock:
            probes = [
                self._make_probe_locked(sid, t)
                for sid, t in self._tracks.items()
                if self._is_probe_due_locked(t, ts)
            ]
        for probe in probes:
            self._run_probe(self._turn_endpoint_fn, probe, now=now)

    def _silence_s(self, track: _SpeakerTrack, at_ts: float) -> float:
        frame_s = track.silence_frames * self._cfg.frame_s
        if track.speech_ended_at is None:
            return frame_s
        return max(frame_s, at_ts - track.speech_ended_at)

    def _check_wall_silence_locked(
        self,
        speaker_id: str,
        track: _SpeakerTrack,
        total_silence_s: float,
    ) -> AudioClip | None:
        if track.is_continuation and track.speech_frames == 0:
            if total_silence_s + _TIME_EPS >= self._cfg.pause_check_s:
                track.reset(clear_pending=True)
            return None
        if (
            track.turn_complete
            or total_silence_s + _TIME_EPS >= self._cfg.silence_commit_s
        ):
            return self._finalize_locked(speaker_id, track, flush_pending=True)
        return None

    def flush_all(self) -> list[AudioClip]:
        """Finalize every active speaker buffer (e.g. on meeting end or shutdown)."""
        clips: list[AudioClip] = []
        with self._lock:
            for speaker_id, track in self._tracks.items():
                if (
                    track.active
                    and (
                        clip := self._finalize_locked(
                            speaker_id, track, flush_pending=True
                        )
                    )
                    is not None
                ):
                    clips.append(clip)
        return clips

    def _get_track_locked(self, speaker_id: str) -> _SpeakerTrack:
        track = self._tracks.get(speaker_id)
        if track is None:
            track = _SpeakerTrack(pre_roll=deque(maxlen=self._pre_roll_frames))
            self._tracks[speaker_id] = track
        return track

    def _has_emittable_speech(self, track: _SpeakerTrack) -> bool:
        if track.chunk_index > 0:
            return True
        if track.is_continuation:
            return track.speech_frames > 0
        return track.speech_frames >= self._min_speech_frames

    def _take_pre_roll(self, track: _SpeakerTrack, start_ts: float) -> list[bytes]:
        cutoff = start_ts - self._cfg.pre_roll_s - _TIME_EPS
        frames = [f for end_ts, f in track.pre_roll if end_ts >= cutoff]
        track.pre_roll.clear()
        return frames

    def _begin_utterance_locked(
        self, track: _SpeakerTrack, *, is_continuation: bool = False
    ) -> None:
        self._utterance_seq += 1
        track.active = True
        track.is_continuation = is_continuation
        track.utterance_id = f"u-{self._utterance_seq}"

    def _step_frame_locked(
        self,
        speaker_id: str,
        track: _SpeakerTrack,
        frame: bytes,
        frame_end_ts: float,
    ) -> AudioClip | None:
        rms = _frame_rms(frame)
        frame_start_ts = frame_end_ts - self._cfg.frame_s
        if not track.active:
            if rms < self._cfg.speech_rms_start:
                track.pre_roll.append((frame_end_ts, frame))
                return None
            track.reset()
            self._begin_utterance_locked(track)
            track.frames = [*self._take_pre_roll(track, frame_start_ts), frame]
            track.speech_frames = 1
            track.last_speech_frame = len(track.frames)
            track.speech_ended_at = frame_end_ts
            return None

        if rms >= self._cfg.speech_rms_continue:
            brief_pause_s = min(0.25, self._cfg.pause_check_s)
            emitted: AudioClip | None = None
            if (
                self._early_chunk_frames > 0
                and self._silence_s(track, frame_start_ts) + _TIME_EPS >= brief_pause_s
                and self._has_emittable_speech(track)
                and (len(track.frames) - track.sent_frames) >= self._early_chunk_frames
            ):
                emitted = self._emit_preliminary_locked(speaker_id, track)
            if track.is_continuation and track.speech_frames == 0 and track.pre_roll:
                track.frames.extend(self._take_pre_roll(track, frame_start_ts))
            track.frames.append(frame)
            track.speech_frames += 1
            track.last_speech_frame = len(track.frames)
            track.silence_frames = 0
            track.speech_ended_at = frame_end_ts
            track.checked_speech_end = -1
            track.turn_complete = False
            if emitted is not None:
                return emitted
        else:
            track.silence_frames += 1
            silence_s = self._silence_s(track, frame_end_ts)
            if track.is_continuation and track.speech_frames == 0:
                track.pre_roll.append((frame_end_ts, frame))
                if silence_s + _TIME_EPS >= self._cfg.pause_check_s:
                    track.reset()
                return None
            track.frames.append(frame)

        if len(track.frames) >= self._max_utterance_frames:
            prev_silence_frames, prev_speech_ended_at = (
                track.silence_frames,
                track.speech_ended_at,
            )
            clip = self._finalize_locked(speaker_id, track, flush_pending=False)
            self._begin_utterance_locked(track, is_continuation=True)
            track.silence_frames = prev_silence_frames
            track.speech_ended_at = prev_speech_ended_at
            return clip

        silence_s = self._silence_s(track, frame_end_ts)
        if silence_s + _TIME_EPS >= self._cfg.silence_commit_s:
            return self._finalize_locked(speaker_id, track, flush_pending=False)
        return None

    def _is_probe_due_locked(self, track: _SpeakerTrack, ts: float) -> bool:
        if not track.active or not self._has_emittable_speech(track):
            return False
        speech_end = track.last_speech_frame
        if speech_end <= 0 or track.checked_speech_end == speech_end:
            return False
        silence_s = self._silence_s(track, ts)
        return (
            silence_s + _TIME_EPS >= self._cfg.pause_check_s
            and silence_s + _TIME_EPS < self._cfg.silence_commit_s
        )

    def _make_probe_locked(
        self, speaker_id: str, track: _SpeakerTrack
    ) -> _EndpointProbe:
        speech_end = track.last_speech_frame
        track.checked_speech_end = speech_end
        tail = track.frames[-self._endpoint_window_frames :]
        wav = encode_wav_pcm16(b"".join(tail), self._cfg.sample_rate)
        return _EndpointProbe(speaker_id, track.utterance_id, speech_end, wav)

    def _same_pause_locked(self, track: _SpeakerTrack, probe: _EndpointProbe) -> bool:
        return (
            track.active
            and track.utterance_id == probe.utterance_id
            and track.last_speech_frame == probe.speech_end
        )

    def _run_probe(
        self,
        ends_turn: TurnEndpointFn,
        probe: _EndpointProbe,
        *,
        now: float | None = None,
    ) -> None:
        with self._lock:
            ts = self._clock() if now is None else now
            track = self._tracks.get(probe.speaker_id)
            if (
                track is None
                or not self._same_pause_locked(track, probe)
                or self._silence_s(track, ts) + _TIME_EPS >= self._cfg.silence_commit_s
            ):
                return
        try:
            complete = ends_turn(probe.wav_bytes)
        except Exception:
            logger.warning(
                "Voice turn-endpoint failed for %s; falling back to silence",
                probe.speaker_id,
                exc_info=True,
            )
            return
        with self._lock:
            track = self._tracks[probe.speaker_id]
            if self._same_pause_locked(track, probe):
                track.turn_complete = complete

    def _make_clip_locked(
        self,
        speaker_id: str,
        utterance_id: str,
        pcm: bytes,
        kind: ClipKind,
        chunk_index: int,
    ) -> AudioClip:
        return AudioClip(
            speaker_id=speaker_id,
            speaker_name=self._speaker_names.get(speaker_id, speaker_id),
            wav_bytes=encode_wav_pcm16(pcm, self._cfg.sample_rate) if pcm else b"",
            duration_s=(len(pcm) // 2) / self._cfg.sample_rate,
            utterance_id=utterance_id,
            kind=kind,
            chunk_index=chunk_index,
        )

    def _emit_preliminary_locked(
        self, speaker_id: str, track: _SpeakerTrack
    ) -> AudioClip:
        pcm = b"".join(track.frames[track.sent_frames :])
        track.sent_frames = len(track.frames)
        track.chunk_index += 1
        return self._make_clip_locked(
            speaker_id, track.utterance_id, pcm, "preliminary", track.chunk_index
        )

    def _finalize_locked(
        self, speaker_id: str, track: _SpeakerTrack, *, flush_pending: bool
    ) -> AudioClip | None:
        if not self._has_emittable_speech(track):
            track.reset(clear_pending=flush_pending)
            return None
        pcm = b"".join(track.frames[track.sent_frames :])
        if flush_pending and track.pending:
            pcm += bytes(track.pending)
        clip = self._make_clip_locked(
            speaker_id, track.utterance_id, pcm, "final", track.chunk_index + 1
        )
        track.reset(clear_pending=flush_pending)
        return clip
