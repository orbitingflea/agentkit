"""Unit tests for the platform-agnostic 16 kHz mono PCM16 voice segmenter."""

from __future__ import annotations

import io
import wave
from typing import Any, cast

import pytest
from support.audio import silence, tone

from agentkit.chat._voice_part import VoicePart
from agentkit.chat._voice_segmenter import (
    MultiSpeakerSegmenter,
    VoiceSegmenterConfig,
    encode_wav_pcm16,
    format_voice_message,
)

SAMPLE_RATE = 16_000


def _wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == SAMPLE_RATE
        return wf.getnframes() / wf.getframerate()


def test_silence_commit_includes_pre_roll_and_formats_speaker() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.2,
        min_speech_s=0.2,
        silence_commit_s=0.4,
        pause_check_s=0.2,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    seg.set_speaker_name("u1", "Alice  Smith")

    assert seg.push_pcm16("u1", silence(0.3), now=1.0) == []
    assert seg.push_pcm16("u1", tone(0.5), now=1.5) == []
    clips = seg.push_pcm16("u1", silence(0.5), now=2.0)

    assert len(clips) == 1
    clip = clips[0]
    assert clip.speaker_id == "u1"
    assert clip.speaker_name == "Alice Smith"
    assert clip.kind == "final"
    assert clip.chunk_index == 1
    assert _wav_duration(clip.wav_bytes) == pytest.approx(1.1, abs=0.05)
    assert format_voice_message(clip).startswith("[voice] Alice Smith (")


def test_short_noise_click_is_discarded() -> None:
    cfg = VoiceSegmenterConfig(
        min_speech_s=0.3, silence_commit_s=0.3, pause_check_s=0.2
    )
    seg = MultiSpeakerSegmenter(config=cfg)

    assert seg.push_pcm16("u1", tone(0.1), now=1.0) == []
    assert seg.push_pcm16("u1", silence(0.4), now=1.4) == []


def test_wall_clock_tick_commits_when_silent_frames_stop() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=0.8,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    assert seg.push_pcm16("u1", tone(0.4), now=10.0) == []
    assert seg.tick(now=10.5) == []
    clips = seg.tick(now=10.85)
    assert len(clips) == 1
    assert clips[0].kind == "final"
    assert _wav_duration(clips[0].wav_bytes) == pytest.approx(0.4, abs=0.02)


def test_wall_clock_gap_between_pushes_splits_utterances() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=0.8,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    assert seg.push_pcm16("u1", tone(0.4), now=1.0) == []
    clips = seg.push_pcm16("u1", tone(0.3), now=3.0)
    assert len(clips) == 1
    flushed = seg.flush_all()
    assert len(flushed) == 1
    assert flushed[0].utterance_id != clips[0].utterance_id
    assert clips[0].voice_part is flushed[0].voice_part is None


def test_turn_endpoint_commits_on_short_pause_and_holds_on_false() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=1.2,
        endpoint_window_s=2.0,
        early_chunk_s=0.0,
    )
    seen_durations: list[float] = []
    decisions = iter([False, True])

    def probe(wav: bytes) -> bool:
        seen_durations.append(_wav_duration(wav))
        return next(decisions)

    seg = MultiSpeakerSegmenter(config=cfg, turn_endpoint_fn=probe)
    assert seg.push_pcm16("u1", tone(0.4), now=1.0) == []
    seg.check_turn_endpoints(now=1.35)
    assert seg.tick(now=1.35) == []
    assert len(seen_durations) == 1
    seg.check_turn_endpoints(now=1.5)
    assert seg.tick(now=1.5) == []
    assert len(seen_durations) == 1

    assert seg.push_pcm16("u1", tone(0.4), now=1.6) == []
    seg.check_turn_endpoints(now=1.95)
    clips = seg.tick(now=1.95)
    assert len(clips) == 1
    assert clips[0].kind == "final"
    assert len(seen_durations) == 2


def test_speech_during_the_turn_endpoint_check_keeps_the_turn_open() -> None:
    def talks_on(_wav: bytes) -> bool:
        assert seg.push_pcm16("u1", tone(0.4), now=2.0) == []
        return True

    seg = MultiSpeakerSegmenter(turn_endpoint_fn=talks_on)
    assert seg.push_pcm16("u1", tone(0.4), now=1.0) == []
    seg.check_turn_endpoints(now=1.7)
    assert seg.tick(now=2.1) == []


def test_turn_endpoint_error_falls_back_to_silence_commit() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=0.8,
        early_chunk_s=0.0,
    )

    def broken(_wav: bytes) -> bool:
        raise RuntimeError("boom")

    seg = MultiSpeakerSegmenter(config=cfg, turn_endpoint_fn=broken)
    assert seg.push_pcm16("u1", tone(0.4), now=1.0) == []
    seg.check_turn_endpoints(now=1.35)
    assert seg.tick(now=1.35) == []
    clips = seg.tick(now=1.85)
    assert len(clips) == 1
    assert clips[0].kind == "final"


def test_early_preliminary_chunk_emits_on_pause_resume_not_silence() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.4,
        silence_commit_s=0.8,
        early_chunk_s=1.0,
        max_utterance_s=5.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    # Continuous speech + trailing silence reaching early_chunk_s without resuming
    # must emit a single final clip, never a misleading "still speaking" partial.
    assert seg.push_pcm16("u1", tone(0.9), now=0.9) == []
    done = seg.push_pcm16("u1", silence(0.9), now=1.8)
    assert len(done) == 1
    assert done[0].kind == "final"
    assert done[0].chunk_index == 1

    # Speaking >= early_chunk_s, pausing briefly (>= 0.25s), then resuming emits
    # the preliminary clip at the pause boundary and keeps the resumed speech for final.
    assert seg.push_pcm16("u1", tone(1.0), now=10.0) == []
    assert seg.push_pcm16("u1", silence(0.3), now=10.3) == []
    prelim = seg.push_pcm16("u1", tone(0.4), now=10.7)
    assert len(prelim) == 1
    assert prelim[0].kind == "preliminary"
    assert prelim[0].chunk_index == 1
    msg = format_voice_message(prelim[0])
    assert "partial 1, still speaking" in msg
    assert "do not post" not in msg

    final = seg.tick(now=11.6)
    assert len(final) == 1
    assert final[0].kind == "final"
    assert final[0].utterance_id == prelim[0].utterance_id
    assert final[0].chunk_index == 2
    assert _wav_duration(final[0].wav_bytes) == pytest.approx(0.4, abs=0.02)
    assert "final 2" in format_voice_message(final[0])
    utterance_id = prelim[0].utterance_id
    assert prelim[0].voice_part == VoicePart(utterance_id, "preliminary")
    assert final[0].voice_part == VoicePart(utterance_id, "final")


def test_utterance_ids_differ_between_calls() -> None:
    clips = []
    for _ in range(2):
        seg = MultiSpeakerSegmenter()
        seg.push_pcm16("u1", tone(0.4), now=1.0)
        clips += seg.flush_all()
    assert len({clip.utterance_id for clip in clips}) == 2


def test_multi_speaker_tracks_stay_isolated() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=0.5,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    seg.set_speaker_name("a", "Alice")
    seg.set_speaker_name("b", "Bob")

    assert seg.push_pcm16("a", tone(0.4), now=1.0) == []
    assert seg.push_pcm16("b", tone(0.4), now=1.2) == []
    clips_a = seg.tick(now=1.55)
    assert [c.speaker_name for c in clips_a] == ["Alice"]
    clips_b = seg.tick(now=1.75)
    assert [c.speaker_name for c in clips_b] == ["Bob"]


def test_validation_rejects_bad_pcm_and_config() -> None:
    seg = MultiSpeakerSegmenter()
    with pytest.raises(ValueError, match="16000 Hz"):
        seg.push_pcm16("u1", b"\x00\x00", sample_rate=48_000)
    with pytest.raises(ValueError, match="even byte"):
        seg.push_pcm16("u1", b"\x00")
    with pytest.raises(ValueError, match="even byte"):
        encode_wav_pcm16(b"\x00")
    with pytest.raises(ValueError, match="speech_rms_continue"):
        VoiceSegmenterConfig(speech_rms_start=0.01, speech_rms_continue=0.02)
    with pytest.raises(ValueError, match="min_speech_s"):
        VoiceSegmenterConfig(min_speech_s=2.0, max_utterance_s=1.0)


def test_unaligned_chunks_and_max_utterance_cap() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.1,
        pause_check_s=0.2,
        silence_commit_s=0.5,
        early_chunk_s=0.0,
        max_utterance_s=0.6,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    raw = tone(0.6)
    clips = []
    for i in range(0, len(raw), 100):
        clips.extend(seg.push_pcm16("u1", raw[i : i + 100], now=0.0))
    assert len(clips) == 1
    assert clips[0].kind == "final"
    assert _wav_duration(clips[0].wav_bytes) == pytest.approx(0.6, abs=0.02)


def test_early_preliminary_chunk_works_across_dropped_silence_gap() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.4,
        silence_commit_s=0.8,
        early_chunk_s=1.0,
        max_utterance_s=5.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    assert seg.push_pcm16("u1", tone(1.0), now=1.0) == []
    # 0.3s dropped silence gap before speech resumes (chunk starts at 1.3, ends at 1.7).
    prelim = seg.push_pcm16("u1", tone(0.4), now=1.7)
    assert len(prelim) == 1
    assert prelim[0].kind == "preliminary"
    assert _wav_duration(prelim[0].wav_bytes) == pytest.approx(1.0, abs=0.02)

    final = seg.tick(now=2.6)
    assert len(final) == 1
    assert final[0].kind == "final"
    assert final[0].utterance_id == prelim[0].utterance_id
    assert final[0].chunk_index == 2
    assert _wav_duration(final[0].wav_bytes) == pytest.approx(0.4, abs=0.02)


def test_stale_pre_roll_and_partial_pending_do_not_bleed_across_gaps() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.3,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=0.8,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    assert seg.push_pcm16("u1", silence(0.3), now=1.0) == []
    assert seg.push_pcm16("u1", tone(0.51), now=600.0) == []
    flushed = seg.flush_all()
    assert len(flushed) == 1
    assert _wav_duration(flushed[0].wav_bytes) == pytest.approx(0.51, abs=0.005)

    assert seg.push_pcm16("u1", tone(0.4), now=610.0) == []
    flushed2 = seg.flush_all()
    assert len(flushed2) == 1
    assert _wav_duration(flushed2[0].wav_bytes) == pytest.approx(0.4, abs=0.005)


def test_max_utterance_cap_preserves_short_and_quieter_continuation() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.25,
        pause_check_s=0.6,
        silence_commit_s=1.4,
        early_chunk_s=0.0,
        max_utterance_s=1.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    # 1.0s loud speech hits cap, followed by 0.2s quieter speech (< speech_rms_start,
    # >= speech_rms_continue, and < min_speech_s).
    clips = seg.push_pcm16("u1", tone(1.0, amp=8191), now=1.0)
    assert len(clips) == 1
    assert _wav_duration(clips[0].wav_bytes) == pytest.approx(1.0, abs=0.02)

    assert seg.push_pcm16("u1", tone(0.2, amp=524), now=1.2) == []
    tail = seg.tick(now=2.7)
    assert len(tail) == 1
    assert _wav_duration(tail[0].wav_bytes) == pytest.approx(0.2, abs=0.02)

    # Stopping right at the cap emits no spurious empty continuation clip.
    clips2 = seg.push_pcm16("u1", tone(1.0, amp=8191), now=10.0)
    assert len(clips2) == 1
    assert seg.tick(now=12.0) == []
    assert seg.flush_all() == []


def test_sparse_silent_keepalives_and_empty_chunks_accumulate_silence() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.25,
        pause_check_s=0.6,
        silence_commit_s=1.4,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    assert seg.push_pcm16("u1", tone(1.0), now=1.0) == []
    # One 20ms silent keepalive at t=2.0 leaves 1.0s elapsed silence.
    assert seg.push_pcm16("u1", silence(0.02), now=2.0) == []
    # Next tick at t=2.45 reaches 1.45s >= 1.4s and commits.
    clips = seg.tick(now=2.45)
    assert len(clips) == 1
    assert clips[0].kind == "final"

    # Empty chunks alone also advance silence to commit.
    assert seg.push_pcm16("u1", tone(0.5), now=10.0) == []
    assert seg.push_pcm16("u1", b"", now=10.8) == []
    clips2 = seg.push_pcm16("u1", b"", now=11.5)
    assert len(clips2) == 1
    assert clips2[0].kind == "final"


def test_bursty_silent_packets_do_not_double_count_silence() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.25,
        pause_check_s=0.6,
        silence_commit_s=1.4,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    assert seg.push_pcm16("u1", tone(1.0), now=1.0) == []

    # Deliver 20 ms silent packets in bursts of 5 every 100 ms (real silence = t - 1.0).
    committed_at: float | None = None
    for burst in range(1, 20):
        t = 1.0 + burst * 0.1
        for _ in range(5):
            clips = seg.push_pcm16("u1", silence(0.02), now=t)
            if clips and committed_at is None:
                committed_at = t
        if committed_at is not None:
            break
    assert committed_at == pytest.approx(2.4, abs=0.05)


def test_pre_roll_preserved_after_max_utterance_cap_silence() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.3,
        min_speech_s=0.2,
        pause_check_s=0.6,
        silence_commit_s=1.4,
        early_chunk_s=0.0,
        max_utterance_s=1.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg)
    cap_clips = seg.push_pcm16("u1", tone(1.0), now=1.0)
    assert len(cap_clips) == 1
    assert seg.push_pcm16("u1", silence(0.6), now=1.6) == []
    assert seg.push_pcm16("u1", tone(0.5), now=2.1) == []
    next_clips = seg.flush_all()
    assert len(next_clips) == 1
    assert _wav_duration(next_clips[0].wav_bytes) == pytest.approx(0.8, abs=0.03)


def test_config_and_wav_encoder_reject_non_int_numeric_values() -> None:
    for bad in (16000.0, 16000.5, True, "16000"):
        with pytest.raises(ValueError, match="sample_rate"):
            VoiceSegmenterConfig(sample_rate=cast(Any, bad))
        with pytest.raises(ValueError, match="sample_rate"):
            encode_wav_pcm16(b"\x00\x00", sample_rate=cast(Any, bad))
    for bad in (20.0, 20.5, False, "20"):
        with pytest.raises(ValueError, match="frame_ms"):
            VoiceSegmenterConfig(frame_ms=cast(Any, bad))


def test_turn_endpoint_skips_when_already_past_silence_commit() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=0.8,
        early_chunk_s=0.0,
    )
    calls: list[bytes] = []
    seg = MultiSpeakerSegmenter(
        config=cfg, turn_endpoint_fn=lambda wav: calls.append(wav) or True
    )
    assert seg.push_pcm16("u1", tone(0.4), now=1.0) == []
    assert not seg.has_pending_turn_endpoints(now=1.8)
    seg.check_turn_endpoints(now=1.8)
    assert calls == []
    clips = seg.tick(now=1.8)
    assert len(clips) == 1
    assert clips[0].kind == "final"


def test_turn_endpoint_skips_flushed_or_resumed_peer_probe() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=1.2,
        early_chunk_s=0.0,
    )
    seen: list[bytes] = []

    def probe(wav: bytes) -> bool:
        seen.append(wav)
        if len(seen) == 1:
            seg.flush_all()
        return True

    seg = MultiSpeakerSegmenter(config=cfg, turn_endpoint_fn=probe)
    assert seg.push_pcm16("u1", tone(0.4), now=1.0) == []
    assert seg.push_pcm16("u2", tone(0.4), now=1.0) == []
    seg.check_turn_endpoints(now=1.35)
    assert len(seen) == 1


def test_zero_gap_pcm_after_turn_complete_commits_prior_turn() -> None:
    cfg = VoiceSegmenterConfig(
        pre_roll_s=0.0,
        min_speech_s=0.2,
        pause_check_s=0.3,
        silence_commit_s=1.2,
        early_chunk_s=0.0,
    )
    seg = MultiSpeakerSegmenter(config=cfg, turn_endpoint_fn=lambda _wav: True)
    assert seg.push_pcm16("u1", tone(0.4), now=1.0) == []
    assert seg.push_pcm16("u1", silence(0.3), now=1.3) == []
    seg.check_turn_endpoints(now=1.3)
    emitted = seg.push_pcm16("u1", tone(0.4), now=1.7)
    assert len(emitted) == 1
    assert emitted[0].kind == "final"
    next_clips = seg.flush_all()
    assert len(next_clips) == 1
    assert next_clips[0].utterance_id != emitted[0].utterance_id
