"""Unit tests for shared voice connector clip compression and fallback."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from support.audio import FAKE_M4A, fake_ffmpeg_m4a, has_ffmpeg_aac, tone

from agentkit.chat._voice_connector import encode_m4a_from_wav, ingest_clip
from agentkit.chat._voice_part import VoicePart
from agentkit.chat._voice_segmenter import AudioClip, encode_wav_pcm16


def _sample_clip(wav_bytes: bytes | None = None) -> AudioClip:
    payload = encode_wav_pcm16(tone(1.0)) if wav_bytes is None else wav_bytes
    return AudioClip(
        speaker_id="u1",
        speaker_name="Alice",
        wav_bytes=payload,
        duration_s=1.0,
        utterance_id="u-1",
        kind="final",
        chunk_index=1,
    )


def _capture_ingest(clip: AudioClip) -> tuple[str, list[tuple[str, bytes]]]:
    recorded: list[tuple[str, list[tuple[str, bytes]]]] = []

    def ingest(
        text: str,
        *,
        blocks_post: bool = True,
        voice_part: VoicePart | None = None,
        files: Sequence[tuple[str, Any]] = (),
    ) -> None:
        assert blocks_post is False
        assert voice_part == clip.voice_part
        recorded.append((text, [(name, fp.read()) for name, fp in files]))

    ingest_clip(ingest, clip)
    assert len(recorded) == 1
    return recorded[0]


def test_ingest_clip_attaches_m4a_when_ffmpeg_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = _sample_clip()
    monkeypatch.setattr(subprocess, "run", fake_ffmpeg_m4a)
    text, files = _capture_ingest(clip)
    assert "[voice] Alice" in text
    [(name, audio)] = files
    assert re.fullmatch(r"recording-\d{13}-1000ms\.m4a", name)
    assert audio == FAKE_M4A


@pytest.mark.skipif(not has_ffmpeg_aac(), reason="ffmpeg with AAC encoder unavailable")
def test_encode_m4a_from_wav_compresses_with_real_ffmpeg(tmp_path: Path) -> None:
    clip = replace(_sample_clip(encode_wav_pcm16(tone(2.0))), duration_s=2.0)
    m4a = encode_m4a_from_wav(clip.wav_bytes)
    assert m4a is not None
    assert m4a[4:8] == b"ftyp"
    assert len(m4a) * 4 < len(clip.wav_bytes)

    m4a_path = tmp_path / "clip.m4a"
    m4a_path.write_bytes(m4a)
    decoded = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-f",
            "mov",
            "-enable_drefs",
            "0",
            "-codec_whitelist",
            "aac",
            "-threads",
            "1",
            "-i",
            str(m4a_path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert decoded.returncode == 0
    assert len(decoded.stdout) >= 16_000 * 2 * 2

    text, files = _capture_ingest(clip)
    assert "[voice] Alice" in text
    assert len(files) == 1
    assert re.fullmatch(r"recording-\d{13}-2000ms\.m4a", files[0][0])
    assert files[0][1][4:8] == b"ftyp"


def test_ingest_clip_skips_attachment_when_wav_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def unexpected(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("ffmpeg should not run for empty audio")

    monkeypatch.setattr(subprocess, "run", unexpected)
    assert encode_m4a_from_wav(b"") is None
    _, files = _capture_ingest(replace(_sample_clip(b""), chunk_index=2))
    assert files == []
    assert not called


@pytest.mark.parametrize(
    "mode",
    [
        "missing",
        "timeout",
        "nonzero",
        "invalid_output",
        "truncated_ftyp",
        "empty_moov",
        "non_audio_track",
        "non_aac_esds",
        "truncated_esds_config",
        "non_aac_audio_object_type",
        "missing_stsc",
        "chunk_exceeds_mdat_via_stsc",
        "chunk_past_mdat",
    ],
)
def test_ingest_clip_falls_back_to_wav_when_ffmpeg_fails(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = _sample_clip()

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if mode == "missing":
            raise FileNotFoundError("ffmpeg")
        if mode == "timeout":
            raise subprocess.TimeoutExpired(cmd, 15.0)
        if mode == "nonzero":
            return subprocess.CompletedProcess(cmd, 1, b"", b"encoder error")
        if mode == "truncated_ftyp":
            Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x1cftypM4A \x00\x00\x02\x00")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "empty_moov":
            Path(cmd[-1]).write_bytes(
                b"\x00\x00\x00\x1cftypM4A \x00\x00\x02\x00M4A mp42isom"
                b"\x00\x00\x00\x0cmoov\x00\x00\x00\x00"
                b"\x00\x00\x00\x0cmdat\x01\x02\x03\x04"
            )
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "non_audio_track":
            Path(cmd[-1]).write_bytes(FAKE_M4A.replace(b"soun", b"vide", 1))
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "non_aac_esds":
            Path(cmd[-1]).write_bytes(
                FAKE_M4A.replace(
                    b"\x04\x80\x80\x80\x17\x40", b"\x04\x80\x80\x80\x17\x6b", 1
                )
            )
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "truncated_esds_config":
            Path(cmd[-1]).write_bytes(
                FAKE_M4A.replace(
                    b"\x05\x80\x80\x80\x05\x14\x08\x56\xe5\x00",
                    b"\x05\x80\x80\x80\x01\x14\x00\x00\x00\x00",
                    1,
                )
            )
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "non_aac_audio_object_type":
            Path(cmd[-1]).write_bytes(
                FAKE_M4A.replace(
                    b"\x05\x80\x80\x80\x05\x14\x08",
                    b"\x05\x80\x80\x80\x05\x44\x08",
                    1,
                )
            )
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "missing_stsc":
            Path(cmd[-1]).write_bytes(FAKE_M4A.replace(b"stsc", b"free", 1))
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "chunk_exceeds_mdat_via_stsc":

            def box(tag: bytes, body: bytes) -> bytes:
                return (8 + len(body)).to_bytes(4, "big") + tag + body

            stsd_at = FAKE_M4A.index(b"stsd")
            stsd_size = int.from_bytes(FAKE_M4A[stsd_at - 4 : stsd_at], "big")
            stsd = FAKE_M4A[stsd_at - 4 : stsd_at - 4 + stsd_size]
            stsc = box(
                b"stsc",
                b"\x00\x00\x00\x00"
                + (2).to_bytes(4, "big")
                + (1).to_bytes(4, "big")
                + (1).to_bytes(4, "big")
                + (1).to_bytes(4, "big")
                + (2).to_bytes(4, "big")
                + (2).to_bytes(4, "big")
                + (1).to_bytes(4, "big"),
            )
            stsz = box(
                b"stsz",
                b"\x00\x00\x00\x00\x00\x00\x00\x00"
                + (3).to_bytes(4, "big")
                + (100).to_bytes(4, "big")
                + (200).to_bytes(4, "big")
                + (10).to_bytes(4, "big"),
            )
            ftyp = box(b"ftyp", b"M4A \x00\x00\x02\x00M4A isom")
            hdlr = box(b"hdlr", b"\x00\x00\x00\x00\x00\x00\x00\x00soun" + b"\x00" * 13)
            placeholder_stco = box(b"stco", b"\x00" * 16)
            moov_len = len(
                box(
                    b"moov",
                    box(
                        b"trak",
                        box(
                            b"mdia",
                            hdlr
                            + box(
                                b"minf",
                                box(b"stbl", stsd + stsc + stsz + placeholder_stco),
                            ),
                        ),
                    ),
                )
            )
            mdat_data_start = len(ftyp) + moov_len + 8
            stco = box(
                b"stco",
                b"\x00\x00\x00\x00"
                + (2).to_bytes(4, "big")
                + mdat_data_start.to_bytes(4, "big")
                + (mdat_data_start + 380).to_bytes(4, "big"),
            )
            moov = box(
                b"moov",
                box(
                    b"trak",
                    box(
                        b"mdia",
                        hdlr + box(b"minf", box(b"stbl", stsd + stsc + stsz + stco)),
                    ),
                ),
            )
            mdat = box(b"mdat", b"\x00" * 494)
            Path(cmd[-1]).write_bytes(ftyp + moov + mdat)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if mode == "chunk_past_mdat":
            stco_at = FAKE_M4A.index(b"stco")
            bad = bytearray(FAKE_M4A)
            bad[stco_at + 12 : stco_at + 16] = (len(FAKE_M4A) - 1).to_bytes(4, "big")
            Path(cmd[-1]).write_bytes(bytes(bad))
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        Path(cmd[-1]).write_bytes(b"not-an-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    _, files = _capture_ingest(clip)
    [(name, audio)] = files
    assert re.fullmatch(r"recording-\d{13}\.wav", name)
    assert audio == clip.wav_bytes


def test_has_ffmpeg_aac_requires_ipod_muxer(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "-encoders" in cmd:
            return subprocess.CompletedProcess(cmd, 0, " A..... aac  AAC\n", "")
        return subprocess.CompletedProcess(cmd, 0, "  E mp4  MP4\n", "")

    has_ffmpeg_aac.cache_clear()
    monkeypatch.setattr(subprocess, "run", fake_run)
    try:
        assert has_ffmpeg_aac() is False
    finally:
        has_ffmpeg_aac.cache_clear()
