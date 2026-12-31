"""Unit tests for shared voice connector clip compression and fallback."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from support.audio import tone

from agentkit.chat._voice_connector import encode_m4a_from_wav, ingest_clip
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
        files: Sequence[tuple[str, Any]] = (),
    ) -> None:
        assert blocks_post is False
        recorded.append((text, [(name, fp.read()) for name, fp in files]))

    ingest_clip(ingest, clip)
    assert len(recorded) == 1
    return recorded[0]


def test_encode_m4a_from_wav_compresses_and_ingest_attaches_m4a(
    tmp_path: Path,
) -> None:
    clip = _sample_clip(encode_wav_pcm16(tone(2.0)))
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
    assert files[0][0] == "u-1-1.m4a"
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
    _, files = _capture_ingest(_sample_clip(b""))
    assert files == []
    assert not called


@pytest.mark.parametrize("mode", ["missing", "timeout", "nonzero", "invalid_output"])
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
        Path(cmd[-1]).write_bytes(b"not-an-m4a")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    _, files = _capture_ingest(clip)
    assert files == [("u-1-1.wav", clip.wav_bytes)]
