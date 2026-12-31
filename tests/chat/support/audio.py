"""Test sounds as 16-bit mono PCM and ffmpeg AAC probe helpers."""

from __future__ import annotations

import array
import functools
import math
import subprocess
from pathlib import Path
from typing import Any

FAKE_M4A = (
    b"\x00\x00\x00\x1cftypM4A \x00\x00\x02\x00M4A mp42isom"
    b"\x00\x00\x00\x0cmoov\x00\x00\x00\x00"
    b"\x00\x00\x00\x0cmdat\x01\x02\x03\x04"
)


def tone(seconds: float, *, amp: int = 6000, rate: int = 16_000) -> bytes:
    """Return a 440 Hz tone that the segmenter takes for speech."""
    step = 2.0 * math.pi * 440.0 / rate
    samples = (int(amp * math.sin(step * idx)) for idx in range(round(seconds * rate)))
    return array.array("h", samples).tobytes()


def silence(seconds: float, *, rate: int = 16_000) -> bytes:
    return bytes(2 * round(seconds * rate))


def fake_ffmpeg_m4a(
    cmd: list[str], **_kwargs: Any
) -> subprocess.CompletedProcess[bytes]:
    Path(cmd[-1]).write_bytes(FAKE_M4A)
    return subprocess.CompletedProcess(cmd, 0, b"", b"")


@functools.cache
def has_ffmpeg_aac() -> bool:
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False
    return proc.returncode == 0 and any(
        line.split()[1] == "aac"
        for line in proc.stdout.splitlines()
        if len(line.split()) >= 2 and line.lstrip().startswith("A")
    )
