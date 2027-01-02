"""Test sounds as 16-bit mono PCM and ffmpeg AAC probe helpers."""

from __future__ import annotations

import array
import base64
import functools
import math
import subprocess
from pathlib import Path
from typing import Any

FAKE_M4A = base64.b64decode(
    "AAAAHGZ0eXBNNEEgAAACAE00QSBpc29taXNvMgAAAwNtb292AAAAbG12aGQAAAAAAAAAAAAAAA"
    "AAAAPoAAAAMgABAAABAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA"
    "AEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAACLXRyYWsAAABcdGtoZAAAAAMAAA"
    "AAAAAAAAAAAAEAAAAAAAAAMgAAAAAAAAAAAAAAAQEAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAA"
    "AAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAACRlZHRzAAAAHGVsc3QAAAAAAAAAAQAAADIAAAQAAA"
    "EAAAAAAaVtZGlhAAAAIG1kaGQAAAAAAAAAAAAAAAAAAD6AAAAHIFXEAAAAAAAtaGRscgAAAAAA"
    "AAAAc291bgAAAAAAAAAAAAAAAFNvdW5kSGFuZGxlcgAAAAFQbWluZgAAABBzbWhkAAAAAAAAAA"
    "AAAAAkZGluZgAAABxkcmVmAAAAAAAAAAEAAAAMdXJsIAAAAAEAAAEUc3RibAAAAGpzdHNkAAAA"
    "AAAAAAEAAABabXA0YQAAAAAAAAABAAAAAAAAAAAAAQAQAAAAAD6AAAAAAAA2ZXNkcwAAAAADgI"
    "CAJQABAASAgIAXQBUAAAAAAIdqAACHagWAgIAFFAhW5QAGgICAAQIAAAAgc3R0cwAAAAAAAAAC"
    "AAAAAQAABAAAAAABAAADIAAAABxzdHNjAAAAAAAAAAEAAAABAAAAAgAAAAEAAAAcc3RzegAAAA"
    "AAAAAAAAAAAgAAARQAAADaAAAAFHN0Y28AAAAAAAAAAQAAAy8AAAAac2dwZAEAAAByb2xsAAAA"
    "AgAAAAH//wAAABxzYmdwAAAAAHJvbGwAAAABAAAAAgAAAAEAAABidWR0YQAAAFptZXRhAAAAAA"
    "AAACFoZGxyAAAAAAAAAABtZGlyYXBwbAAAAAAAAAAAAAAAAC1pbHN0AAAAJal0b28AAAAdZGF0"
    "YQAAAAEAAAAATGF2ZjYwLjE2LjEwMAAAAAhmcmVlAAAB9m1kYXTeAgBMYXZjNjAuMzEuMTAyAA"
    "JMalqo7MIulQWha3mV3z9cZxMdVkiTcSTaI9hOAZS37xdsnur3X6t+51Vn3mbunQ2E5S4xy9jm"
    "ntE6S2TqrfuHcW+HUIMmIvJVUuLcO4ta3lmnX2xdVWmerti5bcsjnWu2qw5LKdCpZKRjoVUxbP"
    "q4yyUrqWSstyqraRjqrDMW3bokxw0ascPDVNhjq0SY9uiTHDRwmw8NVEmOrjJjho4TYaKkdpKH"
    "aSipnmqR2qR2koFnoqZ5qkdqqBaSipnmqR2qodpKBZ6Kk4xZYooooooooooooooooooooooooo"
    "oooooooooooopQOUDlRmZTMoHKjMozMoHiByo2EYHKB4o2EfABIDUs9LYpM06nic+uf3utSVaZ"
    "Im0REQ+SAe6+Q/Vs1/kcseDdM86/BbD/WuzCpJsnRW28w0xbUl5dz02ptgmQhf+W9JVv6rU+wz"
    "nn3P67hqtZVE8942ipq7CYpnYb5+eYWeVzqSOSrWRbUSOmqWUtqQ2dqUy5iQ2HUupq6sYwvmrq"
    "pjBcbZKaMFxtkporXEpKZqxxz5NGbm58u7I1m0c/Nuy53NDfNz5d2RrNDzzbsudzRz80GV3I1m"
    "h55tz7Tmjn5oMrrjTfNBNufach55oMrrjTfNBM6+05wA=="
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
        enc = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        mux = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-muxers"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False
    has_aac = enc.returncode == 0 and any(
        line.split()[1] == "aac"
        for line in enc.stdout.splitlines()
        if len(line.split()) >= 2 and line.lstrip().startswith("A")
    )
    has_ipod = mux.returncode == 0 and any(
        line.split()[1] == "ipod"
        for line in mux.stdout.splitlines()
        if len(line.split()) >= 2 and "E" in line.split()[0]
    )
    return has_aac and has_ipod
