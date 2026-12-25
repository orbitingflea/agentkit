"""Test sounds as 16-bit mono PCM."""

from __future__ import annotations

import array
import math


def tone(seconds: float, *, amp: int = 6000, rate: int = 16_000) -> bytes:
    """Return a 440 Hz tone that the segmenter takes for speech."""
    step = 2.0 * math.pi * 440.0 / rate
    samples = (int(amp * math.sin(step * idx)) for idx in range(round(seconds * rate)))
    return array.array("h", samples).tobytes()


def silence(seconds: float, *, rate: int = 16_000) -> bytes:
    return bytes(2 * round(seconds * rate))
