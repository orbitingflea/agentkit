"""Shared finite-number validation helper."""

from __future__ import annotations

import math


def finite_number(value: object) -> float | None:
    """Return `float(value)` for a finite non-bool int or float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    return num if math.isfinite(num) else None
