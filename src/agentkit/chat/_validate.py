"""Shared argument and value validators for agentkit chat boundaries."""

from __future__ import annotations

import math
import threading
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal, cast

ThreadStatus = Literal["open", "done"]

__all__ = [
    "check_positive_int",
    "check_positive_ints",
    "check_seconds",
    "check_status",
    "check_str",
    "command",
    "is_valid_segment",
    "opt_bool",
    "opt_int",
    "opt_str",
    "positive_int",
    "require_str",
    "seconds",
    "segment",
]


def check_str(value: object, field: str) -> str:
    """Ensure `value` is a `str` (may be empty)."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    return value


def require_str(value: object, field: str, *, non_empty: bool = True) -> str:
    """Ensure `value` is a `str`, and non-empty when `non_empty=True`."""
    text = check_str(value, field)
    if non_empty and not text:
        raise ValueError(f"{field} must be non-empty")
    return text


def check_status(status: object) -> ThreadStatus:
    """Ensure `status` is `'open'` or `'done'`."""
    if status not in ("open", "done"):
        raise ValueError(f"Invalid status: {status!r}")
    return cast(ThreadStatus, status)


def is_valid_segment(value: object) -> bool:
    """Return whether `value` is a single safe path segment without separators or NUL."""
    return (
        isinstance(value, str)
        and bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and "\x00" not in value
    )


def segment(value: object, name: str) -> str:
    """Ensure `value` is a valid single path segment string."""
    text = check_str(value, name)
    if not is_valid_segment(text):
        raise ValueError(f"Invalid {name}: {text!r}")
    return text


def seconds(
    value: object,
    name: str,
    *,
    allow_zero: bool = False,
    max_value: float = threading.TIMEOUT_MAX,
) -> float:
    """Ensure `value` is a finite real duration within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number: {value!r}")
    too_small = value < 0 if allow_zero else value <= 0
    if (
        (isinstance(value, float) and not math.isfinite(value))
        or too_small
        or value > max_value
    ):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(
            f"{name} must be finite, {bound}, and <= {max_value}: {value!r}"
        )
    return float(value)


def check_seconds(value: object, name: str, *, allow_zero: bool = False) -> float:
    """Validate a finite duration, raising `ValueError` on any bad type or value."""
    try:
        return seconds(value, name, allow_zero=allow_zero)
    except (TypeError, ValueError):
        if allow_zero:
            raise ValueError(f"{name} must be a finite number >= 0") from None
        raise ValueError(f"{name} must be a finite positive number") from None


def positive_int(value: object, name: str, *, max_value: int | None = None) -> int:
    """Ensure `value` is a positive non-bool `int` (optionally capped at `max_value`)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int: {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0: {value!r}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}: {value!r}")
    return value


def check_positive_int(value: object, field: str) -> int:
    """Validate a positive non-bool `int`, raising `ValueError` on any bad input."""
    try:
        return positive_int(value, field)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a positive integer") from None


def check_positive_ints(
    values: object, field: str, *, allow_empty: bool = False
) -> frozenset[int]:
    """Validate a collection of positive non-bool `int`s as a `frozenset`."""
    qual = "" if allow_empty else "non-empty "
    ok = isinstance(values, Collection) and not isinstance(
        values, (str, bytes, Mapping)
    )
    if (
        not ok
        or (not values and not allow_empty)
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in values)
    ):
        raise ValueError(f"{field} must be a {qual}collection of positive integers")
    return frozenset(values)


def command(value: object, name: str = "command") -> tuple[str, ...]:
    """Ensure `value` is a non-empty sequence of non-empty strings without NUL."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a non-empty sequence of non-empty strings")
    if not value or not all(
        isinstance(part, str) and part and "\x00" not in part for part in value
    ):
        raise ValueError(
            f"{name} must be a non-empty sequence of non-empty strings without NUL"
        )
    return tuple(value)


def opt_int(value: object) -> int | None:
    """Return `value` if it is a non-bool `int`, else `None`."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def opt_str(args: Mapping[str, Any], field: str) -> str | None:
    """Return `args[field]` as `str` when present and non-None, else `None`."""
    value = args.get(field)
    return None if value is None else check_str(value, field)


def opt_bool(args: Mapping[str, Any], field: str, *, default: bool = False) -> bool:
    """Return `args[field]` as `bool` (defaulting to `default` when absent)."""
    value = args.get(field, default)
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a boolean")
    return value
