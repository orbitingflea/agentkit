"""Transport-only inbox delivery with wake validation and clipped error diagnostics."""

from __future__ import annotations

import logging
import math
import os
import subprocess
from pathlib import Path
from typing import Any

from agentkit.helper import Config, HookEvent, Post
from agentkit.helper._fs import safe_repr

MAX_WAKE_AFTER_S = 7 * 24 * 60 * 60
_LEGACY_INBOX = [
    "node",
    str(Path.home() / ".agentkit/hooks-runner/cli.mjs"),
    "inbox",
    "post",
]
INBOX = list(_LEGACY_INBOX)


def _default_inbox_cmd() -> list[str]:
    if INBOX != _LEGACY_INBOX:
        return INBOX
    native = Path.home() / ".agentkit/hooks-runner/agentkit-hooks-runner"
    if native.is_file() and os.access(native, os.X_OK):
        return [str(native), "inbox", "post"]
    return INBOX


def inbox_target(ev: HookEvent) -> str:
    raw = ev.get("inbox_target")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return ev["session_id"]


def _valid_wake_after_s(raw: Any) -> int | float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(val) and 0.0 <= val <= MAX_WAKE_AFTER_S):
        return None
    return raw if isinstance(raw, int) else val + 0.0


def valid_cooldown_s(raw: Any, key: str, log: logging.Logger) -> float:
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        try:
            val = float(raw)
        except OverflowError:
            val = math.nan
        if math.isfinite(val) and val >= 0.0:
            return val
    log.warning(
        "invalid cooldown_s %s for %s; falling back to 0.0", safe_repr(raw), key
    )
    return 0.0


def _clip(text: str | bytes | None) -> str:
    if text is None:
        return ""
    s = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
    return s.strip()[:500]


def send(post: Post, target: str, conf: Config, *, key: str = "") -> None:
    """Deliver one post via inbox_cmd; pure transport with no state writes."""
    log = logging.getLogger(__name__)
    label = key or post.key
    wake: list[str] = []
    if post.wake_after_s is not None:
        if (wake_s := _valid_wake_after_s(post.wake_after_s)) is not None:
            wake = ["--wake-after-seconds", str(wake_s)]
        else:
            log.warning(
                "ignoring invalid wake_after_s=%s for %s",
                safe_repr(post.wake_after_s),
                label,
            )
    sep = ["--"] if target.startswith("-") else []
    inbox_cmd = conf["inbox_cmd"] if "inbox_cmd" in conf else _default_inbox_cmd()
    cmd = [*inbox_cmd, *wake, *sep, target, "-"]
    try:
        subprocess.run(
            cmd,
            input=post.text,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=15,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = (
            f"rc={exc.returncode}"
            if isinstance(exc, subprocess.CalledProcessError)
            else f"timeout={exc.timeout}s"
        )
        log.error(
            "inbox_cmd failed for %s (%s): stderr=%r stdout=%r",
            label,
            detail,
            _clip(exc.stderr),
            _clip(exc.stdout),
        )
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        log.error("inbox_cmd failed for %s: %s", label, exc)
        raise
