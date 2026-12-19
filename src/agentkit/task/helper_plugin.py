"""Protocol-only background helper plugin for task-card housekeeping."""

from __future__ import annotations

import json
import math
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from importlib.resources import files
from typing import Any, NamedTuple

__all__ = ["PLUGIN", "handle", "preamble", "prompt"]

_DEFAULT_LANGUAGE = "the user's language"
_DEFAULT_COOLDOWN_S = 1800.0
_MAX_WAKE_AFTER_S = 604800.0
_MAX_ASSISTANT_MESSAGE_CHARS = 800
_ASSISTANT_MESSAGE_HEAD_CHARS = 395
_ASSISTANT_MESSAGE_TAIL_CHARS = 400
_ASSISTANT_MESSAGE_ELLIPSIS = "\n...\n"
_THREAD_KEY_TIMEOUT_S = 2.0

_TEXT: dict[str, Any] = tomllib.loads(
    (files(__package__ or "agentkit-task") / "helper_plugin.toml").read_text("utf-8")
)


class _Post(NamedTuple):
    text: str
    key: str = ""
    cooldown_s: float = 0.0
    wake_after_s: float | None = None


class _Plugin(NamedTuple):
    preamble: Callable[[Any], str]
    prompt: Callable[[Any], str | None]
    handle: Callable[[Any, Any], Sequence[_Post]]
    mcp_tools: tuple[str, ...] = ()


def _resolve_thread_key(options: Mapping[str, Any], thread_id: str) -> str:
    raw_cmd = options.get("thread_key_cmd")
    if (
        isinstance(raw_cmd, (str, bytes, bytearray))
        or not isinstance(raw_cmd, Sequence)
        or not raw_cmd
        or not all(isinstance(part, str) and part for part in raw_cmd)
    ):
        return ""
    if any("{thread_id}" in part for part in raw_cmd) and not thread_id:
        return ""
    resolved_cmd = [part.replace("{thread_id}", thread_id) for part in raw_cmd]
    try:
        proc = subprocess.run(
            resolved_cmd,
            capture_output=True,
            timeout=_THREAD_KEY_TIMEOUT_S,
            check=False,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    output = proc.stdout.decode("utf-8", errors="replace").strip()
    lines = output.splitlines()
    if not output or len(lines) != 1 or lines[0] != output:
        return ""
    return output


def _parse_nonneg_float(value: Any, *, max_value: float | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    if not math.isfinite(result) or result < 0.0:
        return None
    if max_value is not None and result > max_value:
        return None
    return result


def preamble(ctx: Any) -> str:
    raw_language = ctx.options.get("language")
    language = (
        raw_language.strip()
        if isinstance(raw_language, str) and raw_language.strip()
        else _DEFAULT_LANGUAGE
    )
    return str(_TEXT["duty"]).format(status_language=language)


def _clip_assistant_message(text: str) -> str:
    if not text.strip():
        return ""
    if len(text) <= _MAX_ASSISTANT_MESSAGE_CHARS:
        return text
    return (
        text[:_ASSISTANT_MESSAGE_HEAD_CHARS]
        + _ASSISTANT_MESSAGE_ELLIPSIS
        + text[-_ASSISTANT_MESSAGE_TAIL_CHARS:]
    )


def prompt(ctx: Any) -> str | None:
    events = ctx.events
    if not events:
        return None
    ev = events[-1]
    if ev.get("stop_hook_active"):
        return None
    cursor = ctx.cursor
    raw_delta = getattr(cursor, "delta", "") if cursor is not None else ""
    delta = raw_delta if isinstance(raw_delta, str) else ""
    last_msg = str(ev.get("last_assistant_message") or "")
    if not delta.strip() and not last_msg.strip():
        return None
    raw_thread_id = ev.get("t3_thread_id")
    t3_thread_id = raw_thread_id.strip() if isinstance(raw_thread_id, str) else ""
    thread_key = _resolve_thread_key(ctx.options, t3_thread_id)
    fields = {
        "session_id": ev.get("session_id") or "",
        "thread_key": thread_key,
        "t3_thread_id": t3_thread_id,
        "cwd": ev.get("cwd") or "",
        "recent_activity": delta.strip() or "(none)",
        "last_assistant_message": _clip_assistant_message(last_msg),
    }
    return str(_TEXT["turn"]).format(**fields)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"invalid JSON constant: {token}")


def handle(ctx: Any, record: Any) -> tuple[_Post, ...]:
    reply = getattr(record, "reply", None)
    if not isinstance(reply, str):
        return ()
    try:
        parsed = json.loads(reply.strip(), parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return ()
    if not isinstance(parsed, dict):
        return ()
    code = parsed.get("nudge")
    if not isinstance(code, str) or not code:
        return ()
    raw_nudges = ctx.options.get("nudges")
    custom_nudges = raw_nudges if isinstance(raw_nudges, Mapping) else {}
    text = custom_nudges[code] if code in custom_nudges else _TEXT["nudges"].get(code)
    if not isinstance(text, str) or not text:
        return ()
    raw_cooldown = _parse_nonneg_float(ctx.options.get("nudge_cooldown_s"))
    cooldown_s = _DEFAULT_COOLDOWN_S if raw_cooldown is None else raw_cooldown
    wake_after_s = _parse_nonneg_float(
        ctx.options.get("wake_after_s"), max_value=_MAX_WAKE_AFTER_S
    )
    return (_Post(text, code, cooldown_s, wake_after_s),)


PLUGIN = _Plugin(preamble, prompt, handle, tuple(_TEXT["tools"]))
