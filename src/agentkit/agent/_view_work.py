"""Estimate work on decoded session events before projecting them for display."""

from __future__ import annotations

import json

from agentkit.agent._view_types import SessionEvent, _plain_json

__all__ = ["estimate_event_work_tokens"]


def _size(body: str) -> int:
    ascii_chars = len(body) if body.isascii() else len(body.encode("ascii", "ignore"))
    return (ascii_chars + 3) // 4 + (len(body) - ascii_chars)


def estimate_event_work_tokens(event: SessionEvent) -> int:
    """Count structured calls, results with distinct diagnostics, and message text."""
    if event.kind == "control":
        return 0
    text = event.text.strip()
    output = (event.output or "").strip()
    if event.kind == "tool_call":
        args = event.args or ""
        if not isinstance(args, str):
            args = json.dumps(
                _plain_json(args), ensure_ascii=False, separators=(",", ":")
            )
        return _size(event.tool_name or "") + _size(args) + _size(output)
    return _size(output) + (0 if text in output else _size(text))
