"""T3 Code voice message and Tree Chat voice card text rendering."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

SILENT_MESSAGE_PREFIX = "message:silent:"
TREE_VOICE_MESSAGE_PREFIX = f"{SILENT_MESSAGE_PREFIX}tree-chat:"

_VOICE_BOOTSTRAP = (
    "[User attached one or more files without additional text. "
    "Respond using the conversation context and the attached files.]"
)
_VOICE_LINK_RE = re.compile(
    r"!?\[[^\[\]\n]{0,512}\]\(t3-context://v1/file/([a-zA-Z0-9_-]{1,128})\)"
)
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")


def _is_closing_fence(line: str, fence: str) -> bool:
    trimmed = line.lstrip(" ")
    body = trimmed.rstrip(" \t\r\n")
    return (
        len(line) - len(trimmed) <= 3
        and len(body) >= len(fence)
        and set(body) == {fence[0]}
    )


def _fenced_lines(lines: list[str]) -> set[int]:
    fenced: set[int] = set()
    fence: str | None = None
    start = 0
    for idx, line in enumerate(lines):
        if fence is None:
            fm = _FENCE_RE.match(line)
            if fm and not (fm.group(1)[0] == "`" and "`" in line[fm.end() :]):
                fence, start = fm.group(1), idx
        elif _is_closing_fence(line, fence):
            fenced.update(range(start, idx + 1))
            fence = None
    return fenced


def _voice_piece(entry: Mapping[str, Any] | None) -> str:
    if not isinstance(entry, Mapping):
        return "[Voice message: transcription pending]"
    status = entry.get("status")
    if status == "completed" and isinstance(entry.get("transcript"), str):
        return entry["transcript"]
    if status == "failed":
        return "[Voice message: transcription failed]"
    return "[Voice message: transcription pending]"


def _is_voice_bootstrap(text: str) -> bool:
    return re.sub(r"(?i)^Ultrathink:\s*", "", text) == _VOICE_BOOTSTRAP


def strip_t3_voice_placeholders(text: str) -> str:
    """Strip inline T3 file-context links and attachment bootstrap outside code fences."""
    trimmed = text.strip()
    if not trimmed or _is_voice_bootstrap(trimmed):
        return ""
    if "t3-context://v1/file/" not in trimmed:
        return trimmed
    lines = trimmed.splitlines(keepends=True)
    fenced = _fenced_lines(lines)
    return "".join(
        line if idx in fenced else _VOICE_LINK_RE.sub("", line)
        for idx, line in enumerate(lines)
    ).strip()


def render_t3_voice_text(text: str, payload: Mapping[str, Any]) -> str:
    """Replace inline T3 voice links in place with completed or status text."""
    vt = payload.get("voiceTranscripts")
    if not isinstance(vt, Mapping) or not vt:
        return text
    raw = text[: -len(_VOICE_BOOTSTRAP)].rstrip() if _is_voice_bootstrap(text) else text
    ctx = payload.get("context")
    records = ctx.get("records") if isinstance(ctx, Mapping) else None
    by_ctx = {
        r["contextId"]: r["attachmentId"]
        for r in (records if isinstance(records, list) else ())
        if isinstance(r, Mapping)
        and r.get("kind") == "file"
        and isinstance(r.get("contextId"), str)
        and isinstance(r.get("attachmentId"), str)
        and r["attachmentId"] in vt
    }
    out: list[str] = []
    emitted: set[str] = set()

    def _append_voice(att_id: str) -> None:
        entry = vt.get(att_id)
        if att_id in emitted or not isinstance(entry, Mapping):
            return
        emitted.add(att_id)
        piece = _voice_piece(entry)
        if not piece:
            return
        if out and out[-1] and not out[-1][-1].isspace():
            out.append("\n\n")
        out.append(piece)

    lines = raw.splitlines(keepends=True)
    fenced = _fenced_lines(lines)
    for idx, line in enumerate(lines):
        if idx in fenced:
            out.append(line)
            continue
        cursor = 0
        for m in _VOICE_LINK_RE.finditer(line):
            att_id = by_ctx.get(m.group(1))
            if att_id is None:
                continue
            if m.start() > cursor:
                out.append(line[cursor : m.start()])
            _append_voice(att_id)
            cursor = m.end()
        if cursor < len(line):
            out.append(line[cursor:])
    atts = payload.get("attachments")
    order = [
        a["id"]
        for a in (atts if isinstance(atts, list) else ())
        if isinstance(a, Mapping) and isinstance(a.get("id"), str) and a["id"] in vt
    ]
    for att_id in (*order, *vt):
        _append_voice(att_id)
    return "".join(out)


def render_t3_tree_voice_text(text: str, entry: Mapping[str, Any] | None) -> str:
    """Combine optional Tree Chat caption text with one voice transcript entry."""
    typed = text.strip()
    voice = _voice_piece(entry).strip()
    if not typed:
        return voice
    if not voice:
        return typed
    return f"{typed}\n\n{voice}"
