"""Transcript source loading, CJK-aware token sizing, and readable event rendering."""

from __future__ import annotations

import contextlib
import datetime
import importlib
import json
import os
import re
import stat
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory._source import header_hash8_bytes

_SKIP_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "progress",
        "heartbeat",
        "usage",
        "system_metrics",
        "file-history-snapshot",
        "token_count",
        "rate_limits",
        "session_meta",
        "turn_context",
    }
)
_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?\Z")
TRUNCATION_MARKER = "\n[... truncated ...]\n"


@dataclass(frozen=True, slots=True)
class RenderedEvent:
    """One readable transcript event anchored to its 1-based raw line number."""

    line: int
    text: str
    as_of: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptSource:
    """Loaded raw transcript lines and bytes from a single live file read."""

    orig_path: str
    file_hash8: str
    raw_lines: tuple[str, ...]
    raw_bytes: bytes
    stamp: tuple[int, ...] = ()
    start: int = 0

    @classmethod
    def from_bytes(
        cls, path: Path, raw: bytes, stamp: tuple[int, ...], start: int
    ) -> TranscriptSource:
        complete = raw[: raw.rfind(b"\n") + 1]
        lines = tuple(complete.decode("utf-8", errors="replace").split("\n")[:-1])
        return cls(str(path), header_hash8_bytes(raw), lines, complete, stamp, start)

    @property
    def complete(self) -> bool:
        return self.start + len(self.raw_bytes) == self.stamp[2]

    def raw_line(self, line_no: int) -> str | None:
        if 1 <= line_no <= len(self.raw_lines):
            return self.raw_lines[line_no - 1]
        return None

    def slice_raw(self, line_start: int, line_end: int) -> str | None:
        if line_start < 1 or line_end > len(self.raw_lines) or line_end < line_start:
            return None
        return "\n".join(self.raw_lines[line_start - 1 : line_end])


def estimate_tokens(text: str) -> int:
    """Deterministic CJK-aware token estimate over readable rendered text."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, (ascii_chars + 3) // 4 + non_ascii)


def slice_head_by_tokens(text: str, token_budget: int) -> str:
    """Return the longest prefix of `text` fitting within `token_budget` tokens."""
    if not text or token_budget <= 0:
        return ""
    if estimate_tokens(text) <= token_budget:
        return text
    hi = min(len(text), token_budget * 4)
    if estimate_tokens(text[:hi]) <= token_budget:
        return text[:hi]
    lo = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= token_budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def slice_tail_by_tokens(text: str, token_budget: int) -> str:
    """Return the longest suffix of `text` fitting within `token_budget` tokens."""
    if not text or token_budget <= 0:
        return ""
    if estimate_tokens(text) <= token_budget:
        return text
    lo = max(0, len(text) - token_budget * 4)
    if estimate_tokens(text[lo:]) <= token_budget:
        return text[lo:]
    hi = len(text) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if estimate_tokens(text[mid:]) <= token_budget:
            hi = mid
        else:
            lo = mid + 1
    return text[hi:]


def visible_text_parts(text: str, token_budget: int) -> tuple[str, ...]:
    """Return the visible source fragments, reserving space for the display marker."""
    budget = max(1, token_budget)
    if estimate_tokens(text) <= budget:
        return (text,)
    marker_tokens = estimate_tokens(TRUNCATION_MARKER)
    if budget <= marker_tokens + 2:
        return (slice_head_by_tokens(text, budget),)
    rem = budget - marker_tokens
    head_budget = rem // 2
    tail_budget = rem - head_budget
    head = slice_head_by_tokens(text, head_budget)
    tail = slice_tail_by_tokens(text, tail_budget)
    return head, tail


def _extract_iso_date(raw: object) -> str | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        ts = float(raw)
        if ts > 1e12:
            ts /= 1000.0
        if 946_684_800.0 <= ts <= 4_102_444_800.0:
            return datetime.datetime.fromtimestamp(ts, tz=datetime.UTC).strftime(
                "%Y-%m-%d"
            )
        return None
    if not isinstance(raw, str):
        return None
    match = _ISO_DATE_PREFIX_RE.match(raw.strip())
    if match is None:
        return None
    day = match.group(1)
    try:
        datetime.date.fromisoformat(day)
    except ValueError:
        return None
    return day


def _find_iso_date(obj: Mapping[str, Any]) -> str | None:
    for key in ("ts", "timestamp", "created_at", "time", "at"):
        if key in obj and (day := _extract_iso_date(obj[key])) is not None:
            return day
    return None


def _event_iso_date(obj: Mapping[str, Any]) -> str | None:
    day = _find_iso_date(obj)
    if day is None and isinstance(payload := obj.get("payload"), Mapping):
        return _find_iso_date(payload)
    return day


def extract_latest_iso_date(text: str) -> str | None:
    """Return the newest valid `YYYY-MM-DD` date found in JSONL event timestamps."""
    dates: list[str] = []
    for raw_line in text.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(obj, Mapping) and (day := _event_iso_date(obj)) is not None:
            dates.append(day)
    return max(dates) if dates else None


def _flatten_content(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                kind = str(item.get("type", ""))
                if kind == "tool_use":
                    inp = item.get("input")
                    snip = (
                        json.dumps(inp, ensure_ascii=False) if inp is not None else ""
                    )
                    parts.append(f"[tool_use:{item.get('name', 'tool')}] {snip}")
                elif kind == "tool_result":
                    inner = _flatten_content(item.get("content"))
                    if inner:
                        parts.append(f"[tool_result] {inner}")
                elif isinstance(txt := item.get("text") or item.get("content"), str):
                    parts.append(txt)
        return "\n".join(p for p in parts if p.strip())
    if isinstance(val, Mapping):
        for key in ("content", "text", "output", "command", "prompt", "reply"):
            if key in val and (rendered := _flatten_content(val[key])).strip():
                return rendered
    return ""


def _parse_nested_payload(
    line_no: int,
    obj: Mapping[str, Any],
    payload: Mapping[str, Any],
    as_of: str | None,
) -> RenderedEvent | None:
    p_kind = str(payload.get("type") or payload.get("kind") or "").strip().lower()
    if p_kind in _SKIP_EVENT_TYPES:
        return None
    eff_date = as_of
    if p_kind == "function_call":
        name = str(payload.get("name") or "tool")
        args = payload.get("arguments")
        arg_str = (
            args
            if isinstance(args, str)
            else (json.dumps(args, ensure_ascii=False) if args is not None else "")
        )
        return RenderedEvent(
            line=line_no,
            text=f"tool_use: [tool_use:{name}] {arg_str}".strip(),
            as_of=eff_date,
        )
    if p_kind == "function_call_output":
        out_str = _flatten_content(payload.get("output")).strip()
        if not out_str:
            return None
        return RenderedEvent(
            line=line_no, text=f"tool_result: [tool_result] {out_str}", as_of=eff_date
        )
    role = str(
        payload.get("role")
        or payload.get("type")
        or obj.get("role")
        or obj.get("type")
        or ""
    ).strip()
    body = ""
    for key in (
        "message",
        "content",
        "text",
        "output",
        "prompt",
        "reply",
        "command",
        "summary",
    ):
        if key in payload and (body := _flatten_content(payload[key])).strip():
            break
    if not body.strip():
        return None
    return RenderedEvent(
        line=line_no,
        text=f"{role}: {body.strip()}" if role else body.strip(),
        as_of=eff_date,
    )


def _record(raw: str) -> dict[str, Any]:
    try:
        obj = json.loads(raw.strip())
    except ValueError:
        return {"text": raw.strip()}
    return obj if isinstance(obj, dict) else {}


def _parse_json_event(line_no: int, raw: str) -> RenderedEvent | None:
    return _render_record(line_no, _record(raw))


def _render_record(line_no: int, obj: Mapping[str, Any]) -> RenderedEvent | None:
    if str(obj.get("type") or obj.get("kind") or "").lower() in _SKIP_EVENT_TYPES:
        return None
    as_of = _event_iso_date(obj)
    if isinstance(payload := obj.get("payload"), Mapping):
        nested = _parse_nested_payload(line_no, obj, payload, as_of)
        if nested is not None:
            return nested
        p_kind = str(payload.get("type") or payload.get("kind") or "").strip().lower()
        if p_kind in _SKIP_EVENT_TYPES:
            return None
    role = str(obj.get("role") or obj.get("type") or obj.get("kind") or "").strip()
    body = ""
    if isinstance(msg := obj.get("message"), Mapping):
        if not role and isinstance(msg.get("role"), str):
            role = msg["role"]
        body = _flatten_content(msg.get("content") or msg.get("text"))
    if not body:
        for key in (
            "text",
            "content",
            "output",
            "prompt",
            "reply",
            "command",
            "summary",
        ):
            if key in obj and (body := _flatten_content(obj[key])).strip():
                break
    if not body.strip():
        return None
    return RenderedEvent(
        line=line_no,
        text=f"{role}: {body.strip()}" if role else body.strip(),
        as_of=as_of,
    )


def _render_agentkit_events(
    source: TranscriptSource, raw_events: Sequence[Any]
) -> list[RenderedEvent]:
    out: list[RenderedEvent] = []
    for ev in raw_events:
        line_no = getattr(ev, "line", None)
        if (
            not isinstance(line_no, int)
            or line_no < 1
            or line_no > len(source.raw_lines)
        ):
            continue
        kind = str(getattr(ev, "kind", "") or "")
        parts: list[str] = []
        text = getattr(ev, "text", "")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
        tool_name = getattr(ev, "tool_name", None)
        if isinstance(tool_name, str) and tool_name.strip():
            args = getattr(ev, "args", None)
            arg_str = (
                args
                if isinstance(args, str)
                else (json.dumps(args, ensure_ascii=False) if args is not None else "")
            )
            parts.append(f"[tool:{tool_name}] {arg_str}".strip())
        output = getattr(ev, "output", None)
        if isinstance(output, str) and output.strip():
            parts.append(f"[output] {output.strip()}")
        if not parts:
            continue
        rendered = f"{kind}: " + " ".join(parts) if kind else " ".join(parts)
        as_of = _extract_iso_date(getattr(ev, "ts", None))
        out.append(RenderedEvent(line=line_no, text=rendered, as_of=as_of))
    return out


def unextracted_readable_tokens(
    events: Sequence[RenderedEvent],
    through_line: int,
) -> int:
    """Count newly added readable tokens strictly after `through_line`."""
    return sum(estimate_tokens(ev.text) for ev in events if ev.line > through_line)


def _decode_transcript(
    source: TranscriptSource,
) -> tuple[Any, Sequence[Any], Sequence[Any]] | None:
    """Use the optional provider decoder when it recognizes this transcript."""
    with contextlib.suppress(Exception):
        runtime = importlib.import_module("agentkit.agent")
        decoded = runtime.decode_transcript_bytes(
            source.raw_bytes, path=Path(source.orig_path) if source.orig_path else None
        )
        if decoded:
            return runtime, decoded, runtime.filter_session_events(decoded, "trace")
    return None


def transcript_view(
    source: TranscriptSource, through_line: int
) -> tuple[tuple[RenderedEvent, ...], int]:
    """Use the actual readable window to gate the unfiltered work estimate."""
    view = _decode_transcript(source)
    runtime, events, trace = view or (None, (), ())
    covered = {ev.line for ev in events}
    extra: list[RenderedEvent] = []
    for line, raw in enumerate(source.raw_lines, 1):
        if line in covered:
            continue
        obj = _record(raw)
        if events and obj.get("role") not in ("user", "assistant"):
            continue
        if parsed := _render_record(line, obj):
            extra.append(parsed)
    if not events:
        return tuple(extra), unextracted_readable_tokens(extra, through_line)
    rendered = _render_agentkit_events(source, trace)
    readable = tuple(sorted((*rendered, *extra), key=lambda ev: ev.line))
    if not any(ev.line > through_line for ev in readable):
        return readable, 0
    unread = [ev for ev in events if ev.line > through_line and ev.kind != "control"]
    estimate = getattr(agentkit, "estimate_event_work_tokens", None)
    work = unextracted_readable_tokens(extra, through_line)
    if estimate is None:
        work += sum(
            estimate_tokens(e.text) for e in _render_agentkit_events(source, unread)
        )
    else:
        work += sum(map(estimate, unread))
    return readable, work


def transcript_stamp(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def transcript_sources(path: Path, after_byte: int = 0) -> Generator[TranscriptSource]:
    """Yield a requested suffix, then the full input from the same stable file."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return
            stamp = transcript_stamp(st)
            end = st.st_size
            raw = b""
            starts = (after_byte, 0) if 0 < after_byte < end else (0,)
            for start in starts:
                offset = max(0, start - 1)
                f.seek(offset)
                raw = f.read(end - offset) + raw
                end = offset
                if (
                    len(raw) != st.st_size - offset
                    or transcript_stamp(os.fstat(fd)) != stamp
                ):
                    return
                if start and not raw.startswith(b"\n"):
                    continue
                yield TranscriptSource.from_bytes(
                    path, raw[start - offset :], stamp, start
                )
    except OSError:
        return
