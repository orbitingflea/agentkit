"""Shared value objects and text/date formatting for unified session streams."""

from __future__ import annotations

import datetime
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias

from agentkit._source_hash import (
    excerpt_digest,
    format_file_source_locator,
    normalize_excerpt,
    sanitize_source_session_id,
)
from agentkit.agent._errors import ConfigError
from agentkit.agent._view_types import SessionEvent

if TYPE_CHECKING:
    from agentkit.agent._session_stream import SessionTarget

SessionTargetStatus: TypeAlias = Literal["live", "missing", "unreadable"]

DEFAULT_TAIL_MAX_ITEMS = 500
DEFAULT_TAIL_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES = 512_000

_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?\Z")


def _clean_nonempty(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ConfigError(f"{label} must be a non-empty string without NUL")
    return value.strip()


def _nonneg_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def parse_iso_epoch(raw: object) -> float | None:
    """Parse an ISO-8601/RFC-3339 timestamp string into UTC epoch seconds, or None."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    return dt.timestamp()


def extract_iso_date(raw: object) -> str | None:
    """Extract a validated YYYY-MM-DD date from an ISO string or Unix timestamp."""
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
        if key in obj and (day := extract_iso_date(obj[key])) is not None:
            return day
    return None


def extract_record_iso_date(raw_line: str) -> str | None:
    """Return a validated YYYY-MM-DD date from a raw JSONL transcript line."""
    try:
        obj = json.loads(raw_line.strip())
    except ValueError:
        return None
    if not isinstance(obj, Mapping):
        return None
    day = _find_iso_date(obj)
    if day is None and isinstance(payload := obj.get("payload"), Mapping):
        return _find_iso_date(payload)
    return day


def extract_latest_iso_date(text: str) -> str | None:
    """Return the newest valid YYYY-MM-DD date found in JSONL event timestamps."""
    dates = [
        day
        for raw_line in text.split("\n")
        if raw_line.strip() and (day := extract_record_iso_date(raw_line)) is not None
    ]
    return max(dates) if dates else None


@dataclass(frozen=True, slots=True)
class FileSessionCursor:
    """Incremental read cursor for a standalone local transcript file."""

    byte_offset: int = 0
    prefix_sha256: str = ""
    kind: ClassVar[Literal["file"]] = "file"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "file",
            "byte_offset": self.byte_offset,
            "prefix_sha256": self.prefix_sha256,
        }


@dataclass(frozen=True, slots=True)
class T3SessionCursor:
    """Incremental read cursor for a live T3 thread stream."""

    position: int = -1
    kind: ClassVar[Literal["t3"]] = "t3"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "t3", "position": self.position}


SessionCursor: TypeAlias = FileSessionCursor | T3SessionCursor


def parse_session_cursor(raw: Mapping[str, Any]) -> SessionCursor | None:
    """Deserialize a persisted file or T3 stream cursor."""
    kind = raw.get("kind")
    if kind == "file":
        sha = raw.get("prefix_sha256")
        return FileSessionCursor(
            byte_offset=_nonneg_int(raw.get("byte_offset"), 0),
            prefix_sha256=sha if isinstance(sha, str) else "",
        )
    if kind == "t3":
        pos_raw = raw.get("position")
        pos = (
            pos_raw
            if isinstance(pos_raw, int)
            and not isinstance(pos_raw, bool)
            and pos_raw >= -1
            else -1
        )
        return T3SessionCursor(position=pos)
    return None


@dataclass(frozen=True, slots=True)
class SessionStreamEvent:
    """One finalized readable event in a unified session stream snapshot."""

    seq: int
    text: str
    as_of: str | None
    cursor_after: SessionCursor
    item_id: str | None = None


@dataclass(frozen=True, slots=True)
class SessionStreamBatch:
    """Immutable snapshot of finalized readable events from a file or T3 session stream."""

    target: SessionTarget
    events: tuple[SessionStreamEvent, ...]
    through_seq: int
    unread_work_tokens: int
    has_pending: bool
    end_cursor: SessionCursor
    quiet_stamp: tuple[int, ...]
    source_id: str
    source_lines: Mapping[int, str]

    @property
    def has_unread(self) -> bool:
        return any(ev.seq > self.through_seq for ev in self.events)

    def source_excerpt(self, seq_start: int, seq_end: int) -> str | None:
        if seq_start < 1 or seq_end < seq_start or seq_end not in self.source_lines:
            return None
        parts = [
            text
            for seq in range(seq_start, seq_end + 1)
            if (text := self.source_lines.get(seq)) is not None
        ]
        return "\n".join(parts) if parts else None

    def source_locator(
        self,
        seq_start: int,
        seq_end: int,
        excerpt_text: str,
        *,
        session_id: str | None = None,
    ) -> str:
        """Mint a portable anchored locator (`session:`/`file:` or `t3:`) with `#sha:<12hex>`."""
        if self.target.kind == "file":
            try:
                return format_file_source_locator(
                    self.source_id,
                    seq_start,
                    seq_end,
                    excerpt_text,
                    session_id=session_id,
                )
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
        if sanitize_source_session_id(self.source_id) is None:
            raise ConfigError(
                f"invalid thread_id in source locator: {self.source_id!r}"
            )
        if seq_start < 1 or seq_end < seq_start:
            raise ConfigError(f"invalid position range: {seq_start}-{seq_end}")
        if not normalize_excerpt(excerpt_text):
            raise ConfigError("cannot mint source locator from empty excerpt")
        matched = [ev for ev in self.events if seq_start <= ev.seq <= seq_end]
        if (
            seq_start == seq_end
            and len(matched) == 1
            and sanitize_source_session_id(matched[0].item_id) is not None
        ):
            loc_part = f"item:{matched[0].item_id}"
        elif seq_start == seq_end:
            loc_part = f"pos:{seq_start - 1}"
        else:
            loc_part = f"pos:{seq_start - 1}-{seq_end - 1}"
        return f"t3:{self.source_id}#{loc_part}#sha:{excerpt_digest(excerpt_text)}"


@dataclass(frozen=True, slots=True)
class SessionStreamTail:
    """Bounded incremental slice of finalized trace events from a file or T3 stream."""

    target: SessionTarget
    events: tuple[SessionEvent, ...]
    end_cursor: SessionCursor
    work_tokens: int
    has_pending: bool
    has_more: bool
    continued: bool
    updated_at: float | None = None


@dataclass(frozen=True, slots=True)
class ResolvedSessionExcerpt:
    """Outcome of resolving one session event or range for provenance verification."""

    found: bool
    excerpt: str = ""
    resolved_path: str | None = None
    reason: str = ""
