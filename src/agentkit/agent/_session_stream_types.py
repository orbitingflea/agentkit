"""Shared value objects and text/date formatting for unified session streams."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias

from agentkit.agent._errors import ConfigError

if TYPE_CHECKING:
    from pathlib import Path

    from agentkit.agent._session_stream import SessionTarget
    from agentkit.agent._view_types import SessionEvent

SessionTargetStatus: TypeAlias = Literal["live", "missing", "unreadable"]
DEFAULT_TAIL_MAX_ITEMS = 500

_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?\Z")


def _clean_nonempty(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ConfigError(f"{label} must be a non-empty string without NUL")
    return value.strip()


def _resolve_t3_base_dir(base_dir: Path | str | None) -> str | None:
    if base_dir is not None:
        raw = os.fspath(base_dir)
        return _clean_nonempty(raw, "base_dir")
    for env_key in ("T3CODE_BASE_DIR", "T3CODE_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            if "\0" in val:
                raise ConfigError(f"{env_key} must not contain NUL")
            return val
    return None


def _nonneg_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def extract_iso_date(raw: object) -> str | None:
    """Extract a validated YYYY-MM-DD date from an ISO string or Unix timestamp."""
    import datetime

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
    import json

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


@dataclass(frozen=True, slots=True)
class FileSessionCursor:
    """Incremental read cursor for a standalone local transcript file."""

    byte_offset: int = 0
    prefix_sha256: str = ""
    inode: int = 0
    open_calls: tuple[str, ...] | None = field(default=None, compare=False)
    """The calls that wait for a result here, or None if they are not known."""
    kind: ClassVar[Literal["file"]] = "file"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": "file",
            "byte_offset": self.byte_offset,
            "prefix_sha256": self.prefix_sha256,
            "inode": self.inode,
        }
        if self.open_calls is not None:
            out["open_calls"] = list(self.open_calls)
        return out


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
        calls = raw.get("open_calls")
        is_known = isinstance(calls, list) and all(isinstance(c, str) for c in calls)
        return FileSessionCursor(
            byte_offset=_nonneg_int(raw.get("byte_offset"), 0),
            prefix_sha256=sha if isinstance(sha, str) else "",
            inode=_nonneg_int(raw.get("inode")),
            open_calls=tuple(calls) if is_known else None,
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
    event: SessionEvent | None = None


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
        from agentkit._source_hash import (
            excerpt_digest,
            format_file_source_locator,
            normalize_excerpt,
            sanitize_source_session_id,
        )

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
            head_id = self.source_id
        else:
            loc_part = (
                f"pos:{seq_start - 1}"
                if seq_start == seq_end
                else f"pos:{seq_start - 1}-{seq_end - 1}"
            )
            if self.target.run_id is not None:
                if sanitize_source_session_id(self.target.run_id) is None:
                    raise ConfigError(
                        f"invalid run_id in source locator: {self.target.run_id!r}"
                    )
                head_id = f"{self.source_id}@{self.target.run_id}"
            else:
                head_id = self.source_id
        return f"t3:{head_id}#{loc_part}#sha:{excerpt_digest(excerpt_text)}"


@dataclass(frozen=True, slots=True)
class SessionStreamTail:
    """Bounded forward snapshot of finalized trace events from a file or T3 session."""

    target: SessionTarget
    events: tuple[SessionEvent, ...]
    end_cursor: SessionCursor
    continued: bool
    has_pending: bool
    has_more: bool
    omitted: int
    work_tokens: int
    quiet_stamp: tuple[int, ...]
    start_seq: int = 0
    end_seq: int = 0
    file_size: int = 0
    modified_at: float = 0.0

    @property
    def file_path(self) -> str | None:
        return self.target.path if self.target.kind == "file" else None

    @property
    def pending_event(self) -> bool:
        return self.has_pending and self.target.kind == "t3"


@dataclass(frozen=True, slots=True)
class ResolvedSessionExcerpt:
    """Outcome of resolving one session event or range for provenance verification."""

    found: bool
    excerpt: str = ""
    resolved_path: str | None = None
    reason: str = ""
