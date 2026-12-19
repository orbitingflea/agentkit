"""Immutable subscription state schema, JSON parsing, and ReadTracker filters."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from agentkit.agent._errors import ConfigError, SubscriptionError
from agentkit.agent._sub_scope import filter_paths, validate_allow_name

SUBSCRIPTIONS_SCHEMA_VERSION: Final[int] = 1


@dataclass(frozen=True, slots=True)
class ReadTracker:
    """Pending unread-entry tracking and transcript read-window cursor for one scope."""

    pending: tuple[str, ...]
    nudges: int = 0
    transcript_path: str | None = None
    transcript_offset: int | None = 0
    grace: bool = True
    session_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pending": list(self.pending),
            "nudges": self.nudges,
            "transcript_path": self.transcript_path,
            "transcript_offset": self.transcript_offset,
            "grace": self.grace,
            "session_id": self.session_id,
        }


@dataclass(frozen=True, slots=True)
class SubscriptionState:
    """Persisted subscription entries and metadata for one canonical scope."""

    version: int
    entries: tuple[str, ...]
    last_session_id: str | None = None
    updated_at: str | None = None
    allowlist: tuple[tuple[str, str], ...] | None = None
    read_tracker: ReadTracker | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "entries": list(self.entries),
            "last_session_id": self.last_session_id,
            "updated_at": self.updated_at,
        }
        if self.allowlist is not None:
            payload["allowlist"] = dict(self.allowlist)
        if self.read_tracker is not None:
            payload["read_tracker"] = self.read_tracker.to_dict()
        return payload


def _parse_allowlist(path: Path, raw: object) -> tuple[tuple[str, str], ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SubscriptionError(f"corrupt subscription state {path}: invalid allowlist")
    items: list[tuple[str, str]] = []
    for k, v in raw.items():
        try:
            name = validate_allow_name(k)
        except ConfigError as exc:
            raise SubscriptionError(
                f"corrupt subscription state {path}: invalid allowlist"
            ) from exc
        if not isinstance(v, str) or not v or "\0" in v:
            raise SubscriptionError(
                f"corrupt subscription state {path}: invalid allowlist"
            )
        items.append((name, v))
    return tuple(sorted(items))


def _parse_read_tracker(path: Path, raw: object) -> ReadTracker | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SubscriptionError(
            f"corrupt subscription state {path}: invalid read_tracker"
        )
    pending = raw.get("pending")
    nudges = raw.get("nudges", 0)
    tp = raw.get("transcript_path")
    offset = raw.get("transcript_offset", 0)
    grace = raw.get("grace", False)
    sid = raw.get("session_id")
    if (
        not isinstance(pending, list)
        or any(not isinstance(x, str) or not x or "\0" in x for x in pending)
        or isinstance(nudges, bool)
        or not isinstance(nudges, int)
        or nudges < 0
        or (tp is not None and (not isinstance(tp, str) or not tp or "\0" in tp))
        or (
            offset is not None
            and (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0)
        )
        or not isinstance(grace, bool)
        or (sid is not None and (not isinstance(sid, str) or not sid or "\0" in sid))
    ):
        raise SubscriptionError(
            f"corrupt subscription state {path}: invalid read_tracker"
        )
    return ReadTracker(tuple(pending), nudges, tp, offset, grace, sid)


def parse_state(path: Path, raw: bytes) -> SubscriptionState:
    """Parse and validate a v1 SubscriptionState JSON payload."""
    try:
        data = json.loads(raw.decode())
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise SubscriptionError(f"corrupt subscription state {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SubscriptionError(f"corrupt subscription state {path}: expected object")
    ver, entries = data.get("version"), data.get("entries")
    last_sid, updated = data.get("last_session_id"), data.get("updated_at")
    if (
        isinstance(ver, bool)
        or ver != SUBSCRIPTIONS_SCHEMA_VERSION
        or not isinstance(entries, list)
        or any(not isinstance(x, str) or not x or "\0" in x for x in entries)
        or (last_sid is not None and not isinstance(last_sid, str))
        or (updated is not None and not isinstance(updated, str))
    ):
        raise SubscriptionError(f"corrupt subscription state {path}: invalid schema")
    return SubscriptionState(
        SUBSCRIPTIONS_SCHEMA_VERSION,
        tuple(entries),
        last_sid,
        updated,
        allowlist=_parse_allowlist(path, data.get("allowlist")),
        read_tracker=_parse_read_tracker(path, data.get("read_tracker")),
    )


def filter_tracker(
    tracker: ReadTracker | None, reference: Sequence[str], *, keep: bool
) -> ReadTracker | None:
    """Filter ReadTracker.pending by membership in reference, returning None when empty."""
    if tracker is None:
        return None
    kept = filter_paths(tracker.pending, reference, keep=keep)
    if not kept:
        return None
    if kept == tracker.pending:
        return tracker
    return ReadTracker(
        kept,
        tracker.nudges,
        tracker.transcript_path,
        tracker.transcript_offset,
        tracker.grace,
        tracker.session_id,
    )
