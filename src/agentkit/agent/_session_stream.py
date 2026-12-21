"""Unified session target dispatch, hook resolution, and provenance excerpt lookup."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

from agentkit._source_hash import SourceRef
from agentkit.agent._errors import ConfigError
from agentkit.agent._session_stream_file import (
    FileSessionTarget,
    _resolve_file_source_excerpt,
)
from agentkit.agent._session_stream_t3 import (
    T3SessionTarget,
    _resolve_t3_source_excerpt,
)
from agentkit.agent._session_stream_types import ResolvedSessionExcerpt
from agentkit.agent._sub_restore import T3_MAIN_LAUNCHES
from agentkit.agent._sub_scope import T3_TOKEN_PREFIX, resolve_subscription_scope
from agentkit.agent._view import DEFAULT_T3_TIMEOUT_SECONDS

SessionTarget: TypeAlias = FileSessionTarget | T3SessionTarget


def parse_session_target(raw: Mapping[str, Any]) -> SessionTarget | None:
    """Deserialize a persisted file or T3 session target."""
    kind = raw.get("kind")
    try:
        if kind == "file" and isinstance(raw.get("path"), str):
            return FileSessionTarget(path=raw["path"])
        if kind == "t3" and isinstance(raw.get("thread_id"), str):
            raw_base = raw.get("base_dir")
            base_dir = raw_base if isinstance(raw_base, str) else None
            return T3SessionTarget(thread_id=raw["thread_id"], base_dir=base_dir)
    except ConfigError:
        return None
    return None


def _parse_t3_target(payload: Mapping[str, Any]) -> T3SessionTarget | None:
    inbox_target = payload.get("inbox_target")
    if isinstance(inbox_target, str) and inbox_target.strip().startswith(
        T3_TOKEN_PREFIX
    ):
        scope = resolve_subscription_scope(inbox_target.strip())
        if scope.kind == "t3" and scope.thread_id:
            return T3SessionTarget(thread_id=scope.thread_id, base_dir=scope.base_dir)
    t3_tid = payload.get("t3_thread_id")
    if isinstance(t3_tid, str) and t3_tid.strip():
        return T3SessionTarget(thread_id=t3_tid.strip())
    return None


def _parse_file_target(payload: Mapping[str, Any]) -> FileSessionTarget | None:
    raw_transcript = payload.get("transcript_path")
    if isinstance(raw_transcript, str) and raw_transcript.strip():
        return FileSessionTarget.from_input(raw_transcript.strip())
    return None


def resolve_hook_session_target(
    payload: Mapping[str, Any],
    *,
    fallback_target: SessionTarget | None = None,
) -> SessionTarget | None:
    """Resolve the single authoritative session target from a hook event payload."""
    return resolve_hook_batch_target((payload,), fallback_target=fallback_target)


def resolve_hook_batch_target(
    events: Sequence[Mapping[str, Any]],
    *,
    fallback_target: SessionTarget | None = None,
) -> SessionTarget | None:
    """Resolve the single authoritative session target across a batch of hook events."""
    if not events:
        return fallback_target
    t3_events = [
        ev
        for ev in events
        if isinstance(launch := ev.get("launch"), str) and launch in T3_MAIN_LAUNCHES
    ]
    if t3_events:
        candidates: Sequence[Mapping[str, Any]] = t3_events
        parser = _parse_t3_target
        fallback = (
            fallback_target
            if fallback_target is not None and fallback_target.kind == "t3"
            else None
        )
    else:
        candidates = events
        parser = _parse_file_target
        fallback = fallback_target
    for idx, ev in enumerate(reversed(candidates)):
        try:
            target = parser(ev)
        except ConfigError:
            return None
        if target is not None:
            return target
        if idx == 0 and fallback is not None:
            return fallback
    return None


def resolve_session_source_excerpt(
    ref: SourceRef,
    *,
    transcript_roots: Sequence[Path] = (),
    base_dir: Path | str | None = None,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
    timeout_seconds: float = DEFAULT_T3_TIMEOUT_SECONDS,
) -> ResolvedSessionExcerpt:
    """Resolve one parsed file (`session:`/`file:`) or T3 (`t3:`) session locator."""
    if ref.kind in {"session", "file"}:
        assert (
            ref.file_hash8 is not None
            and ref.line_start is not None
            and ref.line_end is not None
        )
        return _resolve_file_source_excerpt(
            ref.file_hash8,
            ref.line_start,
            ref.line_end,
            transcript_roots=transcript_roots,
        )

    if ref.kind == "t3":
        assert ref.session_id is not None
        return _resolve_t3_source_excerpt(
            ref.session_id,
            item_id=ref.item_id,
            pos_start=ref.pos_start,
            pos_end=ref.pos_end,
            base_dir=base_dir,
            archive_dir=archive_dir,
            archive_index=archive_index,
            timeout_seconds=timeout_seconds,
        )
    return ResolvedSessionExcerpt(found=False, reason="unsupported_session_source")
