"""Unified session target dispatch, hook resolution, and provenance excerpt lookup."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

from agentkit._source_hash import SourceRef, header_hash8_bytes, slice_bytes_lines
from agentkit.agent._errors import ConfigError, SessionViewError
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
from agentkit.agent._view import DEFAULT_T3_TIMEOUT_SECONDS, read_archive_match_bytes
from agentkit.agent._view_archive import (
    resolve_archive_config,
    resolve_archived_for_session_id,
)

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


def resolve_hook_session_target(
    payload: Mapping[str, Any],
    *,
    fallback_target: SessionTarget | None = None,
) -> SessionTarget | None:
    """Resolve the single authoritative session target from a hook event payload."""
    if payload.get("launch") in T3_MAIN_LAUNCHES:
        inbox_target = payload.get("inbox_target")
        if isinstance(inbox_target, str) and inbox_target.strip().startswith(
            T3_TOKEN_PREFIX
        ):
            try:
                scope = resolve_subscription_scope(inbox_target.strip())
            except ConfigError:
                return None
            if scope.kind == "t3" and scope.thread_id:
                return T3SessionTarget(
                    thread_id=scope.thread_id, base_dir=scope.base_dir
                )
        t3_tid = payload.get("t3_thread_id")
        if isinstance(t3_tid, str) and t3_tid.strip():
            return T3SessionTarget(thread_id=t3_tid.strip())
        return None
    raw_transcript = payload.get("transcript_path")
    if isinstance(raw_transcript, str) and raw_transcript.strip():
        try:
            target = FileSessionTarget.from_input(raw_transcript.strip())
        except ConfigError:
            target = None
        if target is not None and target.check() == "live":
            return target
    if fallback_target is not None and fallback_target.check() == "live":
        return fallback_target
    return None


def _resolve_archived_session_excerpt(
    session_id: str,
    file_hash8: str,
    line_start: int,
    line_end: int,
    *,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
) -> ResolvedSessionExcerpt:
    try:
        cfg = resolve_archive_config(
            archive_dir=archive_dir, archive_index=archive_index
        )
        match = resolve_archived_for_session_id(session_id, cfg)
        if match is None:
            return ResolvedSessionExcerpt(found=False, reason="source_not_found")
        data = read_archive_match_bytes(match)
    except (ConfigError, SessionViewError):
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")

    if header_hash8_bytes(data) != file_hash8:
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    sliced = slice_bytes_lines(data, line_start, line_end)
    if sliced is None:
        return ResolvedSessionExcerpt(found=False, reason="line_range_out_of_bounds")
    return ResolvedSessionExcerpt(
        found=True, excerpt=sliced, resolved_path=f"archive:{match.path}"
    )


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
        live = _resolve_file_source_excerpt(
            ref.file_hash8,
            ref.line_start,
            ref.line_end,
            transcript_roots=transcript_roots,
        )
        if live.found or live.reason != "source_not_found" or not ref.session_id:
            return live
        return _resolve_archived_session_excerpt(
            ref.session_id,
            ref.file_hash8,
            ref.line_start,
            ref.line_end,
            archive_dir=archive_dir,
            archive_index=archive_index,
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
