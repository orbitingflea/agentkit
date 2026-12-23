"""Unified session target dispatch, hook resolution, and provenance excerpt lookup."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import Any, NamedTuple, TypeAlias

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
            raw_run = raw.get("run_id")
            if raw_run is not None and not isinstance(raw_run, str):
                return None
            return T3SessionTarget(
                thread_id=raw["thread_id"], base_dir=base_dir, run_id=raw_run
            )
    except ConfigError:
        return None
    return None


def _is_t3_launch(event: Any) -> bool:
    return (
        isinstance(event, Mapping)
        and isinstance(launch := event.get("launch"), str)
        and launch in T3_MAIN_LAUNCHES
    )


def _parse_event_target(event: Any) -> tuple[SessionTarget | None, bool]:
    """Return `(target, invalid)` for one hook event payload."""
    if not isinstance(event, Mapping):
        return None, False
    if _is_t3_launch(event):
        if event.get("scheduled_fresh") is True:
            t3_tid = event.get("t3_thread_id")
            t3_run_id = event.get("t3_run_id")
            raw_base = event.get("t3_base_dir")
            if raw_base is not None and not isinstance(raw_base, str):
                return None, True
            if (
                isinstance(t3_tid, str)
                and t3_tid.strip()
                and isinstance(t3_run_id, str)
                and t3_run_id.strip()
            ):
                try:
                    return (
                        T3SessionTarget(
                            thread_id=t3_tid.strip(),
                            base_dir=raw_base,
                            run_id=t3_run_id.strip(),
                        ),
                        False,
                    )
                except ConfigError:
                    return None, True
            return None, True
        inbox_target = event.get("inbox_target")
        if isinstance(inbox_target, str) and inbox_target.strip().startswith(
            T3_TOKEN_PREFIX
        ):
            try:
                scope = resolve_subscription_scope(inbox_target.strip())
                if scope.kind == "t3" and scope.thread_id:
                    return (
                        T3SessionTarget(
                            thread_id=scope.thread_id, base_dir=scope.base_dir
                        ),
                        False,
                    )
            except ConfigError:
                return None, True
            return None, True
        t3_tid = event.get("t3_thread_id")
        if isinstance(t3_tid, str) and t3_tid.strip():
            try:
                return T3SessionTarget(thread_id=t3_tid.strip()), False
            except ConfigError:
                return None, True
        return None, True
    raw_transcript = event.get("transcript_path")
    if isinstance(raw_transcript, str) and raw_transcript.strip():
        try:
            return FileSessionTarget(path=raw_transcript), False
        except ConfigError:
            return None, True
    return None, False


def _hook_batch_targets(
    events: Sequence[Any],
    *,
    fallback_target: SessionTarget | None = None,
) -> Iterator[SessionTarget]:
    """Yield authoritative hook targets in priority order before checking availability."""
    fresh_mode = any(
        _is_t3_launch(ev) and ev.get("scheduled_fresh") is True for ev in events
    )
    t3_mode = any(_is_t3_launch(ev) for ev in events)
    latest_target, latest_invalid = (
        _parse_event_target(events[-1]) if events else (None, False)
    )
    if latest_invalid:
        return
    for candidate in chain(
        (latest_target, fallback_target),
        (_parse_event_target(ev)[0] for ev in reversed(events[:-1])),
    ):
        if (
            candidate is None
            or (t3_mode and candidate.kind != "t3")
            or (
                fresh_mode
                and not (
                    isinstance(candidate, T3SessionTarget)
                    and candidate.run_id is not None
                )
            )
        ):
            continue
        yield candidate


class HookBatch(NamedTuple):
    target: SessionTarget | None
    events: tuple[Mapping[str, Any], ...]
    requires_trace: bool


def prepare_hook_batch(events: tuple[Mapping[str, Any], ...]) -> HookBatch:
    """Select the session before it is live and leave T3 text to its finalized trace."""
    target = next(_hook_batch_targets(events), None)
    if isinstance(target, T3SessionTarget):
        metadata = tuple(
            {k: v for k, v in ev.items() if k != "prompt"} for ev in events
        )
        return HookBatch(target, metadata, requires_trace=True)
    return HookBatch(target, events, requires_trace=False)


def resolve_hook_batch_target(
    events: Sequence[Any], *, fallback_target: SessionTarget | None = None
) -> SessionTarget | None:
    """Resolve the first usable hook target without probing live T3 threads."""
    for candidate in _hook_batch_targets(events, fallback_target=fallback_target):
        if candidate.kind == "file" and candidate.check() != "live":
            continue
        return candidate
    return None


def resolve_hook_session_target(
    payload: Mapping[str, Any],
    *,
    fallback_target: SessionTarget | None = None,
) -> SessionTarget | None:
    """Resolve the single authoritative session target from a hook event payload."""
    return resolve_hook_batch_target((payload,), fallback_target=fallback_target)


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
            session_id=ref.session_id,
            transcript_roots=transcript_roots,
            archive_dir=archive_dir,
            archive_index=archive_index,
        )

    if ref.kind == "t3":
        assert ref.session_id is not None
        return _resolve_t3_source_excerpt(
            ref.session_id,
            run_id=ref.run_id,
            item_id=ref.item_id,
            pos_start=ref.pos_start,
            pos_end=ref.pos_end,
            base_dir=base_dir,
            archive_dir=archive_dir,
            archive_index=archive_index,
            timeout_seconds=timeout_seconds,
        )
    return ResolvedSessionExcerpt(found=False, reason="unsupported_session_source")
