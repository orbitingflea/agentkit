"""Unified session target dispatch, hook resolution, and provenance excerpt lookup."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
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
from agentkit.agent._session_stream_types import (
    ResolvedSessionExcerpt,
    _clean_nonempty,
)
from agentkit.agent._sub_restore import T3_MAIN_LAUNCHES
from agentkit.agent._sub_scope import resolve_subscription_scope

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


def _is_unset(value: object) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def _event_target(event: Any) -> SessionTarget | None:
    """Return the session that a hook event names, or raise `ConfigError` when the name is not valid."""
    if not isinstance(event, Mapping):
        return None
    if not _is_t3_launch(event):
        path = event.get("transcript_path")
        if _is_unset(path):
            return None
        return FileSessionTarget.from_input(_clean_nonempty(path, "transcript_path"))
    if event.get("scheduled_fresh") is True:
        base_dir = event.get("t3_base_dir")
        if base_dir is not None and not isinstance(base_dir, str):
            raise ConfigError("t3_base_dir must be a string")
        run_id = _clean_nonempty(event.get("t3_run_id"), "t3_run_id")
        thread_id = _clean_nonempty(event.get("t3_thread_id"), "t3_thread_id")
        return T3SessionTarget(thread_id, base_dir=base_dir, run_id=run_id)
    inbox = event.get("inbox_target")
    if _is_unset(inbox):
        return T3SessionTarget(
            _clean_nonempty(event.get("t3_thread_id"), "t3_thread_id")
        )
    scope = resolve_subscription_scope(_clean_nonempty(inbox, "inbox_target"))
    if scope.kind != "t3" or scope.thread_id is None:
        raise ConfigError("inbox_target of a T3 launch must name a T3 thread")
    return T3SessionTarget(scope.thread_id, base_dir=scope.base_dir)


def _hook_batch_targets(
    events: Sequence[Any],
    *,
    fallback_target: SessionTarget | None = None,
) -> Iterator[SessionTarget]:
    """Yield authoritative hook targets in priority order before checking availability."""
    is_t3 = any(map(_is_t3_launch, events))
    is_fresh = any(
        _is_t3_launch(ev) and ev.get("scheduled_fresh") is True for ev in events
    )
    *earlier, latest = events or (None,)
    try:
        candidates = [_event_target(latest), fallback_target]
    except ConfigError:
        return
    for event in reversed(earlier):
        with suppress(ConfigError):
            candidates.append(_event_target(event))
    for candidate in candidates:
        if candidate is None or is_t3 and candidate.kind != "t3":
            continue
        if is_fresh and (candidate.kind != "t3" or candidate.run_id is None):
            continue
        yield candidate


class HookBatch(NamedTuple):
    target: SessionTarget | None
    events: tuple[Mapping[str, Any], ...]
    requires_trace: bool


def prepare_hook_batch(events: tuple[Mapping[str, Any], ...]) -> HookBatch:
    """Select the session before it is live and leave T3 text to its finalized trace."""
    target = next(_hook_batch_targets(events), None)
    is_t3 = isinstance(target, T3SessionTarget)
    if is_t3 or any(map(_is_t3_launch, events)):
        events = tuple({k: v for k, v in ev.items() if k != "prompt"} for ev in events)
    return HookBatch(target, events, requires_trace=is_t3)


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
        )
    return ResolvedSessionExcerpt(found=False, reason="unsupported_session_source")
