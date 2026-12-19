"""Hook event dispatch and stdio execution for the `agentkit` hook adapter."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import ConfigError, HostPaths, StoreLayout
from agentkit.memory._bookmarks import record_transcript_trigger
from agentkit.memory._config import load_host_paths
from agentkit.memory._hook_policy import (
    _blocked_write_reason,
    is_organizer_payload,
    safe_realpath,
)
from agentkit.memory._session_lifecycle import (
    check_read_freshness,
    format_read_freshness,
    replay_session,
)
from agentkit.memory._session_state import (
    _log_event_safe,
    default_state_dir,
    load_session_context,
)
from agentkit.memory._spawn import _resolve_extractor_policy, _try_spawn_drainer
from agentkit.memory._store import has_initialized_pool

__all__ = [
    "handle_agentkit_hook_payload",
    "is_organizer_payload",
    "run_agentkit_hook_stdio",
]

_LIFECYCLE_EVENTS = frozenset({"PromptSubmit", "PostCompact", "Stop"})


def _log_stop_skip(state_dir: Path | None, session: object, detail: str) -> None:
    _log_event_safe(
        state_dir, event="hook_stop", status="skipped", session=session, detail=detail
    )


def _write_target(
    payload: Mapping[str, Any],
) -> tuple[Sequence[str], object] | None:
    tool_class = payload.get("tool_class")
    if tool_class not in {"edit", "shell"}:
        return None
    if tool_class == "shell":
        return (), payload.get("command")
    files = payload.get("files")
    if not isinstance(files, list):
        return (), None
    return [
        fp
        for item in files
        if isinstance(item, Mapping) and isinstance(fp := item.get("file_path"), str)
    ], None


def _stop_eligible(payload: Mapping[str, Any], host_paths: HostPaths) -> bool:
    launch = payload.get("launch")
    return (
        host_paths.nudge_on_stop
        and payload.get("stop_hook_active") is not True
        and isinstance(launch, str)
        and launch in host_paths.launches
    )


def _record_hook_trigger(
    event: str,
    session: str,
    transcript: Path | None,
    host_paths: HostPaths,
    host_config: Path | None,
    spawn: bool,
) -> bool:
    ctx = load_session_context(session, state_dir=host_paths.state_dir)
    resolved = next(
        (t for t in (transcript, ctx.transcript) if t is not None and t.is_file()),
        None,
    )
    if resolved is None:
        return False

    if not has_initialized_pool(host_paths.layout):
        return False

    now = time.time()
    reason = (
        "post compact"
        if event == "PostCompact"
        else ("session stop" if event == "Stop" else "")
    )
    key = record_transcript_trigger(
        host_paths.state_dir,
        host_paths.layout,
        resolved,
        session=session,
        host_config=host_config,
        reason=reason,
        stop_at=None if event == "PostCompact" else now,
        force_extract=event == "PostCompact",
        now=now,
    )
    if spawn and event in ("PostCompact", "Stop"):
        _, _, profile = _resolve_extractor_policy(host_config)
        _try_spawn_drainer(
            key,
            host_paths.state_dir,
            profile=profile,
            host_config=host_config,
            now=now,
        )
    return True


def _dispatch(
    payload: Mapping[str, Any],
    host_paths: HostPaths,
    host_config: Path | None,
    spawn_on_stop: bool,
) -> dict[str, Any] | None:
    event = payload.get("event")
    session = payload.get("session_id")
    if event == "PreTool":
        target = _write_target(payload)
        reason = (
            None
            if target is None
            else _blocked_write_reason(*target, payload.get("cwd"), session, host_paths)
        )
        return {"decision": "block", "reason": reason} if reason is not None else None

    if (
        event not in _LIFECYCLE_EVENTS
        or not isinstance(session, str)
        or not session.strip()
        or (event == "Stop" and not _stop_eligible(payload, host_paths))
        or is_organizer_payload(payload)
    ):
        return None

    layout = host_paths.layout
    if not layout.is_configured:
        if event == "Stop":
            _log_stop_skip(host_paths.state_dir, session, "unconfigured_store")
        return None

    raw_transcript = payload.get("transcript_path")
    transcript = (
        safe_realpath(raw_transcript)
        if isinstance(raw_transcript, str) and raw_transcript.strip()
        else None
    )

    if event != "Stop":
        if event == "PostCompact":
            plan = replay_session(
                layout.synced,
                layout.local,
                session=session,
                state_dir=host_paths.state_dir,
                transcript=transcript,
                host_config=host_config,
            )
            rendered = plan.text
        else:
            freshness = check_read_freshness(
                layout.synced,
                layout.local,
                session=session,
                state_dir=host_paths.state_dir,
                transcript=transcript,
                host_config=host_config,
            )
            rendered = format_read_freshness(freshness, host_config=host_config)

        if isinstance(event, str) and _stop_eligible(payload, host_paths):
            try:
                _record_hook_trigger(
                    event,
                    session,
                    transcript,
                    host_paths,
                    host_config,
                    spawn_on_stop,
                )
            except Exception as exc:  # noqa: BLE001
                _log_event_safe(
                    host_paths.state_dir,
                    event="hook_error",
                    status="error",
                    session=session,
                    detail=f"agentkit/{event} trigger: {exc}",
                )
        return {"context": rendered} if rendered else None

    triggered = _record_hook_trigger(
        "Stop", session, transcript, host_paths, host_config, spawn_on_stop
    )
    if not triggered:
        _log_stop_skip(host_paths.state_dir, session, "missing_transcript")
    return None


def handle_agentkit_hook_payload(
    payload: Mapping[str, Any],
    host_paths: HostPaths,
    *,
    host_config: Path | None = None,
    spawn_on_stop: bool = True,
) -> dict[str, Any] | None:
    """Process one decoded `agentkit` HookEvent fail-safely, returning a HookReply or None."""
    try:
        return _dispatch(
            payload,
            host_paths,
            host_config,
            spawn_on_stop,
        )
    except Exception as exc:  # noqa: BLE001
        _log_event_safe(
            host_paths.state_dir,
            event="hook_error",
            status="error",
            session=payload.get("session_id"),
            detail=f"agentkit/{payload.get('event')}: {exc}",
        )
        return None


def run_agentkit_hook_stdio(
    *,
    host_config: Path | None = None,
    spawn_on_stop: bool = True,
) -> int:
    """Read one `agentkit` HookEvent JSON from stdin, write HookReply JSON or empty, exit 0."""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            return 0
        try:
            host_paths = load_host_paths(host_config)
        except ConfigError:
            default_paths = HostPaths(
                layout=StoreLayout(), state_dir=default_state_dir()
            )
            if (
                payload.get("event") == "Stop"
                and _stop_eligible(payload, default_paths)
                and not is_organizer_payload(payload)
            ):
                _log_stop_skip(
                    None, payload.get("session_id"), "missing_or_invalid_config"
                )
            return 0
        reply = handle_agentkit_hook_payload(
            payload,
            host_paths,
            host_config=host_config,
            spawn_on_stop=spawn_on_stop,
        )
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        _log_event_safe(
            None,
            event="hook_error",
            status="error",
            detail=f"agentkit: {exc}",
        )
    return 0
