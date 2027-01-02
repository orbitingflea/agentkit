"""Logical-session runner models, parsing, selection, merging, and rendering."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from agentkit.agent._errors import SessionViewError
from agentkit.agent._session_stream_types import _clean_nonempty
from agentkit.agent._view_archive_config import UUID_RE
from agentkit.agent._view_archive_t3 import T3_ARCHIVE_FORMAT

_ROLE_ORDER: Mapping[str, int] = {"primary": 0, "fast": 1, "worker": 2}
_T3_PREFIX = "orchestration_v2_projection_"
_PROVIDER_MAP: Mapping[str, str] = {
    "claude": "claude",
    "claudeagent": "claude",
    "codex": "codex",
    "antigravity": "antigravity",
    "agy": "antigravity",
}


def normalize_provider(raw: object) -> str | None:
    """Map T3 driver or provider names onto canonical archive provider labels."""
    if not isinstance(raw, str):
        return None
    return _PROVIDER_MAP.get(raw.strip().lower())


def clean_id(value: object) -> str | None:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or "\0" in value
    ):
        return None
    return value


def _default_runner_name(role: str, runner_id: str, raw_name: object) -> str:
    if role == "primary":
        return "main"
    if role == "fast":
        return "voice"
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip().lower()
    return runner_id


def _optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _optional_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def parse_json_dict(raw: object) -> Mapping[str, Any]:
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, Mapping) else {}


@dataclass(frozen=True, slots=True)
class PhysicalSessionRef:
    """One confirmed native provider session backing a T3 thread or runner."""

    provider: str
    session_id: str
    first_run_ordinal: int | None = None
    last_run_ordinal: int | None = None
    status: str | None = None
    updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "session_id": self.session_id,
        }
        if self.first_run_ordinal is not None:
            out["first_run_ordinal"] = self.first_run_ordinal
        if self.last_run_ordinal is not None:
            out["last_run_ordinal"] = self.last_run_ordinal
        if self.status is not None:
            out["status"] = self.status
        if self.updated_at is not None:
            out["updated_at"] = self.updated_at
        return out


@dataclass(frozen=True, slots=True)
class LogicalRunnerInfo:
    """One runner inside a logical T3 session."""

    thread_id: str
    runner_id: str
    name: str
    role: str
    physical_thread_id: str
    status: str
    receives_user_messages: bool = True
    can_manage_runners: bool = False
    task: str | None = None
    native_sessions: tuple[PhysicalSessionRef, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "thread_id": self.thread_id,
            "runner_id": self.runner_id,
            "name": self.name,
            "role": self.role,
            "physical_thread_id": self.physical_thread_id,
            "status": self.status,
            "receives_user_messages": self.receives_user_messages,
            "can_manage_runners": self.can_manage_runners,
            "native_sessions": [ref.to_dict() for ref in self.native_sessions],
        }
        if self.task is not None:
            out["task"] = self.task
        return out


@dataclass(frozen=True, slots=True)
class LogicalSessionInfo:
    """Logical session metadata listing its runners and confirmed native sessions."""

    thread_id: str
    runners: tuple[LogicalRunnerInfo, ...]
    native_sessions: tuple[PhysicalSessionRef, ...]
    source: Literal["sqlite", "archive", "store", "t3"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "source": self.source,
            "runners": [runner.to_dict() for runner in self.runners],
            "native_sessions": [ref.to_dict() for ref in self.native_sessions],
        }


def _pick_ordinal(a: int | None, b: int | None, fn: Any) -> int | None:
    if a is None:
        return b
    return a if b is None else fn(a, b)


def _build_runner(
    *,
    thread_id: str,
    runner_id: str,
    role: str,
    physical_thread_id: str,
    status: str,
    raw_name: object,
    raw_receives: object,
    raw_manage: object,
    raw_task: object,
    native_sessions: tuple[PhysicalSessionRef, ...],
) -> LogicalRunnerInfo:
    receives = (
        True
        if role != "worker"
        else bool(raw_receives)
        if raw_receives is not None
        else False
    )
    can_manage = (
        True
        if role == "primary"
        else bool(raw_manage)
        if raw_manage is not None
        else False
    )
    return LogicalRunnerInfo(
        thread_id=thread_id,
        runner_id=runner_id,
        name=_default_runner_name(role, runner_id, raw_name),
        role=role,
        physical_thread_id=physical_thread_id,
        status=status,
        receives_user_messages=receives,
        can_manage_runners=can_manage,
        task=_optional_str(raw_task),
        native_sessions=native_sessions,
    )


def dedup_native_sessions(
    refs: Sequence[PhysicalSessionRef],
) -> tuple[PhysicalSessionRef, ...]:
    merged: dict[tuple[str, str], PhysicalSessionRef] = {}
    for ref in refs:
        key = (ref.provider, ref.session_id)
        prev = merged.get(key)
        if prev is None:
            merged[key] = ref
            continue
        merged[key] = PhysicalSessionRef(
            provider=ref.provider,
            session_id=ref.session_id,
            first_run_ordinal=_pick_ordinal(
                prev.first_run_ordinal, ref.first_run_ordinal, min
            ),
            last_run_ordinal=_pick_ordinal(
                prev.last_run_ordinal, ref.last_run_ordinal, max
            ),
            status=prev.status or ref.status,
            updated_at=max(prev.updated_at or "", ref.updated_at or "") or None,
        )
    ordered = sorted(
        merged.values(),
        key=lambda ref: (
            ref.first_run_ordinal if ref.first_run_ordinal is not None else 10**9,
            ref.updated_at or "",
            ref.provider,
            ref.session_id,
        ),
    )
    return tuple(ordered)


def sort_runners(runners: Sequence[LogicalRunnerInfo]) -> tuple[LogicalRunnerInfo, ...]:
    return tuple(
        sorted(
            runners,
            key=lambda r: (_ROLE_ORDER.get(r.role, 3), r.name, r.runner_id),
        )
    )


def union_native_sessions(
    runners: Sequence[LogicalRunnerInfo],
    extra: Sequence[PhysicalSessionRef] = (),
) -> tuple[PhysicalSessionRef, ...]:
    collected = list(extra)
    for runner in runners:
        collected.extend(runner.native_sessions)
    return dedup_native_sessions(collected)


def parse_session_view_native_sessions(raw: object) -> tuple[PhysicalSessionRef, ...]:
    """Validate and decode `sessionViewV1.nativeSessions` references."""
    if not isinstance(raw, list):
        raise SessionViewError("t3 returned invalid nativeSessions")
    refs: list[PhysicalSessionRef] = []
    for ref in raw:
        if not isinstance(ref, Mapping):
            raise SessionViewError("t3 returned an invalid native session")
        provider, uid = ref.get("provider"), ref.get("sessionId")
        if provider not in ("claude", "codex", "antigravity") or clean_id(uid) is None:
            raise SessionViewError("t3 returned an invalid native session")
        assert isinstance(uid, str)
        refs.append(PhysicalSessionRef(provider=provider, session_id=uid))
    return dedup_native_sessions(refs)


def parse_session_view_runners(
    thread_id: str, metadata: Mapping[str, Any]
) -> tuple[LogicalRunnerInfo, ...]:
    """Parse optional `sessionViewV1.runners` entries from a T3 view payload."""
    if "runners" not in metadata:
        return ()
    raw_runners = metadata["runners"]
    if not isinstance(raw_runners, list):
        raise SessionViewError("t3 returned invalid runners metadata")
    runners: list[LogicalRunnerInfo] = []
    for entry in raw_runners:
        if not isinstance(entry, Mapping):
            raise SessionViewError("t3 returned an invalid runner entry")
        runner_id = clean_id(entry.get("runnerId"))
        role = clean_id(entry.get("role"))
        physical_id = clean_id(entry.get("physicalThreadId"))
        status = clean_id(entry.get("status")) or "active"
        if runner_id is None or role is None or physical_id is None:
            raise SessionViewError("t3 returned an invalid runner entry")
        native_refs = (
            parse_session_view_native_sessions(entry["nativeSessions"])
            if "nativeSessions" in entry
            else ()
        )
        receives = entry.get("receivesUserMessages")
        can_manage = entry.get("canManageRunners")
        runners.append(
            _build_runner(
                thread_id=thread_id,
                runner_id=runner_id,
                role=role,
                physical_thread_id=physical_id,
                status=status,
                raw_name=entry.get("name"),
                raw_receives=receives if isinstance(receives, bool) else None,
                raw_manage=can_manage if isinstance(can_manage, bool) else None,
                raw_task=entry.get("task"),
                native_sessions=native_refs,
            )
        )
    return sort_runners(runners)


def extract_native_from_rows(
    provider_rows: Sequence[Mapping[str, Any]],
    attempt_rows: Sequence[Mapping[str, Any]],
    *,
    thread_id: str | None = None,
    subagent_rows: Sequence[Mapping[str, Any]] = (),
) -> tuple[PhysicalSessionRef, ...]:
    drivers: dict[str, str] = {}
    refs: list[PhysicalSessionRef] = []
    for row in provider_rows:
        if thread_id is not None and row.get("thread_id") != thread_id:
            continue
        pt_id = _optional_str(row.get("provider_thread_id"))
        raw_driver = _optional_str(row.get("driver")) or _optional_str(
            row.get("provider")
        )
        payload = parse_json_dict(row.get("payload_json"))
        if raw_driver is None:
            raw_driver = _optional_str(payload.get("driver"))
        if pt_id is not None and raw_driver is not None:
            drivers[pt_id] = raw_driver
        native_ref = payload.get("nativeThreadRef")
        if isinstance(native_ref, Mapping):
            ref_driver = _optional_str(native_ref.get("driver"))
            strength = native_ref.get("strength")
            native_id = clean_id(native_ref.get("nativeId"))
            provider = normalize_provider(ref_driver or raw_driver)
            if (
                strength == "strong"
                and native_id is not None
                and provider is not None
                and (
                    raw_driver is None or ref_driver is None or ref_driver == raw_driver
                )
            ):
                refs.append(
                    PhysicalSessionRef(
                        provider=provider,
                        session_id=native_id,
                        first_run_ordinal=_optional_int(row.get("first_run_ordinal")),
                        last_run_ordinal=_optional_int(row.get("last_run_ordinal")),
                        status=_optional_str(row.get("status")),
                        updated_at=_optional_str(row.get("updated_at")),
                    )
                )
    for row in attempt_rows:
        if thread_id is not None and row.get("thread_id") != thread_id:
            continue
        payload = parse_json_dict(row.get("payload_json"))
        native_id = clean_id(payload.get("nativeThreadId"))
        if native_id is None:
            continue
        pt_id = _optional_str(row.get("provider_thread_id"))
        raw_driver = (
            drivers.get(pt_id) if pt_id is not None else None
        ) or _optional_str(row.get("provider"))
        provider = normalize_provider(raw_driver)
        if provider is not None:
            refs.append(
                PhysicalSessionRef(
                    provider=provider,
                    session_id=native_id,
                    status=_optional_str(row.get("status")),
                    updated_at=_optional_str(payload.get("completedAt"))
                    or _optional_str(payload.get("startedAt")),
                )
            )
    for row in subagent_rows:
        if thread_id is not None and row.get("child_thread_id") != thread_id:
            continue
        payload = parse_json_dict(row.get("payload_json"))
        if (
            thread_id is not None
            and payload.get("childThreadId") is not None
            and payload.get("childThreadId") != thread_id
        ):
            continue
        if payload.get("driver") != "claudeAgent":
            continue
        native_ref = payload.get("nativeTaskRef")
        if (
            isinstance(native_ref, Mapping)
            and native_ref.get("driver") == "claudeAgent"
            and native_ref.get("strength") == "strong"
        ):
            native_id = clean_id(native_ref.get("nativeId"))
            if native_id is not None:
                refs.append(PhysicalSessionRef(provider="claude", session_id=native_id))
    return dedup_native_sessions(refs)


def runner_from_row(
    row: Mapping[str, Any],
    *,
    logical_thread_id: str,
    native_sessions: tuple[PhysicalSessionRef, ...],
) -> LogicalRunnerInfo | None:
    runner_id = clean_id(row.get("runner_id"))
    role = clean_id(row.get("role"))
    physical_id = clean_id(row.get("physical_thread_id"))
    if runner_id is None or role is None or physical_id is None:
        return None
    return _build_runner(
        thread_id=logical_thread_id,
        runner_id=runner_id,
        role=role,
        physical_thread_id=physical_id,
        status=clean_id(row.get("status")) or "active",
        raw_name=row.get("name"),
        raw_receives=row.get("receives_user_messages"),
        raw_manage=row.get("can_manage_runners"),
        raw_task=row.get("task"),
        native_sessions=native_sessions,
    )


def implicit_primary_runner(
    thread_id: str, native_sessions: tuple[PhysicalSessionRef, ...]
) -> LogicalRunnerInfo:
    return LogicalRunnerInfo(
        thread_id=thread_id,
        runner_id="primary",
        name="main",
        role="primary",
        physical_thread_id=thread_id,
        status="active",
        receives_user_messages=True,
        can_manage_runners=True,
        task=None,
        native_sessions=native_sessions,
    )


def info_from_session_view_v1(
    thread_id: str,
    metadata: Mapping[str, Any],
    *,
    source: Literal["t3", "store"] = "t3",
) -> LogicalSessionInfo | None:
    runners = parse_session_view_runners(thread_id, metadata)
    native = (
        parse_session_view_native_sessions(metadata["nativeSessions"])
        if "nativeSessions" in metadata
        else ()
    )
    if not runners and not native:
        return None
    if not runners:
        runners = (implicit_primary_runner(thread_id, native),)
    return LogicalSessionInfo(
        thread_id=thread_id,
        runners=runners,
        native_sessions=union_native_sessions(runners, native),
        source=source,
    )


def extract_t3thread1_logical_session(
    data: Mapping[str, Any],
    *,
    source: Literal["archive", "store"],
) -> LogicalSessionInfo | None:
    """Extract logical session runners and native sessions from a validated `t3thread1` payload."""
    if data.get("format") != T3_ARCHIVE_FORMAT:
        return None
    thread_id = clean_id(data.get("thread_id"))
    tables = data.get("tables")
    if thread_id is None or not isinstance(tables, Mapping):
        return None
    provider_rows = tables.get(f"{_T3_PREFIX}provider_threads")
    attempt_rows = tables.get(f"{_T3_PREFIX}run_attempts")
    subagent_rows = tables.get(f"{_T3_PREFIX}subagents")
    primary_native = extract_native_from_rows(
        provider_rows if isinstance(provider_rows, list) else (),
        attempt_rows if isinstance(attempt_rows, list) else (),
        thread_id=thread_id,
        subagent_rows=subagent_rows if isinstance(subagent_rows, list) else (),
    )
    raw_runners = tables.get("fork_logical_session_runners")
    if not isinstance(raw_runners, list) or not raw_runners:
        primary = implicit_primary_runner(thread_id, primary_native)
        return LogicalSessionInfo(
            thread_id=thread_id,
            runners=(primary,),
            native_sessions=primary_native,
            source=source,
        )
    runners: list[LogicalRunnerInfo] = []
    for row in raw_runners:
        if not isinstance(row, Mapping) or row.get("thread_id") != thread_id:
            continue
        phys = clean_id(row.get("physical_thread_id"))
        if phys is None:
            continue
        native = primary_native if phys == thread_id else ()
        info = runner_from_row(row, logical_thread_id=thread_id, native_sessions=native)
        if info is not None:
            runners.append(info)
    if not any(r.role == "primary" for r in runners):
        runners.append(implicit_primary_runner(thread_id, primary_native))
    ordered = sort_runners(runners)
    return LogicalSessionInfo(
        thread_id=thread_id,
        runners=ordered,
        native_sessions=union_native_sessions(ordered, primary_native),
        source=source,
    )


def select_runner(info: LogicalSessionInfo, runner_ref: str) -> LogicalRunnerInfo:
    """Resolve one runner by name, runner_id, or physical_thread_id."""
    wanted = _clean_nonempty(runner_ref, "runner")
    exact = [
        r
        for r in info.runners
        if r.runner_id == wanted or r.physical_thread_id == wanted
    ]
    if len(exact) == 1:
        return exact[0]
    lowered = wanted.lower()
    by_name = [r for r in info.runners if r.name.lower() == lowered]
    if len(by_name) == 1:
        return by_name[0]
    available = [
        {
            "name": r.name,
            "runner_id": r.runner_id,
            "physical_thread_id": r.physical_thread_id,
        }
        for r in info.runners
    ]
    raise SessionViewError(
        {
            "thread_id": info.thread_id,
            "runner": wanted,
            "available_runners": available,
        }
    )


def select_native_session(
    refs: Sequence[PhysicalSessionRef],
    native_session_ref: str,
    *,
    thread_id: str,
) -> PhysicalSessionRef:
    """Resolve one native physical session by session_id or `provider:session_id`."""
    wanted = _clean_nonempty(native_session_ref, "native_session")
    wanted_provider: str | None = None
    wanted_id = wanted
    if ":" in wanted:
        prefix, rest = wanted.split(":", 1)
        provider = normalize_provider(prefix)
        if provider is not None and rest:
            wanted_provider = provider
            wanted_id = rest
    is_uuid = bool(UUID_RE.fullmatch(wanted_id))
    matches = [
        ref
        for ref in refs
        if (wanted_provider is None or ref.provider == wanted_provider)
        and (
            ref.session_id.lower() == wanted_id.lower()
            if is_uuid
            else ref.session_id == wanted_id
        )
    ]
    if len(matches) == 1:
        return matches[0]
    raise SessionViewError(
        {
            "thread_id": thread_id,
            "native_session": wanted,
            "available_native_sessions": [
                {"provider": r.provider, "session_id": r.session_id} for r in refs
            ],
        }
    )
