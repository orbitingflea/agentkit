"""Logical-session discovery across local T3 SQLite, live T3, cold archive, and store."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from agentkit.agent._errors import SessionViewError, _T3UnavailableError
from agentkit.agent._session_reader import read_answer, t3_server_dir
from agentkit.agent._session_stream_types import _clean_nonempty, _resolve_t3_base_dir
from agentkit.agent._transcripts import (
    default_transcript_roots,
    iter_native_transcripts,
)
from agentkit.agent._view_archive import resolve_archived_for_session_id
from agentkit.agent._view_archive_config import (
    UUID_RE,
    ArchiveConfig,
    resolve_archive_config,
    validate_archive_inputs,
    view_provider_name,
)
from agentkit.agent._view_archive_t3 import decode_t3_archive_view, read_t3_archive
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_logical import (
    LogicalRunnerInfo,
    LogicalSessionInfo,
    PhysicalSessionRef,
    clean_id,
    extract_native_from_rows,
    extract_t3thread1_logical_session,
    implicit_primary_runner,
    info_from_session_view_v1,
    parse_json_dict,
    runner_from_row,
    sort_runners,
    union_native_sessions,
)
from agentkit.agent._view_snapshot import read_match_session_view
from agentkit.agent._view_types import (
    SessionEvent,
    SessionView,
    SessionViewKind,
)

_T3_PREFIX = "orchestration_v2_projection_"
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def _sqlite_native_for_thread(
    con: sqlite3.Connection, tables: set[str], physical_thread_id: str
) -> tuple[PhysicalSessionRef, ...]:
    provider_rows: list[Mapping[str, Any]] = []
    attempt_rows: list[Mapping[str, Any]] = []
    pt_table = f"{_T3_PREFIX}provider_threads"
    ra_table = f"{_T3_PREFIX}run_attempts"
    if pt_table in tables:
        cur = con.execute(
            f"SELECT * FROM {pt_table} WHERE thread_id = ?", (physical_thread_id,)
        )
        cols = [d[0] for d in cur.description]
        provider_rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    if ra_table in tables:
        cur = con.execute(
            f"SELECT * FROM {ra_table} WHERE thread_id = ?", (physical_thread_id,)
        )
        cols = [d[0] for d in cur.description]
        attempt_rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    return extract_native_from_rows(provider_rows, attempt_rows)


def read_sqlite_logical_session(
    thread_id: str, *, base_dir: str | None
) -> LogicalSessionInfo | None:
    """Read logical session runners and native sessions from local T3 SQLite, if present."""
    db_path = Path(t3_server_dir(base_dir)) / "userdata" / "statev2.sqlite"
    if not db_path.is_file():
        return None
    uri = f"file:{quote(str(db_path))}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as con:
            tables = {
                row[0]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            logical_id = thread_id
            runner_rows: list[dict[str, Any]] = []
            if "fork_logical_session_runners" in tables:
                cur = con.execute(
                    "SELECT * FROM fork_logical_session_runners WHERE thread_id = ?",
                    (thread_id,),
                )
                cols = [d[0] for d in cur.description]
                runner_rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                if not runner_rows:
                    owner = con.execute(
                        "SELECT thread_id FROM fork_logical_session_runners "
                        "WHERE physical_thread_id = ? LIMIT 1",
                        (thread_id,),
                    ).fetchone()
                    if owner is not None and isinstance(owner[0], str):
                        logical_id = owner[0]
                        cur = con.execute(
                            "SELECT * FROM fork_logical_session_runners WHERE thread_id = ?",
                            (logical_id,),
                        )
                        cols = [d[0] for d in cur.description]
                        runner_rows = [dict(zip(cols, r)) for r in cur.fetchall()]

            threads_table = f"{_T3_PREFIX}threads"
            has_thread = False
            if threads_table in tables:
                has_thread = (
                    con.execute(
                        f"SELECT 1 FROM {threads_table} WHERE thread_id = ? LIMIT 1",
                        (logical_id,),
                    ).fetchone()
                    is not None
                )
            if not runner_rows:
                native = _sqlite_native_for_thread(con, tables, logical_id)
                if not has_thread and not native:
                    return None
                primary = implicit_primary_runner(logical_id, native)
                return LogicalSessionInfo(
                    thread_id=logical_id,
                    runners=(primary,),
                    native_sessions=native,
                    source="sqlite",
                )

            runners: list[LogicalRunnerInfo] = []
            for row in runner_rows:
                phys = clean_id(row.get("physical_thread_id"))
                if phys is None:
                    continue
                native = _sqlite_native_for_thread(con, tables, phys)
                info = runner_from_row(
                    row, logical_thread_id=logical_id, native_sessions=native
                )
                if info is not None:
                    runners.append(info)
            if not any(r.role == "primary" for r in runners) and has_thread:
                runners.append(
                    implicit_primary_runner(
                        logical_id, _sqlite_native_for_thread(con, tables, logical_id)
                    )
                )
            ordered = sort_runners(runners)
            return LogicalSessionInfo(
                thread_id=logical_id,
                runners=ordered,
                native_sessions=union_native_sessions(ordered),
                source="sqlite",
            )
    except sqlite3.Error:
        return None


def _enrich_runners_from_archive(
    info: LogicalSessionInfo, config: ArchiveConfig
) -> LogicalSessionInfo:
    updated: list[LogicalRunnerInfo] = []
    for runner in info.runners:
        if runner.native_sessions or runner.physical_thread_id == info.thread_id:
            updated.append(runner)
            continue
        try:
            archived = read_t3_archive(
                config,
                runner.physical_thread_id,
                view="messages",
                limit=1,
                primary_only=True,
            )
            if archived is not None:
                _ = archived.view
        except SessionViewError:
            archived = None
        if archived is not None:
            sub = extract_t3thread1_logical_session(
                parse_json_dict(archived.raw.decode("utf-8", errors="replace")),
                source="archive",
            )
            if sub is not None and sub.native_sessions:
                updated.append(replace(runner, native_sessions=sub.native_sessions))
                continue
        updated.append(runner)
    ordered = sort_runners(updated)
    return LogicalSessionInfo(
        thread_id=info.thread_id,
        runners=ordered,
        native_sessions=union_native_sessions(ordered, info.native_sessions),
        source=info.source,
    )


def _read_archive_logical_session(
    thread_id: str, config: ArchiveConfig
) -> LogicalSessionInfo | None:
    if not config.enabled:
        return None
    archived = read_t3_archive(
        config, thread_id, view="messages", limit=1, primary_only=False
    )
    if archived is None:
        return None
    _ = archived.view
    parsed = parse_json_dict(archived.raw.decode("utf-8", errors="replace"))
    info = extract_t3thread1_logical_session(parsed, source="archive")
    return _enrich_runners_from_archive(info, config) if info is not None else None


def _read_store_single_thread(thread_id: str) -> LogicalSessionInfo | None:
    from agentkit._store_access import _sessions as store
    from agentkit._store_access._transcript import (
        T3_ARCHIVE_CONTENT_TYPE,
        T3_TRANSCRIPT_CONTENT_TYPE,
    )
    from agentkit._store_access._types import StoreError

    if not store.is_store_configured():
        return None
    best: LogicalSessionInfo | None = None
    try:
        for _, data, content_type in store.iter_stored_aliases(
            store.list_t3_aliases(thread_id)
        ):
            media = content_type.split(";", 1)[0].strip().lower()
            parsed = parse_json_dict(data.decode("utf-8", errors="replace"))
            candidate: LogicalSessionInfo | None = None
            if media == T3_ARCHIVE_CONTENT_TYPE:
                decode_t3_archive_view(data, view="messages", limit=1)
                info = extract_t3thread1_logical_session(parsed, source="store")
                if info is not None and info.thread_id == thread_id:
                    candidate = info
            elif media == T3_TRANSCRIPT_CONTENT_TYPE:
                thread = parsed.get("thread")
                if (
                    not isinstance(thread, Mapping)
                    or thread.get("threadId") != thread_id
                ):
                    continue
                meta = parsed.get("sessionViewV1")
                if isinstance(meta, Mapping):
                    candidate = info_from_session_view_v1(
                        thread_id, meta, source="store"
                    )
                if candidate is None:
                    candidate = LogicalSessionInfo(
                        thread_id=thread_id,
                        runners=(implicit_primary_runner(thread_id, ()),),
                        native_sessions=(),
                        source="store",
                    )
            if candidate is None:
                continue
            if best is None or (
                len(candidate.runners),
                len(candidate.native_sessions),
            ) > (len(best.runners), len(best.native_sessions)):
                best = candidate
            if len(best.runners) > 1 and best.native_sessions:
                return best
    except (OSError, StoreError) as exc:
        raise SessionViewError(f"could not read the artifact store: {exc}") from exc
    return best


def _read_store_logical_session(thread_id: str) -> LogicalSessionInfo | None:
    info = _read_store_single_thread(thread_id)
    if info is None or len(info.runners) <= 1:
        return info
    updated: list[LogicalRunnerInfo] = []
    for runner in info.runners:
        if runner.native_sessions or runner.physical_thread_id == info.thread_id:
            updated.append(runner)
            continue
        try:
            sub = _read_store_single_thread(runner.physical_thread_id)
        except SessionViewError:
            sub = None
        if sub is not None and sub.native_sessions:
            updated.append(replace(runner, native_sessions=sub.native_sessions))
        else:
            updated.append(runner)
    ordered = sort_runners(updated)
    return LogicalSessionInfo(
        thread_id=info.thread_id,
        runners=ordered,
        native_sessions=union_native_sessions(ordered, info.native_sessions),
        source=info.source,
    )


def _read_live_t3_logical_session(
    thread_id: str,
    *,
    base_dir: str | None,
    environment_id: str | None,
    timeout_seconds: float,
) -> LogicalSessionInfo | None:
    from agentkit.agent._view import make_t3_request

    try:
        answer = read_answer(
            make_t3_request(
                "thread",
                thread_id,
                base_dir=base_dir,
                environment_id=environment_id,
                view="messages",
                limit=1,
                all_items=False,
                templates=READER_TEMPLATES,
                timeout_seconds=timeout_seconds,
            )
        )
    except _T3UnavailableError:
        return None
    metadata = answer.get("metadata")
    if isinstance(metadata, Mapping):
        info = info_from_session_view_v1(thread_id, metadata, source="t3")
        if info is not None:
            return info
    thread = answer.get("thread")
    if isinstance(thread, Mapping) and thread.get("threadId") == thread_id:
        return LogicalSessionInfo(
            thread_id=thread_id,
            runners=(implicit_primary_runner(thread_id, ()),),
            native_sessions=(),
            source="t3",
        )
    return None


def list_session_runners(
    thread_id: str,
    *,
    base_dir: Path | str | None = None,
    environment_id: str | None = None,
    timeout_seconds: float = 60.0,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
) -> LogicalSessionInfo:
    """List logical-session runners and confirmed physical native sessions for one T3 thread."""
    _clean_nonempty(thread_id, "thread_id")
    tid = thread_id
    clean_env = (
        _clean_nonempty(environment_id, "environment_id")
        if environment_id is not None
        else None
    )
    validate_archive_inputs(archive_dir=archive_dir, archive_index=archive_index)
    resolved_base = _resolve_t3_base_dir(base_dir)

    fallback: LogicalSessionInfo | None = None
    if clean_env is None:
        sqlite_info = read_sqlite_logical_session(tid, base_dir=resolved_base)
        if sqlite_info is not None:
            if len(sqlite_info.runners) > 1 or sqlite_info.native_sessions:
                return sqlite_info
            fallback = sqlite_info

    live_info = _read_live_t3_logical_session(
        tid,
        base_dir=resolved_base,
        environment_id=clean_env,
        timeout_seconds=timeout_seconds,
    )
    if live_info is not None:
        if (
            len(live_info.runners) > 1
            or live_info.native_sessions
            or clean_env is not None
        ):
            return live_info
        fallback = fallback or live_info

    if clean_env is None:
        cfg = resolve_archive_config(
            archive_dir=archive_dir, archive_index=archive_index
        )
        if cfg.enabled:
            archive_info = _read_archive_logical_session(tid, cfg)
            if archive_info is not None:
                if len(archive_info.runners) > 1 or archive_info.native_sessions:
                    return archive_info
                fallback = fallback or archive_info
        else:
            store_info = _read_store_logical_session(tid)
            if store_info is not None:
                if len(store_info.runners) > 1 or store_info.native_sessions:
                    return store_info
                fallback = fallback or store_info

    if fallback is not None:
        return fallback
    raise SessionViewError(f"no logical session metadata found for thread {tid!r}")


def _find_local_native_file(ref: PhysicalSessionRef) -> Path | None:
    is_uuid = bool(UUID_RE.fullmatch(ref.session_id))
    wanted = ref.session_id.lower() if is_uuid else ref.session_id
    for provider, session_id, path in iter_native_transcripts(
        default_transcript_roots()
    ):
        if provider != ref.provider:
            continue
        candidate = session_id.lower() if is_uuid else session_id
        if candidate == wanted:
            return path
    return None


def read_native_session_view(
    thread_id: str,
    ref: PhysicalSessionRef,
    *,
    view: SessionViewKind,
    start_line: int,
    end_line: int | None,
    limit: int | None,
    archive_dir: Path | str | None,
    archive_index: Path | str | None,
    runner: LogicalRunnerInfo | None = None,
) -> SessionView:
    """Read one physical native JSONL transcript locally, from archive, or from store."""
    result: SessionView | None = None
    local_path = _find_local_native_file(ref)
    if local_path is not None:
        result = read_match_session_view(
            local_path,
            source="local",
            view=view,
            start_line=start_line,
            end_line=end_line,
            limit=limit,
        )
    if result is None:
        cfg = resolve_archive_config(
            archive_dir=archive_dir, archive_index=archive_index
        )
        if cfg.enabled:
            match = resolve_archived_for_session_id(
                ref.session_id, cfg, provider_hint=ref.provider
            )
            if match is not None:
                decoded = read_match_session_view(
                    match,
                    source="archive",
                    view=view,
                    start_line=start_line,
                    end_line=end_line,
                    limit=limit,
                )
                expected = view_provider_name(ref.provider)
                if decoded.provider != expected:
                    raise SessionViewError(
                        {
                            "session": (ref.provider, ref.session_id),
                            "provider": decoded.provider,
                        }
                    )
                result = decoded
        else:
            from agentkit._store_access import _sessions as store

            if store.is_store_configured():
                result = store.read_stored_session(
                    store.list_native_aliases(ref.session_id, ref.provider),
                    view=view,
                    limit=limit,
                    start_line=start_line,
                    end_line=end_line,
                    provider=view_provider_name(ref.provider),
                )
    if result is None:
        raise SessionViewError(
            {
                "thread_id": thread_id,
                "native_session": ref.to_dict(),
                "error": "native transcript not found locally, in archive, or in store",
            }
        )
    thread_meta: dict[str, Any] = {
        **(result.thread or {}),
        "thread_id": thread_id,
        "native_session": ref.to_dict(),
    }
    if runner is not None:
        thread_meta.update(
            logical_thread_id=runner.thread_id,
            runner_id=runner.runner_id,
            runner_name=runner.name,
            runner_role=runner.role,
            physical_thread_id=runner.physical_thread_id,
        )
    return replace(result, thread=thread_meta)


def _ts_sort_key(ts: str) -> tuple[int, datetime, str]:
    if not ts:
        return (2, _EPOCH_UTC, "")
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return (1, _EPOCH_UTC, ts)
    utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return (0, utc, "")


def merge_native_views(
    thread_id: str,
    parts: Sequence[tuple[str | None, str, SessionView]],
    *,
    view: SessionViewKind,
    limit: int | None,
) -> SessionView:
    """Merge multiple decoded physical native session views chronologically."""
    keyed: list[tuple[tuple[int, datetime, str, int, int], SessionEvent]] = []
    for part_idx, (_, _, part_view) in enumerate(parts):
        first_key = next(
            (_ts_sort_key(ev.ts) for ev in part_view.events if ev.ts),
            (2, _EPOCH_UTC, ""),
        )
        last_key = first_key
        for ev_idx, ev in enumerate(part_view.events):
            if ev.ts:
                last_key = _ts_sort_key(ev.ts)
            keyed.append(
                ((last_key[0], last_key[1], last_key[2], part_idx, ev_idx), ev)
            )
    keyed.sort(key=lambda item: item[0])
    merged = tuple(ev for _, ev in keyed)
    if limit is not None:
        merged = merged[-limit:]
    providers = {part_view.provider for _, _, part_view in parts if part_view.provider}
    provider = next(iter(providers)) if len(providers) == 1 else "t3"
    return SessionView(
        source="archive",
        view=view,
        events=merged,
        provider=provider,
        thread={
            "thread_id": thread_id,
            "merged": True,
            "native_sessions": [
                {"provider": p, "session_id": uid} for p, uid, _ in parts
            ],
        },
    )
