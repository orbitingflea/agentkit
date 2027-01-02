"""Decode stored T3 thread JSON and 3-CLI JSONL bytes into SessionView."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, NamedTuple

from agentkit.agent._errors import SessionViewError
from agentkit.agent._session_reader import decode_events, read_answer
from agentkit.agent._transcripts import find_main_session
from agentkit.agent._view_archive_config import ArchiveMatch, view_provider_name
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_decode import read_file_view
from agentkit.agent._view_logical import (
    parse_session_view_native_sessions,
    parse_session_view_runners,
    union_native_sessions,
)
from agentkit.agent._view_types import (
    SessionSourceKind,
    SessionView,
    SessionViewKind,
    check_positive_int,
    validate_line_range,
    validate_session_view_kind,
)


def make_t3_view(answer: Mapping[str, Any], view: SessionViewKind) -> SessionView:
    """Return the view in one answer about a T3 thread."""
    return SessionView(
        source="t3",
        view=view,
        events=decode_events(answer),
        provider=answer["provider"],
        thread=answer["thread"],
        error=answer["error"],
    )


def decode_t3_session_view(
    data: bytes,
    *,
    view: SessionViewKind = "trace",
    limit: int | None = None,
) -> SessionView:
    """Decode stored T3 `thread show --json` bytes into a projected SessionView."""
    resolved_view = validate_session_view_kind(view)
    if limit is not None:
        check_positive_int(limit, "limit")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SessionViewError("t3 snapshot is not valid UTF-8") from exc
    answer = read_answer(
        {
            "op": "snapshot",
            "data": text,
            "view": resolved_view,
            "limit": limit,
            "templates": READER_TEMPLATES,
        }
    )
    return make_t3_view(answer, resolved_view)


def read_file_session_view(
    path: Path | str | None,
    data: bytes | None = None,
    *,
    source: SessionSourceKind,
    view: SessionViewKind,
    start_line: int = 1,
    end_line: int | None = None,
    limit: int | None = None,
) -> SessionView:
    """Return the view of a transcript file, or of its bytes when the caller has them."""
    answer = read_file_view(
        path, data, view=view, start_line=start_line, end_line=end_line, limit=limit
    )
    return SessionView(
        source=source,
        view=view,
        events=decode_events(answer),
        provider=answer["provider"],
        total_lines=answer["total_lines"],
    )


def read_match_session_view(
    file: Path | ArchiveMatch,
    *,
    source: SessionSourceKind,
    view: SessionViewKind,
    start_line: int = 1,
    end_line: int | None = None,
    limit: int | None = None,
) -> SessionView:
    """Read a local path or archived match into a SessionView, preserving archive provider fallback."""
    match = file if isinstance(file, ArchiveMatch) else ArchiveMatch(file)
    session_view = read_file_session_view(
        match.path,
        match.read() if match.read else None,
        source=source,
        view=view,
        start_line=start_line,
        end_line=end_line,
        limit=limit,
    )
    if session_view.provider is None and match.provider is not None:
        return replace(session_view, provider=match.provider)
    return session_view


class ArchiveKeys(NamedTuple):
    mode: Literal["direct", "mapped", "primary"]
    sessions: tuple[tuple[str | None, str], ...] = ()
    prefer_logical: bool = False


def mapped_archive_keys(refs: Any, *, prefer_logical: bool = False) -> ArchiveKeys:
    return ArchiveKeys(
        "mapped",
        tuple(sorted((ref.provider, ref.session_id) for ref in refs)),
        prefer_logical,
    )


def resolve_archive_keys(
    metadata: Mapping[str, Any],
    *,
    include_workers: bool = False,
    target_thread_id: str | None = None,
) -> ArchiveKeys | None:
    if metadata.get("empty") is False:
        return None
    has_native = "nativeSessions" in metadata
    has_runners = "runners" in metadata
    if not has_native and not has_runners:
        return ArchiveKeys("primary") if metadata.get("empty") is True else None
    native = (
        parse_session_view_native_sessions(metadata["nativeSessions"])
        if has_native
        else ()
    )
    runners = parse_session_view_runners("", metadata) if has_runners else ()
    has_workers = any(r.role != "primary" for r in runners)
    if target_thread_id is not None:
        scoped = tuple(r for r in runners if r.physical_thread_id == target_thread_id)
        excluded = {
            (ref.provider, ref.session_id)
            for r in runners
            if r.physical_thread_id != target_thread_id
            for ref in r.native_sessions
        }
        prefer_logical = False
    elif include_workers:
        scoped, excluded, prefer_logical = runners, set(), has_workers
    else:
        scoped = tuple(r for r in runners if r.role == "primary")
        excluded = {
            (ref.provider, ref.session_id)
            for r in runners
            if r.role != "primary"
            for ref in r.native_sessions
        }
        prefer_logical = has_workers
    scoped_native = tuple(
        ref for ref in native if (ref.provider, ref.session_id) not in excluded
    )
    refs = union_native_sessions(scoped, scoped_native)
    if not refs and not has_native:
        return (
            ArchiveKeys("primary", (), prefer_logical)
            if metadata.get("empty") is True
            else None
        )
    return mapped_archive_keys(refs, prefer_logical=prefer_logical)


def read_stored_thread(
    thread_id: str,
    *,
    keys: ArchiveKeys | None,
    view: SessionViewKind,
    limit: int | None,
    merge_native: bool = False,
) -> SessionView | None:
    """Read a missing T3 thread from the artifact store, supporting 1:N native merging."""
    from agentkit._store_access import _sessions as store
    from agentkit.agent._view_logical_sources import merge_native_views

    if not store.is_store_configured():
        return None
    aliases = store.list_t3_aliases(thread_id)
    provider: str | None = None
    if keys is None:
        aliases = [*store.list_native_aliases(thread_id), *aliases]
    elif len(keys.sessions) == 1:
        ((mapped_provider, uid),) = keys.sessions
        aliases += store.list_native_aliases(uid, mapped_provider)
        provider = view_provider_name(mapped_provider)
    found = store.read_stored_session(
        aliases,
        view=view,
        limit=limit,
        thread_id=thread_id,
        provider=provider,
    )
    if found is not None:
        return found
    if keys is not None and keys.mode == "mapped":
        if len(keys.sessions) > 1:
            valid_sessions = [(p, u) for p, u in keys.sessions if p is not None]
            located, missing, unresolved = store.read_stored_native_sessions(
                valid_sessions,
                view=view,
                limit=None if merge_native else limit,
            )
            if merge_native and located and not missing and not unresolved:
                return merge_native_views(
                    thread_id,
                    [(p, u, v) for p, u, v in located],
                    view=view,
                    limit=limit,
                )
            detail: dict[str, Any] = {"thread_id": thread_id}
            if located:
                detail["located"] = [(p, u) for p, u, _ in located]
            if missing:
                detail["missing"] = missing
            if unresolved:
                detail["unresolved"] = unresolved
            raise SessionViewError(detail)
        raise SessionViewError({"thread_id": thread_id, "not in store": keys.sessions})
    return None


def read_stored_file(
    path: Path,
    *,
    view: SessionViewKind,
    start_line: int,
    end_line: int | None,
    limit: int | None,
) -> SessionView | None:
    """Read a missing local native transcript file from the artifact store."""
    from agentkit._store_access import _sessions as store

    session = find_main_session(Path(os.path.abspath(path)))
    if session is None or not store.is_store_configured():
        return None
    provider, session_id = session
    return store.read_stored_session(
        store.list_native_aliases(session_id, provider),
        view=view,
        limit=limit,
        start_line=start_line,
        end_line=end_line,
        provider=view_provider_name(provider),
    )


def decode_jsonl_session_view(
    data: bytes,
    *,
    view: SessionViewKind = "trace",
    start_line: int = 1,
    end_line: int | None = None,
    limit: int | None = None,
    path: Path | str | None = None,
    source: SessionSourceKind = "archive",
) -> SessionView:
    """Decode stored 3-CLI JSONL transcript bytes into a projected SessionView."""
    resolved_view = validate_session_view_kind(view)
    validate_line_range(start_line, end_line)
    if limit is not None:
        check_positive_int(limit, "limit")
    return read_file_session_view(
        path,
        data,
        source=source,
        view=resolved_view,
        start_line=start_line,
        end_line=end_line,
        limit=limit,
    )
