"""Unified session-view entry point (local 3-CLI transcripts, T3 forwarding, archive or store fallback)."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from agentkit.agent._errors import (
    ConfigError,
    SessionViewError,
    _MissingFileError,
    _T3UnavailableError,
)
from agentkit.agent._session_reader import read_answer, read_pages, t3_server_dir
from agentkit.agent._session_stream_types import (
    _clean_nonempty as _check_clean_str,
)
from agentkit.agent._session_stream_types import (
    _resolve_t3_base_dir,
)
from agentkit.agent._view_archive import (
    resolve_archived_for_path,
    resolve_archived_for_session_id,
)
from agentkit.agent._view_archive_config import (
    ArchiveConfig,
    ArchiveMatch,
    resolve_archive_config,
    validate_archive_inputs,
)
from agentkit.agent._view_archive_index import read_index
from agentkit.agent._view_archive_t3 import read_t3_archive
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_logical import (
    parse_session_view_native_sessions,
    parse_session_view_runners,
    select_native_session,
    select_runner,
    union_native_sessions,
)
from agentkit.agent._view_logical_sources import (
    list_session_runners,
    merge_native_views,
    read_native_session_view,
    read_sqlite_logical_session,
)
from agentkit.agent._view_snapshot import (
    ArchiveKeys as _ArchiveKeys,
)
from agentkit.agent._view_snapshot import (
    make_t3_view,
    read_match_session_view,
    read_stored_file,
    read_stored_thread,
)
from agentkit.agent._view_types import (
    SessionView,
    SessionViewKind,
    check_positive_int,
    validate_line_range,
    validate_session_view_kind,
)

DEFAULT_T3_TIMEOUT_SECONDS = 60.0


def _mapped_keys(refs: Any, *, prefer_logical: bool = False) -> _ArchiveKeys:
    return _ArchiveKeys(
        "mapped",
        tuple(sorted((ref.provider, ref.session_id) for ref in refs)),
        prefer_logical,
    )


def _archive_keys(
    metadata: Mapping[str, Any], *, include_workers: bool = False
) -> _ArchiveKeys | None:
    has_native = "nativeSessions" in metadata
    has_runners = "runners" in metadata
    if not has_native and not has_runners:
        return _ArchiveKeys("primary") if metadata.get("empty") is True else None
    native = (
        parse_session_view_native_sessions(metadata["nativeSessions"])
        if has_native
        else ()
    )
    runners = parse_session_view_runners("", metadata) if has_runners else ()
    has_workers = any(r.role != "primary" for r in runners)
    scoped_runners = (
        runners if include_workers else tuple(r for r in runners if r.role == "primary")
    )
    refs = union_native_sessions(scoped_runners, native)
    if not refs and not has_native:
        return (
            _ArchiveKeys("primary", (), has_workers)
            if metadata.get("empty") is True or has_workers
            else None
        )
    return _mapped_keys(refs, prefer_logical=has_workers)


def make_t3_request(
    op: Literal["pages", "thread", "follow"],
    thread_id: str,
    *,
    base_dir: str | None,
    run_id: str | None = None,
    after_position: int | None = None,
    item_id: str | None = None,
    timeout_seconds: float = DEFAULT_T3_TIMEOUT_SECONDS,
    **options: Any,
) -> dict[str, Any]:
    """Return a request about one T3 thread for the native session reader."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ConfigError(
            f"timeout_seconds must be a finite number > 0: {timeout_seconds!r}"
        )

    if run_id is not None:
        run_id = _check_clean_str(run_id, "run_id")
    if item_id is not None:
        item_id = _check_clean_str(item_id, "item_id")
    if after_position is not None and (
        isinstance(after_position, bool)
        or not isinstance(after_position, int)
        or after_position < -1
    ):
        raise ConfigError(f"after_position must be an int >= -1: {after_position!r}")

    return {
        "op": op,
        "thread_id": thread_id,
        "run_id": run_id,
        "server_dir": t3_server_dir(base_dir),
        "base_dir": base_dir,
        "view": "trace",
        "after_position": after_position,
        "item_id": item_id,
        "timeout_seconds": timeout_seconds,
        **options,
    }


def iter_t3_pages(
    thread_id: str, *, base_dir: str | None, **options: Any
) -> Iterator[Mapping[str, Any]]:
    """Limit latest reads by item count and forward reads by position span."""
    yield from read_pages(
        make_t3_request("pages", thread_id, base_dir=base_dir, **options)
    )


def _read_t3_session_view(
    thread_id: str,
    *,
    base_dir: str | None,
    environment_id: str | None,
    view: SessionViewKind,
    limit: int | None,
    all_items: bool,
    timeout_seconds: float,
    include_workers: bool = False,
) -> tuple[SessionView, _ArchiveKeys | None]:
    clean_env = (
        _check_clean_str(environment_id, "environment_id")
        if environment_id is not None
        else None
    )
    answer = read_answer(
        make_t3_request(
            "thread",
            thread_id,
            base_dir=base_dir,
            environment_id=clean_env,
            view=view,
            limit=limit,
            all_items=all_items,
            templates=READER_TEMPLATES,
            timeout_seconds=timeout_seconds,
        )
    )
    keys = (
        _archive_keys(answer["metadata"], include_workers=include_workers)
        if clean_env is None and answer["is_empty"] and answer["error"] is None
        else None
    )
    return make_t3_view(answer, view), keys


def _read_thread_archive(
    thread_id: str,
    config: ArchiveConfig,
    *,
    keys: _ArchiveKeys | None = None,
    view: SessionViewKind,
    limit: int | None,
    merge_native: bool = False,
) -> SessionView | None:
    if not config.enabled:
        return None
    if keys is None:
        keys = _ArchiveKeys("direct", ((None, thread_id),))
    sessions = keys.sessions
    index = (
        read_index(config.archive_index, tuple(uid for _, uid in sessions), thread_id)
        if config.archive_index is not None
        else None
    )
    if keys.mode != "direct" and (len(sessions) > 1 or keys.prefer_logical):
        archived = read_t3_archive(
            config,
            thread_id,
            view=view,
            limit=limit,
            primary_only=True,
            index=index,
        )
        if archived:
            return archived.view
    parts: dict[str, list[tuple[str | None, str]]] = {}
    matched: list[tuple[str | None, str, ArchiveMatch]] = []
    for provider, uid in sessions:
        try:
            match = resolve_archived_for_session_id(
                uid, config, provider_hint=provider, index=index
            )
        except SessionViewError:
            if len(sessions) == 1:
                raise
            parts.setdefault("unresolved", []).append((provider, uid))
            continue
        if match is None:
            parts.setdefault("missing", []).append((provider, uid))
            continue
        if len(sessions) > 1:
            parts.setdefault("located", []).append((provider, uid))
            matched.append((provider, uid, match))
            continue
        result = read_match_session_view(
            match,
            source="archive",
            view=view,
            start_line=1,
            end_line=None,
            limit=limit,
        )
        if provider is not None and result.provider != match.provider:
            raise SessionViewError(
                {"session": (provider, uid), "provider": result.provider}
            )
        return result

    if (
        merge_native
        and len(sessions) > 1
        and "missing" not in parts
        and "unresolved" not in parts
    ):
        decoded_parts: list[tuple[str | None, str, SessionView]] = []
        for provider, uid, match in matched:
            result = read_match_session_view(
                match,
                source="archive",
                view=view,
                start_line=1,
                end_line=None,
                limit=None,
            )
            if provider is not None and result.provider != match.provider:
                raise SessionViewError(
                    {"session": (provider, uid), "provider": result.provider}
                )
            decoded_parts.append((provider, uid, result))
        return merge_native_views(thread_id, decoded_parts, view=view, limit=limit)

    if "located" in parts or "unresolved" in parts:
        raise SessionViewError({"thread_id": thread_id, **parts})
    archived = read_t3_archive(
        config,
        thread_id,
        view=view,
        limit=limit,
        primary_only=keys.mode != "direct",
        index=index,
    )
    if archived:
        return archived.view
    if keys.mode != "mapped":
        return None
    raise SessionViewError({"thread_id": thread_id, "missing": sessions})


def _read_local_session_view(
    path: Path | str,
    *,
    view: SessionViewKind,
    start_line: int,
    end_line: int | None,
    limit: int | None,
    archive_dir: Path | str | None,
    archive_index: Path | str | None,
) -> SessionView:
    raw_path = os.fspath(path)
    if not isinstance(raw_path, str) or not raw_path or "\0" in raw_path:
        raise ConfigError("path must be a non-empty path without NUL")
    file_path = Path(raw_path)
    try:
        return read_match_session_view(
            file_path,
            source="local",
            view=view,
            start_line=start_line,
            end_line=end_line,
            limit=limit,
        )
    except _MissingFileError as exc:
        try:
            cfg = resolve_archive_config(
                archive_dir=archive_dir, archive_index=archive_index
            )
            match = resolve_archived_for_path(file_path, cfg)
            stored = None
            if not cfg.enabled:
                stored = read_stored_file(
                    file_path,
                    view=view,
                    start_line=start_line,
                    end_line=end_line,
                    limit=limit,
                )
        except SessionViewError as archive_exc:
            raise SessionViewError(
                f"{exc} (archive fallback: {archive_exc})"
            ) from archive_exc
        if stored is not None:
            return stored
        if match is None:
            raise
        return read_match_session_view(
            match,
            source="archive",
            view=view,
            start_line=start_line,
            end_line=end_line,
            limit=limit,
        )


def _read_thread_view(
    thread_id: str,
    *,
    base_dir: str | None,
    environment_id: str | None,
    view: SessionViewKind,
    limit: int | None,
    all_items: bool,
    timeout_seconds: float,
    archive_dir: Path | str | None,
    archive_index: Path | str | None,
    merge_native: bool,
    runner_sessions: Any = None,
) -> SessionView:
    result: SessionView | _T3UnavailableError
    try:
        result, keys = _read_t3_session_view(
            thread_id,
            base_dir=base_dir,
            environment_id=environment_id,
            view=view,
            limit=limit,
            all_items=all_items or limit is not None,
            timeout_seconds=timeout_seconds,
            include_workers=merge_native and runner_sessions is None,
        )
        if keys is None:
            return result
    except _T3UnavailableError as exc:
        if environment_id is not None:
            raise
        result = exc
        keys = None
    if environment_id is None:
        if runner_sessions is not None:
            if runner_sessions and keys is not None and keys.mode == "mapped":
                allowed = {(r.provider, r.session_id) for r in runner_sessions}
                keys = _ArchiveKeys(
                    "mapped",
                    tuple(s for s in keys.sessions if s in allowed),
                    keys.prefer_logical,
                )
            elif (
                merge_native and runner_sessions and (keys is None or not keys.sessions)
            ):
                keys = _mapped_keys(runner_sessions)
        elif merge_native and (keys is None or not keys.sessions):
            sqlite_info = read_sqlite_logical_session(thread_id, base_dir=base_dir)
            if sqlite_info is not None:
                refs = (
                    sqlite_info.native_sessions
                    if sqlite_info.thread_id == thread_id
                    else next(
                        (
                            r.native_sessions
                            for r in sqlite_info.runners
                            if r.physical_thread_id == thread_id
                        ),
                        (),
                    )
                )
                if refs:
                    keys = _mapped_keys(refs)
    try:
        cfg = resolve_archive_config(
            archive_dir=archive_dir, archive_index=archive_index
        )
        if cfg.enabled:
            archived = _read_thread_archive(
                thread_id,
                cfg,
                keys=keys,
                view=view,
                limit=limit,
                merge_native=merge_native,
            )
        else:
            archived = read_stored_thread(
                thread_id,
                keys=keys,
                view=view,
                limit=limit,
                merge_native=merge_native,
            )
    except SessionViewError as archive_exc:
        if isinstance(result, SessionView):
            raise
        raise SessionViewError(
            f"{result} (archive fallback: {archive_exc})"
        ) from archive_exc
    if archived is not None:
        if isinstance(result, SessionView) and result.design_tree_markdown:
            return replace(
                archived,
                thread={
                    **(archived.thread or {}),
                    "design_tree_markdown": result.design_tree_markdown,
                },
            )
        return archived
    if isinstance(result, _T3UnavailableError):
        raise result
    return result


def read_session_view(
    *,
    path: Path | str | None = None,
    thread_id: str | None = None,
    base_dir: Path | str | None = None,
    environment_id: str | None = None,
    view: SessionViewKind = "trace",
    start_line: int = 1,
    end_line: int | None = None,
    limit: int | None = None,
    all_items: bool = True,
    timeout_seconds: float = DEFAULT_T3_TIMEOUT_SECONDS,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
    runner: str | None = None,
    native_session: str | None = None,
    merge_native: bool = False,
) -> SessionView:
    """Read a normalized session view from a local transcript, T3 thread, runner, archive, or store."""
    resolved_view = validate_session_view_kind(view)
    validate_archive_inputs(archive_dir=archive_dir, archive_index=archive_index)
    if (path is None) == (thread_id is None):
        raise ConfigError("pass exactly one of path or thread_id")
    if limit is not None:
        check_positive_int(limit, "limit")
    validate_line_range(start_line, end_line)
    if native_session is not None and merge_native:
        raise ConfigError("native_session and merge_native cannot be combined")
    if native_session is not None and environment_id is not None:
        raise ConfigError("native_session is not supported with environment_id")

    if thread_id is not None:
        if (start_line != 1 or end_line is not None) and native_session is None:
            raise ConfigError(
                "start_line and end_line are only supported for local transcript files"
            )
        _check_clean_str(thread_id, "thread_id")
        resolved_base = _resolve_t3_base_dir(base_dir)
        chosen = None
        info = None
        if runner is not None or native_session is not None:
            info = list_session_runners(
                thread_id,
                base_dir=resolved_base,
                environment_id=environment_id,
                timeout_seconds=timeout_seconds,
                archive_dir=archive_dir,
                archive_index=archive_index,
            )
            chosen = select_runner(info, runner) if runner is not None else None
            if native_session is not None:
                pool = (
                    chosen.native_sessions
                    if chosen is not None
                    else info.native_sessions
                )
                ref = select_native_session(pool, native_session, thread_id=thread_id)
                return read_native_session_view(
                    thread_id,
                    ref,
                    view=resolved_view,
                    start_line=start_line,
                    end_line=end_line,
                    limit=limit,
                    archive_dir=archive_dir,
                    archive_index=archive_index,
                    runner=chosen,
                )
        target_tid = chosen.physical_thread_id if chosen is not None else thread_id
        view_result = _read_thread_view(
            target_tid,
            base_dir=resolved_base,
            environment_id=environment_id,
            view=resolved_view,
            limit=limit,
            all_items=all_items,
            timeout_seconds=timeout_seconds,
            archive_dir=archive_dir,
            archive_index=archive_index,
            merge_native=merge_native,
            runner_sessions=chosen.native_sessions if chosen is not None else None,
        )
        if chosen is None or info is None:
            return view_result
        return replace(
            view_result,
            thread={
                **(view_result.thread or {}),
                "logical_thread_id": info.thread_id,
                "runner_id": chosen.runner_id,
                "runner_name": chosen.name,
                "runner_role": chosen.role,
                "physical_thread_id": chosen.physical_thread_id,
            },
        )

    assert path is not None
    if base_dir is not None:
        raise ConfigError("base_dir is only supported with thread_id")
    if environment_id is not None:
        raise ConfigError("environment_id is only supported with thread_id")
    if runner is not None or native_session is not None or merge_native:
        raise ConfigError(
            "runner, native_session, and merge_native are only supported with thread_id"
        )
    return _read_local_session_view(
        path,
        view=resolved_view,
        start_line=start_line,
        end_line=end_line,
        limit=limit,
        archive_dir=archive_dir,
        archive_index=archive_index,
    )
