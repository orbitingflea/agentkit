"""Unified session-view entry point (local 3-CLI transcripts, T3 forwarding, archive fallback)."""

from __future__ import annotations

import errno
import math
import os
import stat
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, NamedTuple

from agentkit.agent._errors import ConfigError, SessionViewError, _T3UnavailableError
from agentkit.agent._session_reader import read_answer, read_pages, t3_server_dir
from agentkit.agent._view_archive import (
    ArchiveConfig,
    ArchiveMatch,
    resolve_archive_config,
    resolve_archived_for_path,
    resolve_archived_for_session_id,
    validate_archive_inputs,
)
from agentkit.agent._view_archive_index import read_index
from agentkit.agent._view_archive_t3 import read_t3_archive
from agentkit.agent._view_chat import READER_TEMPLATES
from agentkit.agent._view_render import render_session_view
from agentkit.agent._view_snapshot import (
    decode_jsonl_session_view,
    make_t3_view,
)
from agentkit.agent._view_types import (
    SessionSourceKind,
    SessionView,
    SessionViewKind,
    check_positive_int,
    validate_line_range,
    validate_session_view_kind,
)

DEFAULT_T3_TIMEOUT_SECONDS = 60.0

__all__ = ["DEFAULT_T3_TIMEOUT_SECONDS", "read_session_view", "render_session_view"]


def _check_clean_str(value: object, label: str) -> str:
    if not isinstance(value, str) or "\0" in value or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string without NUL")
    return value.strip()


def _resolve_t3_base_dir(base_dir: Path | str | None) -> str | None:
    if base_dir is not None:
        raw = os.fspath(base_dir)
        return _check_clean_str(raw, "base_dir")
    for env_key in ("T3CODE_BASE_DIR", "T3CODE_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            if "\0" in val:
                raise ConfigError(f"{env_key} must not contain NUL")
            return val
    return None


class _ArchiveKeys(NamedTuple):
    mode: Literal["direct", "mapped", "primary"]
    sessions: tuple[tuple[str | None, str], ...] = ()


def _archive_keys(metadata: Mapping[str, Any]) -> _ArchiveKeys | None:
    if "nativeSessions" not in metadata:
        return _ArchiveKeys("primary") if metadata.get("empty") is True else None
    refs = metadata["nativeSessions"]
    if not isinstance(refs, list):
        raise SessionViewError("t3 returned invalid nativeSessions")
    sessions: set[tuple[str, str]] = set()
    for ref in refs:
        if not isinstance(ref, Mapping):
            raise SessionViewError("t3 returned an invalid native session")
        provider, uid = ref.get("provider"), ref.get("sessionId")
        if (
            provider not in ("claude", "codex", "antigravity")
            or not isinstance(uid, str)
            or not uid
            or uid.strip() != uid
            or "\0" in uid
        ):
            raise SessionViewError("t3 returned an invalid native session")
        sessions.add((provider, uid))
    return _ArchiveKeys("mapped", tuple(sorted(sessions)))


def make_t3_request(
    op: Literal["pages", "thread", "follow"],
    thread_id: str,
    *,
    base_dir: str | None,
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
        _archive_keys(answer["metadata"])
        if answer["is_empty"] and answer["error"] is None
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
    parts: dict[str, list[tuple[str | None, str]]] = {}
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
        if match is None or len(sessions) > 1:
            status = "located" if match is not None else "missing"
            parts.setdefault(status, []).append((provider, uid))
            continue
        result = _read_file_session_view(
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


def _read_regular_file_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise SessionViewError(f"could not open transcript {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SessionViewError(f"transcript is not a regular file: {path}")
        with open(fd, "rb", closefd=False) as fh:
            return fh.read()
    except SessionViewError:
        raise
    except OSError as exc:
        raise SessionViewError(f"could not read transcript {path}: {exc}") from exc
    finally:
        os.close(fd)


def _read_file_session_view(
    file: Path | ArchiveMatch,
    *,
    source: SessionSourceKind,
    view: SessionViewKind,
    start_line: int,
    end_line: int | None,
    limit: int | None,
) -> SessionView:
    match = file if isinstance(file, ArchiveMatch) else ArchiveMatch(file)
    data = match.read() if match.read else _read_regular_file_bytes(match.path)
    session_view = decode_jsonl_session_view(
        data,
        view=view,
        start_line=start_line,
        end_line=end_line,
        limit=limit,
        path=match.path,
        source=source,
    )
    if session_view.provider is None and match.provider is not None:
        return replace(session_view, provider=match.provider)
    return session_view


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
        return _read_file_session_view(
            file_path,
            source="local",
            view=view,
            start_line=start_line,
            end_line=end_line,
            limit=limit,
        )
    except SessionViewError as exc:
        cause = exc.__cause__
        if not isinstance(cause, OSError) or cause.errno not in {
            errno.ENOENT,
            errno.ENOTDIR,
        }:
            raise
        try:
            cfg = resolve_archive_config(
                archive_dir=archive_dir, archive_index=archive_index
            )
            match = resolve_archived_for_path(file_path, cfg)
        except SessionViewError as archive_exc:
            raise SessionViewError(
                f"{exc} (archive fallback: {archive_exc})"
            ) from archive_exc
        if match is None:
            raise
        return _read_file_session_view(
            match,
            source="archive",
            view=view,
            start_line=start_line,
            end_line=end_line,
            limit=limit,
        )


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
) -> SessionView:
    """Read a normalized session view from a local transcript, T3 thread, or configured archive."""
    resolved_view = validate_session_view_kind(view)
    validate_archive_inputs(archive_dir=archive_dir, archive_index=archive_index)
    if (path is None) == (thread_id is None):
        raise ConfigError("pass exactly one of path or thread_id")
    if limit is not None:
        check_positive_int(limit, "limit")
    validate_line_range(start_line, end_line)

    if thread_id is not None:
        if start_line != 1 or end_line is not None:
            raise ConfigError(
                "start_line and end_line are only supported for local transcript files"
            )
        _check_clean_str(thread_id, "thread_id")
        base_dir = _resolve_t3_base_dir(base_dir)
        result: SessionView | _T3UnavailableError
        try:
            result, keys = _read_t3_session_view(
                thread_id,
                base_dir=base_dir,
                environment_id=environment_id,
                view=resolved_view,
                limit=limit,
                all_items=all_items or limit is not None,
                timeout_seconds=timeout_seconds,
            )
            if keys is None:
                return result
        except _T3UnavailableError as exc:
            if environment_id is not None:
                raise
            result = exc
            keys = None
        try:
            cfg = resolve_archive_config(
                archive_dir=archive_dir, archive_index=archive_index
            )
            archived = _read_thread_archive(
                thread_id,
                cfg,
                keys=keys,
                view=resolved_view,
                limit=limit,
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

    assert path is not None
    if base_dir is not None:
        raise ConfigError("base_dir is only supported with thread_id")
    if environment_id is not None:
        raise ConfigError("environment_id is only supported with thread_id")
    return _read_local_session_view(
        path,
        view=resolved_view,
        start_line=start_line,
        end_line=end_line,
        limit=limit,
        archive_dir=archive_dir,
        archive_index=archive_index,
    )
