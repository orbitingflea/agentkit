"""Upload of one session on demand, and source excerpts from stored sessions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from agentkit._source_hash import SourceRef, excerpt_digest
from agentkit._store_access._client import StoreClient, resolve_client_config_path
from agentkit._store_access._transcript import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    T3_ARCHIVE_CONTENT_TYPE,
    T3_TRANSCRIPT_CONTENT_TYPE,
    decode_stored_transcript,
)
from agentkit._store_access._types import (
    StoreError,
    StoreHttpError,
    StoreValidationError,
)
from agentkit.agent import (
    KNOWN_PROVIDERS,
    ResolvedSessionExcerpt,
    SessionTarget,
    SessionView,
    SessionViewError,
    SessionViewKind,
    T3SessionTarget,
    excerpt_exported_session,
    export_t3_trace,
    iter_native_transcripts,
    open_transcript_file,
)

_T3_TRACE = "t3-trace"
_NATIVE_TRACE = "native-trace"
_T3_ARCHIVE = "t3thread1"
_T3_SPACES = (_T3_TRACE, "t3", _T3_ARCHIVE)
_T3_CONTENT_TYPES = (T3_TRANSCRIPT_CONTENT_TYPE, T3_ARCHIVE_CONTENT_TYPE)


def list_t3_aliases(thread_id: str) -> list[str]:
    """Return the names that a stored T3 thread can have, current copies first."""
    return [f"{space}:{thread_id}" for space in _T3_SPACES]


def list_native_aliases(session_id: str, provider: str | None = None) -> list[str]:
    """Return the names that a stored native session can have."""
    providers = KNOWN_PROVIDERS if provider is None else (provider,)
    return [f"{space}:{session_id}" for space in (_NATIVE_TRACE, *providers)]


def is_store_configured() -> bool:
    """Tell if this machine is connected to a store."""
    return resolve_client_config_path().is_file()


def iter_stored_aliases(
    aliases: Sequence[str],
    *,
    client: StoreClient | None = None,
    check_health: bool = True,
) -> Iterator[tuple[str, bytes, str]]:
    """Yield alias, content and Content-Type of each alias that the store has."""
    active_client = StoreClient.from_config() if client is None else client
    is_found = False
    for alias in aliases:
        try:
            data, content_type = active_client.download_with_content_type_by_alias(
                alias
            )
        except StoreHttpError as exc:
            if exc.status == 404:
                continue
            raise
        is_found = True
        yield alias, data, content_type
    if not is_found and check_health:
        active_client.request_json("GET", "/healthz")


_iter_stored = iter_stored_aliases


def _merge_native_lists(
    current: object, incoming: list[object]
) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    sources = (current, incoming) if isinstance(current, list) else (incoming,)
    for items in sources:
        for item in items:
            if not isinstance(item, Mapping):
                continue
            provider = item.get("provider")
            session_id = item.get("sessionId")
            if not isinstance(provider, str) or not isinstance(session_id, str):
                continue
            key = (provider.lower(), session_id.lower())
            if key in seen:
                continue
            seen.add(key)
            merged.append({"provider": provider, "sessionId": session_id})
    return merged


def _merge_runner_lists(
    current: object, incoming: list[object]
) -> list[dict[str, object]]:
    if not isinstance(current, list):
        return [dict(r) for r in incoming if isinstance(r, Mapping)]
    merged: list[dict[str, object]] = [
        dict(r) for r in current if isinstance(r, Mapping)
    ]
    by_key: dict[str, int] = {}
    for idx, entry in enumerate(merged):
        for field in ("runnerId", "physicalThreadId"):
            val = entry.get(field)
            if isinstance(val, str) and val:
                by_key.setdefault(f"{field}:{val}", idx)
    for item in incoming:
        if not isinstance(item, Mapping):
            continue
        match_idx: int | None = None
        for field in ("runnerId", "physicalThreadId"):
            val = item.get(field)
            if isinstance(val, str) and val:
                match_idx = by_key.get(f"{field}:{val}")
                if match_idx is not None:
                    break
        if match_idx is None:
            new_entry = dict(item)
            new_idx = len(merged)
            merged.append(new_entry)
            for field in ("runnerId", "physicalThreadId"):
                val = new_entry.get(field)
                if isinstance(val, str) and val:
                    by_key.setdefault(f"{field}:{val}", new_idx)
            continue
        target = merged[match_idx]
        for k, v in item.items():
            if k == "nativeSessions" and isinstance(v, list):
                combined = _merge_native_lists(target.get("nativeSessions"), v)
                if combined:
                    target["nativeSessions"] = combined
            elif k not in target or target[k] in (None, ""):
                target[k] = v
    return merged


def _enrich_t3_trace(raw: bytes, extra_meta: Mapping[str, object]) -> bytes:
    import json

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw
    if not isinstance(parsed, dict):
        return raw
    existing = parsed.get("sessionViewV1")
    meta: dict[str, object] = dict(existing) if isinstance(existing, Mapping) else {}
    changed = False
    for key in ("runners", "nativeSessions"):
        incoming = extra_meta.get(key)
        if not isinstance(incoming, list) or not incoming:
            continue
        current = meta.get(key)
        merged: object = (
            _merge_runner_lists(current, incoming)
            if key == "runners"
            else _merge_native_lists(current, incoming)
        )
        if merged != current:
            meta[key] = merged
            changed = True
    if not changed:
        return raw
    parsed["sessionViewV1"] = meta
    return json.dumps(parsed, ensure_ascii=False).encode("utf-8")


def upload_session(target: SessionTarget, *, include_runners: bool = False) -> None:
    """Make the current transcript of one session available in the store."""
    client = StoreClient.from_config()
    if isinstance(target, T3SessionTarget):
        _upload_t3_session(
            client, target, export_t3_trace(target), include_runners=include_runners
        )
        return
    for _, session_id, path in iter_native_transcripts([Path(target.path)]):
        with open_transcript_file(path) as (handle, info):
            if not info.st_size:
                raise SessionViewError(f"transcript is empty: {path}")
            client.upsert_file_by_aliases(
                [f"{_NATIVE_TRACE}:{session_id}"],
                handle,
                content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
            )
        return
    raise StoreValidationError(f"not a native session transcript: {target.path}")


def _upload_t3_session(
    client: StoreClient,
    target: T3SessionTarget,
    main_payload: bytes,
    *,
    include_runners: bool,
) -> None:
    from agentkit.agent._transcripts import default_transcript_roots
    from agentkit.agent._view_logical_sources import read_sqlite_logical_session

    info = read_sqlite_logical_session(target.thread_id, base_dir=target.base_dir)
    if info is not None:
        if info.thread_id == target.thread_id and (
            len(info.runners) > 1 or info.native_sessions
        ):
            runners_out = [
                {
                    "runnerId": r.runner_id,
                    "name": r.name,
                    "role": r.role,
                    "physicalThreadId": r.physical_thread_id,
                    "status": r.status,
                    "receivesUserMessages": r.receives_user_messages,
                    "canManageRunners": r.can_manage_runners,
                    "nativeSessions": [
                        {"provider": n.provider, "sessionId": n.session_id}
                        for n in r.native_sessions
                    ],
                    **({"task": r.task} if r.task is not None else {}),
                }
                for r in info.runners
            ]
            primary_native = [
                {"provider": n.provider, "sessionId": n.session_id}
                for r in info.runners
                if r.role == "primary"
                for n in r.native_sessions
            ]
            main_payload = _enrich_t3_trace(
                main_payload,
                {
                    "runners": runners_out,
                    "nativeSessions": primary_native,
                },
            )
        else:
            own = next(
                (r for r in info.runners if r.physical_thread_id == target.thread_id),
                None,
            )
            if own is not None and own.native_sessions:
                main_payload = _enrich_t3_trace(
                    main_payload,
                    {
                        "nativeSessions": [
                            {"provider": n.provider, "sessionId": n.session_id}
                            for n in own.native_sessions
                        ]
                    },
                )
    client.upsert_bytes_by_aliases(
        [f"{_T3_TRACE}:{target.thread_id}"],
        main_payload,
        content_type=T3_TRANSCRIPT_CONTENT_TYPE,
    )
    if not include_runners or info is None:
        return
    wanted_native: set[tuple[str, str]] = set()
    for runner in info.runners:
        for ref in runner.native_sessions:
            wanted_native.add((ref.provider, ref.session_id.lower()))
        if runner.physical_thread_id == target.thread_id:
            continue
        runner_target = T3SessionTarget(
            runner.physical_thread_id, base_dir=target.base_dir
        )
        try:
            payload = export_t3_trace(runner_target)
        except SessionViewError:
            continue
        if runner.native_sessions:
            payload = _enrich_t3_trace(
                payload,
                {
                    "nativeSessions": [
                        {"provider": r.provider, "sessionId": r.session_id}
                        for r in runner.native_sessions
                    ]
                },
            )
        client.upsert_bytes_by_aliases(
            [f"{_T3_TRACE}:{runner.physical_thread_id}"],
            payload,
            content_type=T3_TRANSCRIPT_CONTENT_TYPE,
        )
    if not wanted_native:
        return
    uploaded: set[str] = set()
    for provider, session_id, path in iter_native_transcripts(
        default_transcript_roots()
    ):
        key = (provider, session_id.lower())
        if key not in wanted_native or session_id in uploaded:
            continue
        try:
            with open_transcript_file(path) as (handle, stat_info):
                if not stat_info.st_size:
                    continue
                client.upsert_file_by_aliases(
                    [f"{_NATIVE_TRACE}:{session_id}"],
                    handle,
                    content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
                )
            uploaded.add(session_id)
        except OSError:
            continue


def read_stored_native_sessions(
    sessions: Sequence[tuple[str, str]],
    *,
    view: SessionViewKind,
    limit: int | None,
) -> tuple[
    list[tuple[str, str, SessionView]],
    list[tuple[str, str]],
    list[tuple[str, str]],
]:
    """Read each confirmed native session from the store, separating located, missing, and unresolved."""
    from agentkit.agent._view_archive_config import view_provider_name

    located: list[tuple[str, str, SessionView]] = []
    missing: list[tuple[str, str]] = []
    unresolved: list[tuple[str, str]] = []
    if not sessions:
        return located, missing, unresolved
    client: StoreClient | None = None
    if _iter_stored is iter_stored_aliases:
        try:
            client = StoreClient.from_config()
        except (OSError, StoreError):
            return located, missing, list(sessions)
    store_verified = False
    for mapped_provider, uid in sessions:
        try:
            found = read_stored_session(
                list_native_aliases(uid, mapped_provider),
                view=view,
                limit=limit,
                provider=view_provider_name(mapped_provider),
                client=client,
                check_health=not store_verified,
            )
        except SessionViewError:
            unresolved.append((mapped_provider, uid))
            continue
        store_verified = True
        if found is None:
            missing.append((mapped_provider, uid))
        else:
            located.append((mapped_provider, uid, found))
    return located, missing, unresolved


def _t3_thread_id(decoded: SessionView, media_type: str) -> str | None:
    thread = decoded.thread
    if not isinstance(thread, Mapping):
        return None
    if media_type == T3_ARCHIVE_CONTENT_TYPE:
        raw = thread.get("thread_id")
        return raw if isinstance(raw, str) and raw else None
    raw = thread.get("threadId")
    return raw.strip() or None if isinstance(raw, str) else None


def read_stored_session(
    aliases: Sequence[str],
    *,
    view: SessionViewKind,
    limit: int | None,
    start_line: int = 1,
    end_line: int | None = None,
    thread_id: str | None = None,
    provider: str | None = None,
    client: StoreClient | None = None,
    check_health: bool = True,
) -> SessionView | None:
    """Return the view of the first matching alias that the store has, if any."""
    try:
        stored = (
            iter_stored_aliases(aliases, client=client, check_health=check_health)
            if _iter_stored is iter_stored_aliases
            else _iter_stored(aliases)
        )
        for alias, data, content_type in stored:
            media_type = content_type.split(";", 1)[0].strip().lower()
            is_t3_alias = alias.split(":", 1)[0] in _T3_SPACES
            if is_t3_alias:
                if media_type not in _T3_CONTENT_TYPES:
                    continue
            elif media_type != JSONL_TRANSCRIPT_CONTENT_TYPE:
                continue
            decoded = decode_stored_transcript(
                data,
                content_type,
                view=view,
                limit=limit,
                start_line=start_line,
                end_line=end_line,
            )
            if is_t3_alias:
                if (
                    thread_id is not None
                    and _t3_thread_id(decoded, media_type) != thread_id
                ):
                    continue
            elif provider is not None:
                actual = decoded.provider
                if actual is None and (start_line != 1 or end_line is not None):
                    actual = decode_stored_transcript(
                        data, content_type, view="trace", limit=1
                    ).provider
                if actual != provider:
                    continue
            return decoded
    except (OSError, StoreError) as exc:
        raise SessionViewError(f"could not read the artifact store: {exc}") from exc
    return None


def fetch_session_excerpt(ref: SourceRef) -> ResolvedSessionExcerpt:
    """Resolve a session locator from the store that this machine is connected to."""
    if ref.session_id is None or not is_store_configured():
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    list_aliases = list_t3_aliases if ref.kind == "t3" else list_native_aliases
    reason = "source_not_in_store"
    fallback: ResolvedSessionExcerpt | None = None
    try:
        for alias, data, _ in _iter_stored(list_aliases(ref.session_id)):
            reason = "excerpt_not_in_store"
            excerpt = excerpt_exported_session(ref, data)
            if excerpt is None:
                continue
            found = ResolvedSessionExcerpt(
                found=True, excerpt=excerpt, resolved_path=f"store:{alias}"
            )
            if excerpt_digest(excerpt) == ref.sha12:
                return found
            if fallback is None:
                fallback = found
    except (OSError, SessionViewError, StoreError):
        return ResolvedSessionExcerpt(found=False, reason="store_unavailable")
    if fallback is not None:
        return fallback
    return ResolvedSessionExcerpt(found=False, reason=reason)
