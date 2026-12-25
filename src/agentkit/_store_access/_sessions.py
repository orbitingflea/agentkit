"""Upload of one session on demand, and source excerpts from stored sessions."""

from __future__ import annotations

from pathlib import Path

from agentkit._source_hash import SourceRef
from agentkit._store_access._client import StoreClient, resolve_client_config_path
from agentkit._store_access._transcript import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    T3_TRANSCRIPT_CONTENT_TYPE,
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
    SessionViewError,
    T3SessionTarget,
    excerpt_exported_session,
    export_t3_trace,
    iter_native_transcripts,
    open_transcript_file,
)

_T3_TRACE = "t3-trace"
_NATIVE_TRACE = "native-trace"


def upload_session(target: SessionTarget) -> None:
    """Make the current transcript of one session available in the store."""
    client = StoreClient.from_config()
    if isinstance(target, T3SessionTarget):
        client.upsert_bytes_by_aliases(
            [f"{_T3_TRACE}:{target.thread_id}"],
            export_t3_trace(target),
            content_type=T3_TRANSCRIPT_CONTENT_TYPE,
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


def fetch_session_excerpt(ref: SourceRef) -> ResolvedSessionExcerpt:
    """Resolve a session locator from the store that this machine is connected to."""
    if ref.session_id is None or not resolve_client_config_path().is_file():
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    namespaces = (
        (_T3_TRACE, "t3") if ref.kind == "t3" else (_NATIVE_TRACE, *KNOWN_PROVIDERS)
    )
    reason = "source_not_in_store"
    try:
        client = StoreClient.from_config()
        for namespace in namespaces:
            alias = f"{namespace}:{ref.session_id}"
            try:
                data = client.download_bytes_by_alias(alias)
            except StoreHttpError as exc:
                if exc.status == 404:
                    continue
                raise
            reason = "excerpt_not_in_store"
            excerpt = excerpt_exported_session(ref, data)
            if excerpt is not None:
                return ResolvedSessionExcerpt(
                    found=True, excerpt=excerpt, resolved_path=f"store:{alias}"
                )
        if reason == "source_not_in_store":
            client.request_json("GET", "/healthz")
    except (OSError, SessionViewError, StoreError):
        return ResolvedSessionExcerpt(found=False, reason="store_unavailable")
    return ResolvedSessionExcerpt(found=False, reason=reason)
