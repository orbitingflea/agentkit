"""Upload of one session on demand, and source excerpts from stored sessions."""

from __future__ import annotations

from pathlib import Path

from agentkit._source_hash import SourceRef
from agentkit.agent import (
    KNOWN_PROVIDERS,
    ResolvedSessionExcerpt,
    SessionTarget,
    SessionViewError,
    T3SessionTarget,
    excerpt_exported_session,
    export_t3_trace,
)
from agentkit.store._client import StoreClient, resolve_client_config_path
from agentkit.store._native import sync_native
from agentkit.store._transcript import T3_TRANSCRIPT_CONTENT_TYPE
from agentkit.store._types import StoreError, StoreHttpError, StoreValidationError

_T3_TRACE = "t3-trace"


def upload_session(target: SessionTarget) -> None:
    """Make the current transcript of one session available in the store."""
    config = resolve_client_config_path()
    if isinstance(target, T3SessionTarget):
        StoreClient.from_config(config).upsert_bytes_by_aliases(
            [f"{_T3_TRACE}:{target.thread_id}"],
            export_t3_trace(target),
            content_type=T3_TRANSCRIPT_CONTENT_TYPE,
        )
    elif not any(sync_native(config, [Path(target.path)]).values()):
        raise StoreValidationError(f"not a native session transcript: {target.path}")


def fetch_session_excerpt(ref: SourceRef) -> ResolvedSessionExcerpt:
    """Resolve a session locator from the store that this machine is connected to."""
    if ref.session_id is None or not resolve_client_config_path().is_file():
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    namespaces = (_T3_TRACE,) if ref.kind == "t3" else KNOWN_PROVIDERS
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
            excerpt = excerpt_exported_session(ref, data)
            if excerpt is not None:
                return ResolvedSessionExcerpt(
                    found=True, excerpt=excerpt, resolved_path=f"store:{alias}"
                )
    except (OSError, SessionViewError, StoreError):
        return ResolvedSessionExcerpt(found=False, reason="store_unavailable")
    return ResolvedSessionExcerpt(found=False, reason="source_not_in_store")
