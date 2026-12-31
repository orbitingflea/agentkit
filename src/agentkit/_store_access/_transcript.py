"""Remote transcript view decoding for artifacts stored in the central store."""

from __future__ import annotations

from agentkit._store_access._client import StoreClient
from agentkit._store_access._types import StoreError
from agentkit.agent import (
    SessionView,
    SessionViewKind,
    decode_jsonl_session_view,
    decode_t3_archive_view,
    decode_t3_session_view,
)

T3_TRANSCRIPT_CONTENT_TYPE = "application/vnd.agentkit.t3-thread+json"
T3_ARCHIVE_CONTENT_TYPE = "application/vnd.agentkit.t3thread1+json"
JSONL_TRANSCRIPT_CONTENT_TYPE = "application/x-ndjson"


def decode_stored_transcript(
    data: bytes,
    content_type: str,
    *,
    view: SessionViewKind = "trace",
    limit: int | None = None,
    start_line: int = 1,
    end_line: int | None = None,
) -> SessionView:
    """Decode stored transcript bytes using explicit Content-Type dispatch."""
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type == JSONL_TRANSCRIPT_CONTENT_TYPE:
        return decode_jsonl_session_view(
            data,
            view=view,
            limit=limit,
            start_line=start_line,
            end_line=end_line,
            source="archive",
        )
    if start_line != 1 or end_line is not None:
        raise StoreError(f"a transcript of type {content_type!r} has no lines")
    if media_type == T3_TRANSCRIPT_CONTENT_TYPE:
        return decode_t3_session_view(data, view=view, limit=limit)
    if media_type == T3_ARCHIVE_CONTENT_TYPE:
        return decode_t3_archive_view(data, view=view, limit=limit)
    raise StoreError(f"unsupported transcript content type: {content_type!r}")


def fetch_transcript_view(
    client: StoreClient,
    *,
    artifact_id: str | None = None,
    alias: str | None = None,
    view: SessionViewKind = "trace",
    limit: int | None = None,
) -> SessionView:
    """Download a stored transcript by explicit ID or alias and decode its SessionView."""
    if (artifact_id is None) == (alias is None):
        raise StoreError("pass exactly one of artifact_id or alias")
    if alias is not None:
        data, content_type = client.download_with_content_type_by_alias(alias)
    else:
        assert artifact_id is not None
        data, content_type = client.download_with_content_type(artifact_id)
    return decode_stored_transcript(data, content_type, view=view, limit=limit)
