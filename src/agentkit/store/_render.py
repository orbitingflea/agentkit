"""Transcript view rendering for stored artifacts."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._view_archive_t3 import decode_t3_bytes
from agentkit.agent._view_decode import (
    decode_transcript_bytes_with_meta,
    filter_session_events,
)
from agentkit.agent._view_render import render_session_view
from agentkit.agent._view_types import (
    SessionView,
    SessionViewKind,
    validate_session_view_kind,
)
from agentkit.store._db import StoreDB
from agentkit.store._errors import (
    StoreConfigError,
    StoreError,
    StoreLimitError,
    StoreNotFoundError,
)
from agentkit.store._models import DEFAULT_MAX_VIEW_BYTES, Artifact, TokenRecord
from agentkit.store._storage import BlobStorage


def _decode_jsonl_artifact(
    artifact: Artifact,
    raw: bytes,
    view: SessionViewKind,
    limit: int | None,
) -> SessionView:
    name = artifact.filename or f"{artifact.id}.jsonl"
    try:
        decoded, detected_provider, _total_lines = decode_transcript_bytes_with_meta(
            raw, path=Path(name)
        )
    except SessionViewError as exc:
        raise StoreError(f"failed to decode jsonl on {artifact.id}: {exc}") from exc
    events = filter_session_events(decoded, view)
    if limit is not None and limit > 0:
        events = events[-limit:]
    provider = artifact.meta.get("provider") or detected_provider
    thread: dict[str, Any] = {
        "artifact_id": artifact.id,
        "format": "jsonl",
        "version": artifact.version,
        "size": artifact.size_bytes,
        "sha256": artifact.sha256,
    }
    if isinstance(artifact.meta.get("session_id"), str):
        thread["session_id"] = artifact.meta["session_id"]
    return SessionView(
        source="archive",
        provider=provider if isinstance(provider, str) else None,
        thread=thread,
        view=view,
        events=events,
    )


def decode_artifact_view(
    storage: BlobStorage,
    artifact: Artifact,
    *,
    view: str = "messages",
    limit: int | None = None,
) -> SessionView:
    """Decode a stored transcript artifact into a normalized `SessionView`."""
    try:
        view_kind = validate_session_view_kind(view)
    except ConfigError as exc:
        raise StoreConfigError(str(exc)) from exc
    if limit is not None and limit <= 0:
        raise StoreConfigError("limit must be a positive integer")
    if artifact.size_bytes > DEFAULT_MAX_VIEW_BYTES:
        raise StoreLimitError(
            f"transcript {artifact.id} exceeds view size limit ({DEFAULT_MAX_VIEW_BYTES} bytes)"
        )
    raw = storage.read_bytes(artifact)
    fmt = artifact.meta.get("format")
    if fmt == "t3thread1":
        try:
            return decode_t3_bytes(
                raw,
                view=view_kind,
                limit=limit,
                size=artifact.size_bytes,
                sha256=artifact.sha256,
            )
        except SessionViewError as exc:
            raise StoreError(
                f"failed to decode t3thread1 on {artifact.id}: {exc}"
            ) from exc
    if fmt == "jsonl":
        return _decode_jsonl_artifact(artifact, raw, view_kind, limit)
    raise StoreConfigError(f"unsupported transcript format on {artifact.id}: {fmt!r}")


def serialize_session_view(
    session_view: SessionView,
    *,
    artifact_id: str | None = None,
    aliases: tuple[dict[str, str], ...] = (),
) -> dict[str, Any]:
    """Serialize a `SessionView` and its rendered text for JSON HTTP responses."""
    rendered = render_session_view(
        session_view,
        view=session_view.view,
    )
    return {
        "artifact_id": artifact_id,
        "aliases": list(aliases),
        "source": session_view.source,
        "provider": session_view.provider,
        "view": session_view.view,
        "thread": dict(session_view.thread) if session_view.thread is not None else {},
        "text": rendered,
        "events": [asdict(ev) for ev in session_view.events],
    }


def render_target_view(
    db: StoreDB,
    storage: BlobStorage,
    caller: TokenRecord,
    target: str,
    *,
    view: str = "messages",
    limit: int | None = None,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Resolve `target` for `caller` and render its transcript view payload."""
    for artifact in db.resolve_target(caller, target, namespace=namespace):
        if artifact.kind != "transcript":
            continue
        sv = decode_artifact_view(storage, artifact, view=view, limit=limit)
        alias_rows = tuple(
            {"namespace": a.namespace, "external_id": a.external_id}
            for a in artifact.aliases
        )
        return serialize_session_view(sv, artifact_id=artifact.id, aliases=alias_rows)
    raise StoreNotFoundError(f"transcript not found: {target}")
