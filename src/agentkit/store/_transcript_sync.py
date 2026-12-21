"""Incremental 3-CLI JSONL transcript uploader for the central artifact store."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit.agent import default_transcript_roots, primary_transcript_identity
from agentkit.agent._session_stream_file import _iter_transcript_paths
from agentkit.store._client import StoreClient
from agentkit.store._tokens import _file_lock, _write_private_json
from agentkit.store._transcript import JSONL_TRANSCRIPT_CONTENT_TYPE
from agentkit.store._types import StoreError


@dataclass(frozen=True, slots=True)
class TranscriptSyncResult:
    """Counts and per-transcript errors produced by one transcript sync pass."""

    uploaded: int
    skipped: int
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "uploaded": self.uploaded,
            "skipped": self.skipped,
            "errors": list(self.errors),
        }


def default_transcript_sync_state_path() -> Path:
    """Return the default local transcript sync state file path."""
    return Path.home() / ".local" / "state" / "agentkit" / "store-transcript-sync.json"


def _discover_jsonl_transcripts(
    roots: Sequence[Path],
) -> list[tuple[str, Path, int, int]]:
    by_alias: dict[str, tuple[Path, int, int]] = {}
    for path in _iter_transcript_paths(roots):
        identity = primary_transcript_identity(path)
        if identity is None:
            continue
        provider, session_id = identity
        alias = f"{provider}:{session_id}"
        try:
            st = path.stat()
        except OSError:
            continue
        existing = by_alias.get(alias)
        if existing is None or (st.st_size, st.st_mtime_ns, str(path)) > (
            existing[1],
            existing[2],
            str(existing[0]),
        ):
            by_alias[alias] = (path, st.st_size, st.st_mtime_ns)
    return [
        (alias, path, size, mtime_ns)
        for alias, (path, size, mtime_ns) in sorted(by_alias.items())
    ]


def _load_sync_state(state_path: Path) -> dict[str, tuple[int, int]]:
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise StoreError(f"failed to read sync state {state_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StoreError(f"invalid sync state {state_path}: expected JSON object")
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        raise StoreError(f"invalid sync state {state_path}: invalid entries mapping")
    parsed: dict[str, tuple[int, int]] = {}
    for alias, entry in entries.items():
        if not isinstance(alias, str) or not isinstance(entry, dict):
            raise StoreError(f"invalid sync state {state_path}: malformed entry")
        size = entry.get("size")
        mtime_ns = entry.get("mtime_ns")
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or isinstance(mtime_ns, bool)
            or not isinstance(mtime_ns, int)
        ):
            raise StoreError(f"invalid sync state {state_path}: invalid file marker")
        parsed[alias] = (size, mtime_ns)
    return parsed


def _save_sync_state(state_path: Path, state: Mapping[str, tuple[int, int]]) -> None:
    payload = {
        "entries": {
            alias: {"size": size, "mtime_ns": mtime_ns}
            for alias, (size, mtime_ns) in sorted(state.items())
        }
    }
    _write_private_json(state_path, payload)


def sync_jsonl_transcripts(
    client: StoreClient,
    *,
    roots: Sequence[Path] | None = None,
    state_path: Path | None = None,
) -> TranscriptSyncResult:
    """Discover primary 3-CLI JSONL transcripts and upsert changed files into the store."""
    resolved_state = (
        state_path if state_path is not None else default_transcript_sync_state_path()
    )
    resolved_roots = tuple(roots) if roots is not None else default_transcript_roots()
    uploaded = 0
    skipped = 0
    errors: list[str] = []
    dirty = False
    with _file_lock(resolved_state):
        state = _load_sync_state(resolved_state)
        try:
            for alias, path, size, mtime_ns in _discover_jsonl_transcripts(
                resolved_roots
            ):
                if state.get(alias) == (size, mtime_ns):
                    skipped += 1
                    continue
                try:
                    client.upsert_file_by_aliases(
                        (alias,),
                        path,
                        content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
                    )
                except (StoreError, OSError) as exc:
                    errors.append(f"{alias}: {exc}")
                    continue
                state[alias] = (size, mtime_ns)
                uploaded += 1
                dirty = True
        finally:
            if dirty:
                _save_sync_state(resolved_state, state)
    return TranscriptSyncResult(
        uploaded=uploaded,
        skipped=skipped,
        errors=tuple(errors),
    )
