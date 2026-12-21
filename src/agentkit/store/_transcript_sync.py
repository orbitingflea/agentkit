"""Incremental upload of local T3 threads to the central artifact store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.agent._errors import AgentKitAgentError
from agentkit.agent._view import _resolve_t3_base_dir, _run_t3_show_json
from agentkit.agent._view_archive_t3 import _PREFIX, _aliases
from agentkit.agent._view_types import check_positive_int
from agentkit.store._client import StoreClient
from agentkit.store._tokens import write_private_json
from agentkit.store._transcript import T3_TRANSCRIPT_CONTENT_TYPE
from agentkit.store._types import StoreError, StoreValidationError, validate_alias

_DRIVER_PREFIX = {"claudeAgent": "claude", "codex": "codex", "antigravity": "agy"}
_ALIAS_QUERIES = (
    (
        _PREFIX + "provider_threads",
        "thread_id",
        (
            "SELECT provider_thread_id, thread_id, driver, payload_json "
            "FROM orchestration_v2_projection_provider_threads "
            "WHERE thread_id IS NOT NULL"
        ),
    ),
    (
        _PREFIX + "run_attempts",
        "thread_id",
        (
            "SELECT thread_id, provider_thread_id, payload_json "
            "FROM orchestration_v2_projection_run_attempts "
            "WHERE thread_id IS NOT NULL AND provider_thread_id IS NOT NULL"
        ),
    ),
    (
        _PREFIX + "subagents",
        "child_thread_id",
        (
            "SELECT thread_id, child_thread_id, payload_json "
            "FROM orchestration_v2_projection_subagents "
            "WHERE child_thread_id IS NOT NULL"
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class TranscriptSyncResult:
    """Summary of one incremental transcript upload pass."""

    uploaded: int
    skipped: int
    failed: int
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "uploaded": self.uploaded,
            "skipped": self.skipped,
            "failed": self.failed,
            "errors": list(self.errors),
        }


def default_transcript_sync_state_path() -> Path:
    """Return the default per-user incremental transcript sync state path."""
    return Path.home() / ".cache" / "agentkit" / "store-transcript-sync.json"


def _try_alias(prefix: str, key: object) -> str | None:
    if not isinstance(key, str):
        return None
    try:
        return validate_alias(f"{prefix}:{key}")
    except StoreValidationError:
        return None


def _discover_t3_threads(t3_base_dir: Path) -> list[tuple[str, str, tuple[str, ...]]]:
    db_path = t3_base_dir / "userdata" / "statev2.sqlite"
    if not db_path.is_file():
        raise StoreError(f"T3 database not found under {t3_base_dir}")
    conn = sqlite3.connect(
        f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0
    )
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if _PREFIX + "threads" not in tables:
            return []
        threads = conn.execute(
            "SELECT thread_id, updated_at FROM orchestration_v2_projection_threads "
            "WHERE deleted_at IS NULL ORDER BY updated_at DESC"
        ).fetchall()
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for table_name, key_col, query in _ALIAS_QUERIES:
            if table_name not in tables:
                continue
            for row in conn.execute(query):
                item = dict(row)
                grouped.setdefault(item[key_col], {}).setdefault(table_name, []).append(
                    item
                )
        candidates: list[tuple[str, str, str, set[str]]] = []
        native_counts: Counter[str] = Counter()
        for row in threads:
            tid = row["thread_id"]
            primary = _try_alias("t3", tid)
            if primary is None:
                continue
            native: set[str] = set()
            for drv, native_id in _aliases(grouped.get(tid, {}), tid):
                if (prefix := _DRIVER_PREFIX.get(drv)) and (
                    alias := _try_alias(prefix, native_id)
                ):
                    native.add(alias)
            native_counts.update(native)
            candidates.append((tid, str(row["updated_at"] or ""), primary, native))
        return [
            (
                tid,
                updated,
                (primary, *sorted(a for a in native if native_counts[a] == 1)),
            )
            for tid, updated, primary, native in candidates
        ]
    finally:
        conn.close()


def _load_state(path: Path, url: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = None
    if (
        isinstance(raw, dict)
        and raw.get("url") == url
        and isinstance(raw.get("t3"), dict)
    ):
        return raw
    return {"url": url, "t3": {}}


def sync_transcripts(
    client: StoreClient,
    *,
    t3_base_dir: Path | None = None,
    state_path: Path | None = None,
    max_uploads: int | None = None,
    timeout_seconds: float = 60.0,
) -> TranscriptSyncResult:
    """Incrementally upload local T3 threads with their native session aliases."""
    if max_uploads is not None:
        check_positive_int(max_uploads, "max_uploads")
    resolved_dir = _resolve_t3_base_dir(t3_base_dir)
    if resolved_dir is None:
        raise StoreError("pass --t3-base-dir or set T3CODE_BASE_DIR")
    resolved_t3 = Path(resolved_dir)
    resolved_state = state_path or default_transcript_sync_state_path()
    state = _load_state(resolved_state, client.url)
    t3_state: dict[str, Any] = state["t3"]
    uploaded = skipped = 0
    errors: list[str] = []
    try:
        for tid, updated, aliases in _discover_t3_threads(resolved_t3):
            if max_uploads is not None and uploaded >= max_uploads:
                break
            prev, alias_list = t3_state.get(tid), list(aliases)
            if (
                isinstance(prev, dict)
                and prev.get("updated_at") == updated
                and prev.get("aliases") == alias_list
            ):
                skipped += 1
                continue
            try:
                payload = _run_t3_show_json(
                    tid,
                    base_dir=resolved_dir,
                    view="activity",
                    all_items=True,
                    timeout_seconds=timeout_seconds,
                )
                if not payload["items"]:
                    skipped += 1
                    continue
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                digest = hashlib.sha256(raw).hexdigest()
                if (
                    isinstance(prev, dict)
                    and prev.get("sha256") == digest
                    and prev.get("aliases") == alias_list
                ):
                    prev["updated_at"] = updated
                    skipped += 1
                    continue
                client.upsert_bytes_by_aliases(
                    aliases, raw, content_type=T3_TRANSCRIPT_CONTENT_TYPE
                )
                t3_state[tid] = {
                    "updated_at": updated,
                    "sha256": digest,
                    "aliases": alias_list,
                }
                uploaded += 1
            except (StoreError, AgentKitAgentError, OSError) as exc:
                errors.append(f"t3:{tid}: {exc}")
    finally:
        write_private_json(resolved_state, state)

    return TranscriptSyncResult(uploaded, skipped, len(errors), tuple(errors))
