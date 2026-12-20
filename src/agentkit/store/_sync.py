"""Local T3 and native-CLI transcript packing and incremental store sync."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import socket
import sqlite3
import tempfile
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from agentkit._source_hash import header_hash8_bytes
from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._session_stream_file import find_transcript_candidates
from agentkit.agent._view_archive_t3 import T3_TABLE_PREFIX, extract_t3_aliases
from agentkit.agent._view_decode import decode_transcript_bytes_with_meta
from agentkit.store._client import StoreClient
from agentkit.store._errors import StoreConfigError, StoreError
from agentkit.store._models import AliasNamespace, atomic_write_bytes, utc_now_iso

_log = logging.getLogger("agentkit.store")
_THREADS = T3_TABLE_PREFIX + "threads"
_MESSAGES = T3_TABLE_PREFIX + "messages"
_TURNS = T3_TABLE_PREFIX + "turn_items"
_TASKS = T3_TABLE_PREFIX + "subagents"
_UUID_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)
_DRIVER_TO_NAMESPACE: dict[str, AliasNamespace] = {
    "claudeAgent": "claude",
    "claude": "claude",
    "codex": "codex",
    "agy": "antigravity",
    "antigravity": "antigravity",
}


@dataclass(frozen=True, slots=True)
class PackedSession:
    """Normalized transcript payload and extracted aliases ready for store upload."""

    payload: bytes
    filename: str
    content_type: str
    meta: dict[str, Any]
    aliases: tuple[tuple[AliasNamespace, str], ...]


@dataclass(frozen=True, slots=True)
class SyncSummary:
    """Result summary of an incremental local-to-store sync pass."""

    scanned: int
    uploaded: int
    updated: int
    unchanged: int
    failed: int


def _encode_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")


def _sql_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    return value


def _t3_tables_for_db(db: sqlite3.Connection) -> tuple[str, ...]:
    names: list[str] = []
    for (name,) in db.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name"
    ):
        cols = {
            r[1] for r in db.execute("SELECT * FROM pragma_table_xinfo(?)", (name,))
        }
        if "thread_id" in cols:
            names.append(name)
    if not {_THREADS, _MESSAGES, _TURNS} <= set(names):
        raise StoreError("T3 SQLite database missing required projection tables")
    return tuple(names)


def _fetch_t3_rows(
    db: sqlite3.Connection, table: str, thread_id: str
) -> list[dict[str, Any]]:
    quoted = '"' + table.replace('"', '""') + '"'
    query = f"SELECT * FROM main.{quoted} WHERE thread_id COLLATE BINARY = ?1"
    if table == _TASKS:
        query += " OR child_thread_id COLLATE BINARY = ?1"
    cur = db.execute(query, (thread_id,))
    cols = [desc[0] for desc in cur.description]
    rows = [dict(zip(cols, map(_sql_value, r), strict=True)) for r in cur]
    if table == _TURNS:
        rows.sort(key=lambda r: (r["ordinal"], r["turn_item_id"]))
    elif table == _MESSAGES:
        rows.sort(key=lambda r: (r["created_at"], r["message_id"]))
    else:
        rows.sort(key=_encode_json_bytes)
    return rows


def _discover_chat_aliases(chat_data_dir: Path | None) -> dict[str, set[str]]:
    if chat_data_dir is None:
        return {}
    subs_path = chat_data_dir / "router" / "subscriptions.json"
    if not subs_path.is_file():
        return {}
    try:
        raw = json.loads(subs_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    rows = raw.get("rows", []) if isinstance(raw, dict) else []
    mapping: dict[str, set[str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        tid = row.get("thread_id")
        sid = row.get("session_id")
        if isinstance(tid, str) and tid and isinstance(sid, str) and sid:
            mapping.setdefault(sid, set()).add(tid)
    return mapping


@contextmanager
def _open_t3_snapshot(
    state_db: Path,
) -> Generator[tuple[sqlite3.Connection, tuple[str, ...]]]:
    if not state_db.is_file():
        raise StoreConfigError(f"T3 database not found: {state_db}")
    with tempfile.TemporaryDirectory(prefix="agentkit-store-t3-") as tmpdir:
        snap = Path(tmpdir) / "statev2.sqlite"
        src_uri = state_db.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(src_uri, uri=True, timeout=15.0)) as src:
            src.execute("PRAGMA query_only=ON")
            with closing(sqlite3.connect(str(snap))) as dst:
                src.backup(dst)
        snap_uri = snap.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(snap_uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            yield db, _t3_tables_for_db(db)


def _t3_content_hash(
    thread_id: str,
    tables: dict[str, list[dict[str, Any]]],
    extra_aliases: Sequence[tuple[AliasNamespace, str]] = (),
) -> str:
    return hashlib.sha256(
        _encode_json_bytes(
            {
                "thread_id": thread_id,
                "tables": tables,
                "extra_aliases": [list(pair) for pair in extra_aliases],
            }
        )
    ).hexdigest()


def _build_t3_packed(
    thread_id: str,
    tables: dict[str, list[dict[str, Any]]],
    *,
    extra_aliases: Sequence[tuple[AliasNamespace, str]] = (),
    source_host: str | None = None,
) -> PackedSession:
    native_pairs = sorted(extract_t3_aliases(tables, thread_id))
    metadata = {
        "aliases": [list(pair) for pair in native_pairs],
        "gaps": ["attachments"],
        "snapshot": utc_now_iso(),
    }
    raw = (
        _encode_json_bytes(
            {
                "format": "t3thread1",
                "thread_id": thread_id,
                "version": 1,
                "metadata": metadata,
                "tables": tables,
            }
        )
        + b"\n"
    )
    aliases: list[tuple[AliasNamespace, str]] = [("t3", thread_id), *extra_aliases]
    for driver, native_id in native_pairs:
        ns = _DRIVER_TO_NAMESPACE.get(driver)
        if ns is not None and native_id:
            aliases.append((ns, native_id))
    return PackedSession(
        payload=raw,
        filename=f"{thread_id}.t3thread1.json",
        content_type="application/json",
        meta={
            "format": "t3thread1",
            "provider": "t3",
            "thread_id": thread_id,
            "source_host": source_host or socket.gethostname(),
        },
        aliases=tuple(dict.fromkeys(aliases)),
    )


def pack_t3_thread(
    state_db: Path,
    thread_id: str,
    *,
    extra_aliases: Sequence[tuple[AliasNamespace, str]] = (),
    source_host: str | None = None,
) -> PackedSession:
    """Pack one live T3 thread from `statev2.sqlite` into a `t3thread1` payload."""
    with _open_t3_snapshot(state_db) as (db, table_names):
        tables = {t: _fetch_t3_rows(db, t, thread_id) for t in table_names}
    if len(tables[_THREADS]) != 1:
        raise StoreError(f"T3 thread not found in {state_db}: {thread_id}")
    return _build_t3_packed(
        thread_id,
        tables,
        extra_aliases=extra_aliases,
        source_host=source_host,
    )


def _pack_jsonl_bytes(
    resolved: Path,
    raw: bytes,
    *,
    extra_aliases: Sequence[tuple[AliasNamespace, str]] = (),
    source_host: str | None = None,
) -> PackedSession:
    _events, provider, _total_lines = decode_transcript_bytes_with_meta(
        raw, path=resolved
    )
    h8 = header_hash8_bytes(raw)
    aliases: list[tuple[AliasNamespace, str]] = [("file_hash8", h8), *extra_aliases]
    sid: str | None = None
    stem_match = _UUID_RE.search(resolved.stem)
    if stem_match:
        sid = stem_match.group(1)
    elif provider == "antigravity" and len(resolved.parents) >= 3:
        dir_match = _UUID_RE.fullmatch(resolved.parents[2].name)
        if dir_match:
            sid = dir_match.group(1)
    provider_ns = _DRIVER_TO_NAMESPACE.get(provider or "")
    if provider_ns is not None and sid:
        aliases.append((provider_ns, sid))
    return PackedSession(
        payload=raw,
        filename=resolved.name,
        content_type="application/x-ndjson",
        meta={
            "format": "jsonl",
            "provider": provider or "unknown",
            "session_id": sid,
            "file_hash8": h8,
            "source_host": source_host or socket.gethostname(),
        },
        aliases=tuple(dict.fromkeys(aliases)),
    )


def pack_jsonl_file(
    path: Path,
    *,
    extra_aliases: Sequence[tuple[AliasNamespace, str]] = (),
    source_host: str | None = None,
) -> PackedSession:
    """Pack a standalone Claude, Codex, or Antigravity JSONL transcript file."""
    expanded = path.expanduser()
    if expanded.is_symlink() or not expanded.is_file():
        raise StoreConfigError(f"transcript file not found: {path}")
    resolved = expanded.resolve()
    return _pack_jsonl_bytes(
        resolved,
        resolved.read_bytes(),
        extra_aliases=extra_aliases,
        source_host=source_host,
    )


class _SyncLedger:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        self._data: dict[str, dict[str, Any]] = {}
        if self._path.is_file():
            try:
                loaded = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except (OSError, ValueError):
                self._data = {}

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self._data.get(key)
        return entry if isinstance(entry, dict) else None

    def set(self, key: str, *, artifact_id: str, sha256: str) -> None:
        self._data[key] = {
            "artifact_id": artifact_id,
            "sha256": sha256,
            "updated_at": utc_now_iso(),
        }

    def save(self) -> None:
        payload = (json.dumps(self._data, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        atomic_write_bytes(self._path, payload, mode=0o600)


def _discover_jsonl_files(roots: Sequence[Path]) -> list[Path]:
    return [
        path.resolve()
        for path in find_transcript_candidates(roots, filename_contains=".jsonl")
        if path.suffix == ".jsonl"
        and not (
            path.name == "transcript.jsonl"
            and path.with_name("transcript_full.jsonl").is_file()
        )
    ]


def _sync_entry(
    client: StoreClient,
    ledger: _SyncLedger,
    local_key: str,
    content_hash: str,
    build_packed: Callable[[], PackedSession],
) -> str:
    scoped_key = f"{client.scope_key}|{local_key}"
    prev = ledger.get(scoped_key)
    if prev is not None and prev.get("sha256") == content_hash:
        return "unchanged"
    packed = build_packed()
    prev_id = prev["artifact_id"] if prev else None
    resp = client.put_bytes(
        packed.payload,
        kind="transcript",
        filename=packed.filename,
        content_type=packed.content_type,
        meta=packed.meta,
        aliases=packed.aliases,
        artifact_id=prev_id,
    )
    ledger.set(scoped_key, artifact_id=resp["id"], sha256=content_hash)
    return "updated" if prev_id else "uploaded"


def sync_local_sessions(
    client: StoreClient,
    *,
    ledger_path: Path,
    t3_state_db: Path | None = None,
    transcript_roots: Sequence[Path] = (),
    chat_data_dir: Path | None = None,
    source_host: str | None = None,
) -> SyncSummary:
    """Incrementally push updated local T3 threads and CLI JSONL sessions to the store."""
    ledger = _SyncLedger(ledger_path)
    chat_map = _discover_chat_aliases(chat_data_dir)
    counts = {"scanned": 0, "uploaded": 0, "updated": 0, "unchanged": 0, "failed": 0}

    if t3_state_db is not None and t3_state_db.is_file():
        with _open_t3_snapshot(t3_state_db) as (db, table_names):
            thread_ids = [
                r[0]
                for r in db.execute(
                    f"SELECT thread_id FROM {_THREADS} ORDER BY updated_at DESC"
                )
            ]
            for tid in thread_ids:
                counts["scanned"] += 1
                try:
                    tables = {t: _fetch_t3_rows(db, t, tid) for t in table_names}
                    extra: list[tuple[AliasNamespace, str]] = [
                        ("chat", cid) for cid in sorted(chat_map.get(tid, ()))
                    ]
                    outcome = _sync_entry(
                        client,
                        ledger,
                        f"t3:{tid}",
                        _t3_content_hash(tid, tables, extra),
                        partial(
                            _build_t3_packed,
                            tid,
                            tables,
                            extra_aliases=extra,
                            source_host=source_host,
                        ),
                    )
                    counts[outcome] += 1
                except (
                    StoreError,
                    OSError,
                    sqlite3.Error,
                    ValueError,
                    KeyError,
                    TypeError,
                    SessionViewError,
                    ConfigError,
                ) as exc:
                    _log.warning("failed to sync T3 thread %s: %s", tid, exc)
                    counts["failed"] += 1

    for fpath in _discover_jsonl_files(transcript_roots):
        counts["scanned"] += 1
        try:
            raw = fpath.read_bytes()
            if not raw.strip():
                counts["unchanged"] += 1
                continue
            outcome = _sync_entry(
                client,
                ledger,
                f"file:{fpath}",
                hashlib.sha256(raw).hexdigest(),
                partial(_pack_jsonl_bytes, fpath, raw, source_host=source_host),
            )
            counts[outcome] += 1
        except (
            StoreError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            SessionViewError,
            ConfigError,
        ) as exc:
            _log.warning("failed to sync JSONL %s: %s", fpath, exc)
            counts["failed"] += 1

    ledger.save()
    return SyncSummary(**counts)
