"""SQLite WAL catalog for artifacts, external aliases, and principal tokens."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from agentkit.store._errors import (
    StoreConflictError,
    StoreForbiddenError,
    StoreNotFoundError,
)
from agentkit.store._models import (
    ARTIFACT_ID_RE,
    AliasNamespace,
    Artifact,
    ArtifactAlias,
    ArtifactKind,
    TokenRecord,
    sanitize_filename,
    utc_now_iso,
    validate_aliases,
    validate_artifact_id,
    validate_content_type,
    validate_external_id,
    validate_kind,
    validate_meta,
    validate_namespace,
    validate_principal,
)
from agentkit.store._tokens import TokenStore

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    owner TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_type TEXT NOT NULL,
    filename TEXT,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    meta_json TEXT NOT NULL,
    cache_path TEXT,
    cold_key TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_lru
    ON artifacts (last_accessed_at ASC);

CREATE INDEX IF NOT EXISTS idx_artifacts_owner
    ON artifacts (owner, updated_at DESC);

CREATE TABLE IF NOT EXISTS artifact_aliases (
    namespace TEXT NOT NULL,
    external_id TEXT NOT NULL,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE CASCADE,
    owner TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (namespace, external_id, artifact_id)
);

CREATE INDEX IF NOT EXISTS idx_aliases_lookup
    ON artifact_aliases (namespace, external_id);

CREATE INDEX IF NOT EXISTS idx_aliases_ext
    ON artifact_aliases (external_id);

CREATE INDEX IF NOT EXISTS idx_aliases_artifact
    ON artifact_aliases (artifact_id);

CREATE TABLE IF NOT EXISTS tokens (
    token_hash TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    role TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_used_at TEXT,
    revoked_at TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_tokens_active_principal
    ON tokens (principal) WHERE revoked_at IS NULL;
"""


class StoreDB:
    """Thread-safe SQLite catalog backing the artifact and transcript gateway."""

    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._lock = threading.RLock()
        db_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        os.chmod(db_path, 0o600)
        self.tokens = TokenStore(self._connect)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(
                str(self._path),
                timeout=30.0,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute("PRAGMA foreign_keys=ON")
                yield conn
            finally:
                conn.close()

    def _row_to_alias(self, row: sqlite3.Row) -> ArtifactAlias:
        return ArtifactAlias(
            namespace=row["namespace"],
            external_id=row["external_id"],
            artifact_id=row["artifact_id"],
            owner=row["owner"],
            created_at=row["created_at"],
        )

    def _load_aliases(
        self, conn: sqlite3.Connection, artifact_id: str
    ) -> tuple[ArtifactAlias, ...]:
        rows = conn.execute(
            "SELECT namespace, external_id, artifact_id, owner, created_at "
            "FROM artifact_aliases WHERE artifact_id = ? "
            "ORDER BY namespace ASC, external_id ASC",
            (artifact_id,),
        ).fetchall()
        return tuple(self._row_to_alias(row) for row in rows)

    def _row_to_artifact(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Artifact:
        return Artifact(
            id=row["id"],
            kind=row["kind"],
            owner=row["owner"],
            version=row["version"],
            content_type=row["content_type"],
            filename=row["filename"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            meta=json.loads(row["meta_json"]),
            cache_path=row["cache_path"],
            cold_key=row["cold_key"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_accessed_at=row["last_accessed_at"],
            aliases=self._load_aliases(conn, row["id"]),
        )

    def _fetch_artifact_required(
        self, conn: sqlite3.Connection, artifact_id: str
    ) -> Artifact:
        row = conn.execute(
            "SELECT * FROM artifacts WHERE id = ?", (artifact_id,)
        ).fetchone()
        assert row is not None
        return self._row_to_artifact(conn, row)

    def _bind_aliases_tx(
        self,
        conn: sqlite3.Connection,
        artifact_id: str,
        owner: str,
        aliases: Sequence[tuple[AliasNamespace, str]],
        now: str,
    ) -> None:
        for ns, ext in aliases:
            conflict = conn.execute(
                "SELECT owner FROM artifact_aliases "
                "WHERE namespace = ? AND external_id = ? AND owner != ? LIMIT 1",
                (ns, ext, owner),
            ).fetchone()
            if conflict is not None:
                raise StoreConflictError(
                    f"alias {ns}:{ext} is already owned by another principal"
                )
            conn.execute(
                "INSERT OR IGNORE INTO artifact_aliases "
                "(namespace, external_id, artifact_id, owner, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (ns, ext, artifact_id, owner, now),
            )

    def create_artifact(
        self,
        *,
        artifact_id: str,
        kind: str,
        owner: str,
        content_type: str | None,
        filename: str | None,
        size_bytes: int,
        sha256: str,
        meta: Mapping[str, Any] | None,
        cache_path: str,
        aliases: Sequence[tuple[str, str]] = (),
    ) -> Artifact:
        aid = validate_artifact_id(artifact_id)
        akind: ArtifactKind = validate_kind(kind)
        aowner = validate_principal(owner)
        ctype = validate_content_type(content_type)
        fname = sanitize_filename(filename)
        meta_obj = validate_meta(meta)
        clean_aliases = validate_aliases(aliases)
        now = utc_now_iso()
        meta_json = json.dumps(meta_obj, ensure_ascii=False, sort_keys=True)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO artifacts "
                    "(id, kind, owner, version, content_type, filename, size_bytes, "
                    "sha256, meta_json, cache_path, cold_key, "
                    "created_at, updated_at, last_accessed_at) "
                    "VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)",
                    (
                        aid,
                        akind,
                        aowner,
                        ctype,
                        fname,
                        size_bytes,
                        sha256,
                        meta_json,
                        cache_path,
                        now,
                        now,
                        now,
                    ),
                )
                self._bind_aliases_tx(conn, aid, aowner, clean_aliases, now)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return self._fetch_artifact_required(conn, aid)

    def update_artifact(
        self,
        *,
        artifact_id: str,
        owner: str,
        expected_version: int,
        size_bytes: int,
        sha256: str,
        cache_path: str,
        content_type: str | None = None,
        filename: str | None = None,
        meta: Mapping[str, Any] | None = None,
        aliases: Sequence[tuple[str, str]] = (),
    ) -> tuple[Artifact, str | None]:
        aid = validate_artifact_id(artifact_id)
        aowner = validate_principal(owner)
        clean_aliases = validate_aliases(aliases)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM artifacts WHERE id = ? AND version = ?",
                    (aid, expected_version),
                ).fetchone()
                if existing is None:
                    raise StoreConflictError(
                        f"artifact version conflict for {aid}: expected {expected_version}"
                    )
                new_version = existing["version"] + 1
                new_ctype = (
                    validate_content_type(content_type)
                    if content_type is not None
                    else existing["content_type"]
                )
                new_fname = (
                    sanitize_filename(filename)
                    if filename is not None
                    else existing["filename"]
                )
                if meta is not None:
                    merged_meta = json.loads(existing["meta_json"])
                    merged_meta.update(validate_meta(meta))
                    new_meta_json = json.dumps(
                        merged_meta, ensure_ascii=False, sort_keys=True
                    )
                else:
                    new_meta_json = existing["meta_json"]
                old_cache_path: str | None = existing["cache_path"]
                conn.execute(
                    "UPDATE artifacts SET version = ?, content_type = ?, filename = ?, "
                    "size_bytes = ?, sha256 = ?, meta_json = ?, "
                    "cache_path = ?, cold_key = NULL, updated_at = ?, last_accessed_at = ? "
                    "WHERE id = ?",
                    (
                        new_version,
                        new_ctype,
                        new_fname,
                        size_bytes,
                        sha256,
                        new_meta_json,
                        cache_path,
                        now,
                        now,
                        aid,
                    ),
                )
                self._bind_aliases_tx(conn, aid, aowner, clean_aliases, now)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return self._fetch_artifact_required(conn, aid), old_cache_path

    def bind_aliases(
        self,
        artifact_id: str,
        owner: str,
        aliases: Sequence[tuple[str, str]],
    ) -> Artifact:
        aid = validate_artifact_id(artifact_id)
        aowner = validate_principal(owner)
        clean_aliases = validate_aliases(aliases)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT owner FROM artifacts WHERE id = ?", (aid,)
                ).fetchone()
                if existing is None:
                    raise StoreNotFoundError(f"artifact not found: {aid}")
                if existing["owner"] != aowner:
                    raise StoreForbiddenError(f"caller does not own artifact {aid}")
                self._bind_aliases_tx(conn, aid, aowner, clean_aliases, now)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return self._fetch_artifact_required(conn, aid)

    def get_artifact(self, artifact_id: str) -> Artifact | None:
        aid = validate_artifact_id(artifact_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM artifacts WHERE id = ?", (aid,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_artifact(conn, row)

    def touch_accessed(self, artifact_id: str) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE artifacts SET last_accessed_at = ? WHERE id = ?",
                (now, artifact_id),
            )

    def mark_archived(
        self,
        artifact_id: str,
        version: int,
        cold_key: str,
    ) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE artifacts SET cold_key = ? "
                    "WHERE id = ? AND version = ? AND cold_key IS NULL",
                    (cold_key, artifact_id, version),
                )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_restored(
        self,
        artifact_id: str,
        version: int,
        cache_path: str,
    ) -> bool:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE artifacts SET cache_path = ?, last_accessed_at = ? "
                    "WHERE id = ? AND version = ? AND cold_key IS NOT NULL",
                    (cache_path, now, artifact_id, version),
                )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_cold(self, artifact_id: str, version: int) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE artifacts SET cache_path = NULL "
                    "WHERE id = ? AND version = ? AND cache_path IS NOT NULL "
                    "AND cold_key IS NOT NULL",
                    (artifact_id, version),
                )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def resolve_target(
        self,
        caller: TokenRecord,
        target: str,
        *,
        namespace: str | None = None,
    ) -> tuple[Artifact, ...]:
        if ARTIFACT_ID_RE.match(target):
            found = self.get_artifact(target)
            return (found,) if found is not None else ()
        owner_filter = None if caller.role == "trusted" else caller.principal
        return self.resolve_alias(
            target,
            namespace=namespace,
            owner_filter=owner_filter,
        )

    def resolve_alias(
        self,
        external_id: str,
        *,
        namespace: str | None = None,
        owner_filter: str | None = None,
    ) -> tuple[Artifact, ...]:
        ext = validate_external_id(external_id)
        ns = validate_namespace(namespace) if namespace is not None else None
        params: list[Any] = [ext]
        clauses = ["al.external_id = ?"]
        if ns is not None:
            clauses.append("al.namespace = ?")
            params.append(ns)
        if owner_filter is not None:
            clauses.append("a.owner = ?")
            params.append(validate_principal(owner_filter))
        sql = (
            "SELECT DISTINCT a.* FROM artifacts a "
            "JOIN artifact_aliases al ON al.artifact_id = a.id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY CASE WHEN a.kind = 'transcript' THEN 0 ELSE 1 END, "
            "a.updated_at DESC, a.id ASC"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return tuple(self._row_to_artifact(conn, row) for row in rows)

    def list_hot(self) -> tuple[Artifact, ...]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM artifacts "
                "WHERE cache_path IS NOT NULL AND cold_key IS NULL "
                "ORDER BY last_accessed_at ASC, id ASC"
            ).fetchall()
            return tuple(self._row_to_artifact(conn, row) for row in rows)

    def list_synced(self) -> tuple[Artifact, ...]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM artifacts "
                "WHERE cache_path IS NOT NULL AND cold_key IS NOT NULL "
                "ORDER BY last_accessed_at ASC, id ASC"
            ).fetchall()
            return tuple(self._row_to_artifact(conn, row) for row in rows)

    def total_cached_bytes(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) AS total "
                "FROM artifacts WHERE cache_path IS NOT NULL"
            ).fetchone()
            assert row is not None
            return int(row["total"])

    def backup_to(self, dest: Path) -> None:
        dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with self._connect() as conn, closing(sqlite3.connect(str(dest))) as target:
            conn.backup(target)
