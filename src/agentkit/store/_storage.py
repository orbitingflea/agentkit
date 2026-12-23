"""Local SQLite catalog and content-addressed filesystem blob storage primitive."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import secrets
import shutil
import sqlite3
import tempfile
from collections.abc import Callable, Collection, Generator, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from agentkit.store._archive import ResticArchive, blob_relpath
from agentkit.store._core import ask
from agentkit.store._types import (
    AliasConflictError,
    Artifact,
    ArtifactNotFoundError,
    ArtifactOwnershipError,
    ArtifactPreconditionError,
    StoreError,
    StoreValidationError,
    SyncResult,
    normalize_aliases,
    validate_alias,
)

_CHUNK_SIZE = 64 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    content_type TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifact_aliases (
    alias TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_artifact_aliases_artifact_id
    ON artifact_aliases(artifact_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_sha256 ON artifacts(sha256);
"""

_FACTS = """
SELECT t.artifact_id, t.owner, t.sha256, t.content_type, EXISTS (
    SELECT 1 FROM artifacts AS o
    WHERE o.sha256 = t.sha256 AND o.artifact_id != t.artifact_id
)
FROM artifacts AS t
"""


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class StagedBlob:
    """Temporary uploaded blob awaiting commit into the local store."""

    path: Path
    size: int
    sha256: str


class LocalStore:
    """Thread-safe local artifact catalog backed by SQLite and content-addressed blobs."""

    def __init__(
        self,
        data_dir: Path,
        *,
        cold_archive: ResticArchive | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.blobs_dir = data_dir / "blobs"
        self.tmp_dir = data_dir / "tmp"
        self.db_path = data_dir / "catalog.sqlite3"
        self.cold_archive = cold_archive
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)

    @contextlib.contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
        finally:
            conn.close()

    def blob_path(self, sha256: str) -> Path:
        """Return the on-disk content-addressed path for sha256."""
        return self.data_dir / blob_relpath(sha256)

    def _fetch_artifact(
        self, conn: sqlite3.Connection, artifact_id: str
    ) -> Artifact | None:
        rows = conn.execute(
            "SELECT t.artifact_id, t.owner, t.size, t.sha256, "
            "t.content_type, t.created_at, a.alias "
            "FROM artifacts AS t "
            "LEFT JOIN artifact_aliases AS a ON a.artifact_id = t.artifact_id "
            "WHERE t.artifact_id = ? ORDER BY a.alias",
            (artifact_id,),
        ).fetchall()
        if not rows:
            return None
        first = rows[0]
        return Artifact(
            artifact_id=first[0],
            owner=first[1],
            size=first[2],
            sha256=first[3],
            content_type=first[4],
            created_at=first[5],
            aliases=tuple(row[6] for row in rows if row[6] is not None),
        )

    def _insert_aliases(
        self, conn: sqlite3.Connection, artifact_id: str, aliases: tuple[str, ...]
    ) -> None:
        if aliases:
            conn.executemany(
                "INSERT INTO artifact_aliases (alias, artifact_id) VALUES (?, ?) "
                "ON CONFLICT(alias) DO UPDATE SET artifact_id = excluded.artifact_id "
                "WHERE artifact_aliases.artifact_id != excluded.artifact_id",
                [(alias, artifact_id) for alias in aliases],
            )

    def _facts(
        self, conn: sqlite3.Connection, condition: str, value: str
    ) -> tuple[str, ...]:
        row = conn.execute(f"{_FACTS} {condition}", (value,)).fetchone()
        return () if row is None else tuple(map(str, row))

    def _decide(
        self,
        conn: sqlite3.Connection,
        question: tuple[str, ...],
        owner: str,
        target: tuple[str, ...],
        names: Iterable[tuple[str, str]] = (),
    ) -> list[str]:
        """Ask what a request may change, with the catalog facts that it touches."""
        by_alias = (
            "JOIN artifact_aliases AS a ON a.artifact_id = t.artifact_id "
            "WHERE a.alias = ?"
        )
        answer = ask(
            [
                question,
                (owner,),
                target,
                *(
                    (kind, alias, *self._facts(conn, by_alias, alias))
                    for kind, alias in names
                ),
            ]
        )
        match answer:
            case ["refused", "missing"]:
                raise ArtifactNotFoundError("artifact not found")
            case ["refused", "foreign"]:
                raise ArtifactOwnershipError("artifact belongs to another owner")
            case ["refused", "foreign", alias]:
                raise ArtifactOwnershipError(
                    f"alias {alias!r} belongs to another owner"
                )
            case ["refused", "conflict"]:
                raise AliasConflictError(
                    "aliases map to multiple artifacts"
                    if target[0] == "named"
                    else "alias is already bound to a different artifact"
                )
            case ["refused", "wrong_type"]:
                raise ArtifactPreconditionError("content type does not match")
            case ["refused", "id_taken"]:
                raise StoreError("the new artifact ID is already in use")
            case ["insert"] | ["bind" | "replace", _] | ["replace", _, _]:
                return answer
            case _:
                raise StoreError(f"unknown answer from the store program: {answer}")

    def _exact(self, conn: sqlite3.Connection, artifact_id: str) -> tuple[str, ...]:
        return ("exact", *self._facts(conn, "WHERE t.artifact_id = ?", artifact_id))

    def verify_artifact_owner(self, artifact_id: str, owner: str) -> None:
        """Verify that artifact_id exists and belongs to owner."""
        with self._connect() as conn:
            self._decide(conn, ("bind",), owner, self._exact(conn, artifact_id))

    def get_artifact(self, artifact_id: str) -> Artifact | None:
        """Fetch artifact metadata by ID, or return None if absent."""
        with self._connect() as conn:
            return self._fetch_artifact(conn, artifact_id)

    def get_artifact_by_alias(self, alias: str) -> Artifact | None:
        """Resolve an external alias to its artifact metadata, or return None if absent."""
        canonical = validate_alias(alias)
        with self._connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT artifact_id FROM artifact_aliases WHERE alias = ?",
                (canonical,),
            ).fetchone()
            return None if row is None else self._fetch_artifact(conn, row[0])

    @contextlib.contextmanager
    def _file_lock(self, name: str) -> Generator[None]:
        lock_path = self.data_dir / name
        with lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _open_resolved(
        self, lookup: Callable[[], Artifact | None]
    ) -> tuple[Artifact, BinaryIO] | None:
        with self._file_lock(".store.lock"):
            artifact = lookup()
            if artifact is None:
                return None
            try:
                return artifact, self.blob_path(artifact.sha256).open("rb")
            except FileNotFoundError:
                if self.cold_archive is None:
                    raise
        return artifact, self._fetch_cold_blob(artifact.sha256)

    def open_artifact(self, artifact_id: str) -> tuple[Artifact, BinaryIO] | None:
        """Fetch metadata and open the matching blob handle, fetching from cold storage if needed."""
        return self._open_resolved(lambda: self.get_artifact(artifact_id))

    def open_artifact_by_alias(self, alias: str) -> tuple[Artifact, BinaryIO] | None:
        """Resolve alias and open the matching blob handle, fetching from cold storage if needed."""
        return self._open_resolved(lambda: self.get_artifact_by_alias(alias))

    def _restore_verified(
        self, blobs: Collection[str], target: Path, *, cache_dir: Path | None = None
    ) -> None:
        assert self.cold_archive is not None
        self.cold_archive.restore(blobs, target, cache_dir=cache_dir)
        for sha256 in blobs:
            if _sha256_file(target / blob_relpath(sha256)) != sha256:
                raise StoreError(f"cold blob integrity mismatch for {sha256}")

    def _fetch_cold_blob(self, sha256: str) -> BinaryIO:
        with tempfile.TemporaryDirectory(prefix=".cold-", dir=self.tmp_dir) as tmp:
            self._restore_verified([sha256], Path(tmp))
            restored = Path(tmp) / blob_relpath(sha256)
            restored.touch()
            dest = self.blob_path(sha256)
            dest.parent.mkdir(parents=True, exist_ok=True)
            handle = restored.open("rb")
            try:
                os.replace(restored, dest)
            except BaseException:
                handle.close()
                raise
            return handle

    @contextlib.contextmanager
    def _sync_workspace(self) -> Generator[Path]:
        sync_dir = self.tmp_dir / ".sync"
        shutil.rmtree(sync_dir, ignore_errors=True)
        sync_dir.mkdir()
        try:
            yield sync_dir
        finally:
            shutil.rmtree(sync_dir, ignore_errors=True)

    def _snapshot_for_sync(
        self,
        root: Path,
        archived: Collection[str],
    ) -> tuple[int, int]:
        snap_path = root / "catalog.sqlite3"
        with self._file_lock(".store.lock"):
            with self._connect() as src:
                dst = sqlite3.connect(snap_path)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
            referenced = self._read_snapshot_blobs(snap_path)
            pending = referenced.difference(archived)
            for sha256 in pending:
                pinned = root / blob_relpath(sha256)
                pinned.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(self.blob_path(sha256), pinned)
                except FileNotFoundError as exc:
                    raise StoreError(
                        f"missing local blob for snapshot: {sha256}"
                    ) from exc
        return len(pending), len(referenced) - len(pending)

    def _read_snapshot_blobs(self, snapshot_path: Path) -> set[str]:
        conn = sqlite3.connect(snapshot_path)
        try:
            rows = conn.execute("SELECT DISTINCT sha256 FROM artifacts").fetchall()
        finally:
            conn.close()
        return {row[0] for row in rows}

    def _evict_hot_cache(
        self,
        max_cache_bytes: int | None,
        workspace: Path,
    ) -> tuple[int, int]:
        assert self.cold_archive is not None
        if max_cache_bytes is None:
            return 0, 0
        total_bytes = 0
        blobs: list[tuple[int, str, int]] = []
        for path in self.blobs_dir.glob("*/*"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            total_bytes += stat.st_size
            blobs.append((stat.st_mtime_ns, path.name, stat.st_size))
        if total_bytes <= max_cache_bytes:
            return 0, 0
        archived = self.cold_archive.list_blobs()
        excess = total_bytes - max_cache_bytes * 7 // 8
        batch: dict[str, int] = {}
        for _mtime_ns, sha256, size in sorted(blobs):
            if excess <= 0:
                break
            if sha256 in archived:
                batch[sha256] = size
                excess -= size
        self._restore_verified(
            batch, workspace / "readback", cache_dir=workspace / "restic-cache"
        )
        for sha256 in batch:
            self.blob_path(sha256).unlink(missing_ok=True)
        return len(batch), sum(batch.values())

    def sync_cold(self, *, max_cache_bytes: int | None = None) -> SyncResult:
        """Archive new blobs with the catalog, then evict blobs verified by read-back."""
        if self.cold_archive is None:
            raise StoreError("cold archive is not configured")
        if max_cache_bytes is not None and max_cache_bytes < 0:
            raise StoreError("max_cache_bytes must be non-negative")
        with self._file_lock(".sync.lock"), self._sync_workspace() as sync_dir:
            root = sync_dir / "snapshot"
            root.mkdir()
            uploaded, skipped = self._snapshot_for_sync(
                root, self.cold_archive.list_blobs()
            )
            self.cold_archive.backup(root)
            evicted_blobs, evicted_bytes = self._evict_hot_cache(
                max_cache_bytes, sync_dir
            )
        return SyncResult(
            uploaded_blobs=uploaded,
            skipped_blobs=skipped,
            evicted_blobs=evicted_blobs,
            evicted_bytes=evicted_bytes,
        )

    @contextlib.contextmanager
    def stage_upload(
        self,
        read_chunk: Callable[[int], bytes],
    ) -> Generator[StagedBlob]:
        """Stream bytes into a temporary file, yielding its size and SHA-256."""
        fd, tmp_name = tempfile.mkstemp(prefix=".stage-", dir=self.tmp_dir)
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(fd, "wb") as handle:
                while True:
                    chunk = read_chunk(_CHUNK_SIZE)
                    if not chunk:
                        break
                    size += len(chunk)
                    hasher.update(chunk)
                    handle.write(chunk)
                handle.flush()
            yield StagedBlob(path=tmp_path, size=size, sha256=hasher.hexdigest())
        finally:
            tmp_path.unlink(missing_ok=True)

    def _commit_artifact(
        self,
        owner: str,
        content_type: str,
        staged: StagedBlob,
        find_target: Callable[[sqlite3.Connection], tuple[str, ...]],
        aliases: Sequence[str],
        move_aliases: Sequence[str] = (),
    ) -> Artifact:
        norm = normalize_aliases((*aliases, *move_aliases))
        moving = set(move_aliases)
        dest = self.blob_path(staged.sha256)
        with self._file_lock(".store.lock"), self._connect() as conn:
            artifact_id = secrets.token_hex(16)
            is_taken = bool(self._facts(conn, "WHERE t.artifact_id = ?", artifact_id))
            change = self._decide(
                conn,
                ("write", staged.sha256, str(int(is_taken))),
                owner,
                find_target(conn),
                [("moving" if alias in moving else "fixed", alias) for alias in norm],
            )
            stale: list[str] = []
            if change != ["insert"]:
                _, artifact_id, *stale = change
            dest.parent.mkdir(parents=True, exist_ok=True)
            created_blob = not dest.exists()
            if created_blob:
                os.replace(staged.path, dest)
            try:
                if change == ["insert"]:
                    conn.execute(
                        "INSERT INTO artifacts "
                        "(size, sha256, content_type, artifact_id, owner, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            staged.size,
                            staged.sha256,
                            content_type,
                            artifact_id,
                            owner,
                            _utc_now(),
                        ),
                    )
                else:
                    conn.execute(
                        "UPDATE artifacts SET size = ?, sha256 = ?, content_type = ? "
                        "WHERE artifact_id = ?",
                        (staged.size, staged.sha256, content_type, artifact_id),
                    )
                self._insert_aliases(conn, artifact_id, norm)
                artifact = self._fetch_artifact(conn, artifact_id)
                conn.commit()
            except BaseException:
                if created_blob:
                    dest.unlink(missing_ok=True)
                raise
            for sha256 in stale:
                self.blob_path(sha256).unlink(missing_ok=True)
        assert artifact is not None
        return artifact

    def create_artifact(
        self,
        owner: str,
        content_type: str,
        staged: StagedBlob,
        *,
        aliases: Sequence[str] = (),
    ) -> Artifact:
        """Create a new artifact with a fresh random ID and optional external aliases."""
        return self._commit_artifact(
            owner, content_type, staged, lambda _conn: ("new",), aliases
        )

    def replace_artifact(
        self,
        artifact_id: str,
        owner: str,
        content_type: str,
        staged: StagedBlob,
        *,
        aliases: Sequence[str] = (),
    ) -> Artifact:
        """Overwrite an existing artifact owned by owner and optionally bind aliases."""
        return self._commit_artifact(
            owner,
            content_type,
            staged,
            lambda conn: self._exact(conn, artifact_id),
            aliases,
        )

    def upsert_by_aliases(
        self,
        owner: str,
        content_type: str,
        staged: StagedBlob,
        aliases: Sequence[str],
        *,
        if_content_type: str | None = None,
        move_aliases: Sequence[str] = (),
    ) -> Artifact:
        """Resolve by fixed aliases only, then move owned aliases in the same commit."""
        if not aliases:
            raise StoreValidationError("at least one alias is required")
        if not set(aliases).isdisjoint(move_aliases):
            raise StoreValidationError("an alias cannot be both fixed and movable")
        expected = () if if_content_type is None else (if_content_type,)
        return self._commit_artifact(
            owner,
            content_type,
            staged,
            lambda _conn: ("named", *expected),
            aliases,
            move_aliases,
        )

    def bind_aliases(
        self, artifact_id: str, owner: str, aliases: Sequence[str]
    ) -> Artifact:
        """Bind additional external aliases to an existing artifact owned by owner."""
        norm = normalize_aliases(aliases)
        if not norm:
            raise StoreValidationError("at least one alias is required")
        with self._file_lock(".store.lock"), self._connect() as conn:
            self._decide(
                conn,
                ("bind",),
                owner,
                self._exact(conn, artifact_id),
                [("fixed", alias) for alias in norm],
            )
            self._insert_aliases(conn, artifact_id, norm)
            artifact = self._fetch_artifact(conn, artifact_id)
            conn.commit()
        assert artifact is not None
        return artifact
