"""Local SQLite catalog, bounded hot cache, and cold-archive sync."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import shutil
import sqlite3
import tempfile
import threading
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from agentkit.store._archive import ColdArchive
from agentkit.store._types import Artifact, StoreError, SyncResult

_CHUNK_SIZE = 64 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    content_type TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


@contextlib.contextmanager
def _exclusive_lock(
    thread_lock: threading.Lock,
    lock_path: Path,
) -> Generator[None]:
    with thread_lock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def restore_catalog(data_dir: Path, cold_archive: ColdArchive) -> int:
    """Download catalog.sqlite3 from cold_archive into an empty data_dir and return row count."""
    db_path = data_dir / "catalog.sqlite3"
    if db_path.exists():
        raise StoreError(f"catalog already exists at {db_path}")
    tmp_dir = data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".restore-", dir=tmp_dir)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cold_archive.get_catalog(tmp_path)
        conn = sqlite3.connect(tmp_path, timeout=5.0)
        try:
            row = conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()
        except sqlite3.Error as exc:
            raise StoreError(f"invalid restored catalog: {exc}") from exc
        finally:
            conn.close()
        os.replace(tmp_path, db_path)
        assert row is not None
        return int(row[0])
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class StagedBlob:
    """Temporary uploaded blob awaiting commit into the local store."""

    path: Path
    size: int
    sha256: str


class LocalStore:
    """Thread- and process-safe artifact catalog with bounded hot cache and optional cold archive."""

    def __init__(
        self,
        data_dir: Path,
        *,
        cold_archive: ColdArchive | None = None,
        max_cache_bytes: int | None = None,
    ) -> None:
        if max_cache_bytes is not None and max_cache_bytes < 0:
            raise StoreError("max_cache_bytes must be non-negative")
        self.data_dir = data_dir
        self.blobs_dir = data_dir / "blobs"
        self.tmp_dir = data_dir / "tmp"
        self.db_path = data_dir / "catalog.sqlite3"
        self.cold_archive = cold_archive
        self.max_cache_bytes = max_cache_bytes
        self._lock = threading.Lock()
        self._sync_thread_lock = threading.Lock()
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        with self._store_lock(), self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(_SCHEMA)
            conn.commit()

    @contextlib.contextmanager
    def _store_lock(self) -> Generator[None]:
        with _exclusive_lock(self._lock, self.data_dir / ".store.lock"):
            yield

    @contextlib.contextmanager
    def _sync_lock(self) -> Generator[None]:
        with _exclusive_lock(self._sync_thread_lock, self.data_dir / ".sync.lock"):
            yield

    @contextlib.contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        try:
            yield conn
        finally:
            conn.close()

    def blob_path(self, sha256: str) -> Path:
        """Return the on-disk content-addressed path for sha256."""
        return self.blobs_dir / sha256[:2] / sha256

    def get_artifact(self, artifact_id: str) -> Artifact | None:
        """Fetch artifact metadata by ID, or return None if absent."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT artifact_id, owner, size, sha256, content_type, created_at "
                "FROM artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return None
        return Artifact(
            artifact_id=row[0],
            owner=row[1],
            size=row[2],
            sha256=row[3],
            content_type=row[4],
            created_at=row[5],
        )

    def _fetch_cold_blob(self, sha256: str) -> BinaryIO:
        if self.cold_archive is None:
            raise StoreError(f"missing local blob {sha256}")
        fd, tmp_name = tempfile.mkstemp(prefix=".fetch-", dir=self.tmp_dir)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            self.cold_archive.get_blob(sha256, tmp_path)
            if _file_sha256(tmp_path) != sha256:
                raise StoreError(f"cold archive blob checksum mismatch for {sha256}")
            with self._store_lock():
                dest = self.blob_path(sha256)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    os.replace(tmp_path, dest)
                handle = dest.open("rb")
                os.utime(handle.fileno(), None)
                return handle
        finally:
            tmp_path.unlink(missing_ok=True)

    def open_artifact(self, artifact_id: str) -> tuple[Artifact, BinaryIO] | None:
        """Fetch metadata and open the matching blob handle, fetching from cold storage on miss."""
        with self._store_lock():
            artifact = self.get_artifact(artifact_id)
            if artifact is None:
                return None
            dest = self.blob_path(artifact.sha256)
            if dest.is_file():
                handle = dest.open("rb")
                os.utime(handle.fileno(), None)
                return artifact, handle
        return artifact, self._fetch_cold_blob(artifact.sha256)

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

    def put_artifact(
        self,
        artifact_id: str,
        owner: str,
        content_type: str,
        staged: StagedBlob,
    ) -> Artifact:
        """Store staged by content hash, commit the catalog row, and prune unreferenced blobs."""
        dest = self.blob_path(staged.sha256)
        now = _utc_now()
        with self._store_lock():
            dest.parent.mkdir(parents=True, exist_ok=True)
            created_blob = not dest.exists()
            if created_blob:
                os.replace(staged.path, dest)
            else:
                os.utime(dest, None)
            try:
                with self._connect() as conn:
                    prev = conn.execute(
                        "SELECT sha256 FROM artifacts WHERE artifact_id = ?",
                        (artifact_id,),
                    ).fetchone()
                    old_sha256 = prev[0] if prev is not None else None
                    row = conn.execute(
                        "INSERT INTO artifacts "
                        "(artifact_id, owner, size, sha256, content_type, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(artifact_id) DO UPDATE SET "
                        "size = excluded.size, "
                        "sha256 = excluded.sha256, "
                        "content_type = excluded.content_type "
                        "RETURNING owner, created_at",
                        (
                            artifact_id,
                            owner,
                            staged.size,
                            staged.sha256,
                            content_type,
                            now,
                        ),
                    ).fetchone()
                    stale = (
                        old_sha256 is not None
                        and old_sha256 != staged.sha256
                        and conn.execute(
                            "SELECT 1 FROM artifacts WHERE sha256 = ? LIMIT 1",
                            (old_sha256,),
                        ).fetchone()
                        is None
                    )
                    conn.commit()
            except BaseException:
                if created_blob:
                    dest.unlink(missing_ok=True)
                raise
            if stale and old_sha256 is not None:
                self.blob_path(old_sha256).unlink(missing_ok=True)
        assert row is not None
        return Artifact(
            artifact_id=artifact_id,
            owner=row[0],
            size=staged.size,
            sha256=staged.sha256,
            content_type=content_type,
            created_at=row[1],
        )

    def _evict_cached_blobs(self, archived: set[str]) -> tuple[int, int, int]:
        entries: list[tuple[int, str, int, Path]] = []
        for shard in self.blobs_dir.iterdir():
            if not shard.is_dir():
                continue
            for entry in shard.iterdir():
                if not entry.is_file():
                    continue
                st = entry.stat()
                entries.append((st.st_mtime_ns, entry.name, st.st_size, entry))
        total_bytes = sum(size for _, _, size, _ in entries)
        if self.max_cache_bytes is None or total_bytes <= self.max_cache_bytes:
            return 0, 0, total_bytes
        entries.sort(key=lambda item: (item[0], item[1]))
        evicted_blobs = 0
        evicted_bytes = 0
        for _, sha256, size, path in entries:
            if total_bytes <= self.max_cache_bytes:
                break
            if sha256 not in archived:
                continue
            path.unlink(missing_ok=True)
            total_bytes -= size
            evicted_blobs += 1
            evicted_bytes += size
        return evicted_blobs, evicted_bytes, total_bytes

    def sync_cold(self) -> SyncResult:
        """Upload unarchived snapshot blobs and catalog backup, then evict excess archived cache."""
        if self.cold_archive is None:
            raise StoreError("cold archive is not configured")
        with self._sync_lock():
            archived = self.cold_archive.list_blobs()
            sync_dir = Path(tempfile.mkdtemp(prefix=".sync-", dir=self.tmp_dir))
            try:
                catalog_snap = sync_dir / "catalog.sqlite3"
                with self._store_lock(), self._connect() as conn:
                    dst = sqlite3.connect(catalog_snap)
                    try:
                        conn.backup(dst)
                    finally:
                        dst.close()
                    rows = conn.execute(
                        "SELECT DISTINCT sha256 FROM artifacts"
                    ).fetchall()
                    pending = sorted({row[0] for row in rows} - archived)
                    for sha256 in pending:
                        src = self.blob_path(sha256)
                        if not src.is_file():
                            raise StoreError(f"missing local blob {sha256}")
                        os.link(src, sync_dir / sha256)
                for sha256 in pending:
                    self.cold_archive.put_blob(sha256, sync_dir / sha256)
                    archived.add(sha256)
                self.cold_archive.put_catalog(catalog_snap)
                with self._store_lock():
                    evicted_blobs, evicted_bytes, cached_bytes = (
                        self._evict_cached_blobs(archived)
                    )
                return SyncResult(
                    uploaded_blobs=len(pending),
                    evicted_blobs=evicted_blobs,
                    evicted_bytes=evicted_bytes,
                    cached_bytes=cached_bytes,
                )
            finally:
                shutil.rmtree(sync_dir, ignore_errors=True)
