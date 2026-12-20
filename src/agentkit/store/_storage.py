"""Local SQLite catalog, bounded hot cache, and cold-archive read-through."""

from __future__ import annotations

import contextlib
import hashlib
import os
import sqlite3
import tempfile
import threading
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from agentkit.store._archive import ColdArchive
from agentkit.store._types import Artifact, StoreError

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
CREATE TABLE IF NOT EXISTS archived_blobs (
    sha256 TEXT PRIMARY KEY,
    archived_at TEXT NOT NULL
);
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
def _temp_file(directory: Path, prefix: str) -> Generator[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, dir=directory)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class StagedBlob:
    """Temporary uploaded blob awaiting commit into the local store."""

    path: Path
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ColdSyncReport:
    """Summary of one cold-archive sync and hot-cache eviction pass."""

    uploaded: int
    evicted: int
    evicted_bytes: int


def restore_catalog(data_dir: Path, cold_archive: ColdArchive) -> Path:
    """Download and verify catalog.sqlite3 from cold_archive into a clean data_dir."""
    dest = data_dir / "catalog.sqlite3"
    if dest.exists():
        raise StoreError(f"refusing to overwrite existing catalog: {dest}")
    with _temp_file(data_dir / "tmp", ".catalog-restore-") as tmp_path:
        cold_archive.get_catalog(tmp_path)
        try:
            conn = sqlite3.connect(tmp_path)
            try:
                integrity = conn.execute("PRAGMA integrity_check").fetchone()
                if integrity is None or integrity[0] != "ok":
                    raise StoreError("restored catalog failed SQLite integrity check")
                conn.execute(
                    "SELECT artifact_id, owner, size, sha256, content_type, created_at "
                    "FROM artifacts LIMIT 0"
                )
            finally:
                conn.close()
        except sqlite3.DatabaseError as exc:
            raise StoreError(f"invalid catalog backup: {exc}") from exc
        os.replace(tmp_path, dest)
        return dest


class LocalStore:
    """Thread-safe local artifact catalog backed by SQLite, hot blobs, and optional cold archive."""

    def __init__(
        self,
        data_dir: Path,
        *,
        cold_archive: ColdArchive | None = None,
        cache_max_bytes: int | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.blobs_dir = data_dir / "blobs"
        self.tmp_dir = data_dir / "tmp"
        self.db_path = data_dir / "catalog.sqlite3"
        self.cold_archive = cold_archive
        self.cache_max_bytes = cache_max_bytes
        self._lock = threading.Lock()
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            conn.commit()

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

    def _touch_blob(self, path: Path) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.utime(path, None)

    def _hydrate_cold_blob(self, sha256: str) -> BinaryIO:
        if self.cold_archive is None:
            raise StoreError(f"artifact blob missing from local cache: {sha256}")
        with _temp_file(self.tmp_dir, ".cold-") as tmp_path:
            self.cold_archive.get_blob(sha256, tmp_path)
            actual = _file_sha256(tmp_path)
            if actual != sha256:
                raise StoreError(
                    f"cold blob digest mismatch for {sha256}: got {actual}"
                )
            dest = self.blob_path(sha256)
            with self._lock:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_path, dest)
                self._touch_blob(dest)
                return dest.open("rb")

    def open_artifact(self, artifact_id: str) -> tuple[Artifact, BinaryIO] | None:
        """Fetch metadata and open its blob, hydrating from cold storage on a hot-cache miss."""
        with self._lock:
            artifact = self.get_artifact(artifact_id)
            if artifact is None:
                return None
            path = self.blob_path(artifact.sha256)
            try:
                handle = path.open("rb")
            except FileNotFoundError:
                pass
            else:
                self._touch_blob(path)
                return artifact, handle
        return artifact, self._hydrate_cold_blob(artifact.sha256)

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
        with self._lock:
            dest.parent.mkdir(parents=True, exist_ok=True)
            created_blob = not dest.exists()
            if created_blob:
                os.replace(staged.path, dest)
            self._touch_blob(dest)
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

    def _evict_hot_cache(self) -> tuple[int, int]:
        if self.cache_max_bytes is None:
            return 0, 0
        with self._lock:
            with self._connect() as conn:
                archived = {
                    row[0] for row in conn.execute("SELECT sha256 FROM archived_blobs")
                }
            entries: list[tuple[int, int, str, Path]] = []
            total = 0
            for path in self.blobs_dir.glob("*/*"):
                if not path.is_file():
                    continue
                try:
                    st = path.stat()
                except FileNotFoundError:
                    continue
                entries.append((st.st_mtime_ns, st.st_size, path.name, path))
                total += st.st_size
            entries.sort(key=lambda item: (item[0], item[2]))
            evicted = 0
            evicted_bytes = 0
            for _mtime_ns, size, sha256, path in entries:
                if total <= self.cache_max_bytes:
                    break
                if sha256 not in archived:
                    continue
                path.unlink(missing_ok=True)
                total -= size
                evicted += 1
                evicted_bytes += size
        return evicted, evicted_bytes

    def sync_cold(self) -> ColdSyncReport:
        """Snapshot catalog, upload all unarchived snapshot blobs, back up snapshot, and trim cache."""
        if self.cold_archive is None:
            raise StoreError("cold archive is not configured")
        with _temp_file(self.tmp_dir, ".catalog-backup-") as backup_path:
            with self._connect() as src:
                dst = sqlite3.connect(backup_path)
                try:
                    src.backup(dst)
                finally:
                    dst.close()

            snap = sqlite3.connect(backup_path)
            try:
                pending = [
                    row[0]
                    for row in snap.execute(
                        "SELECT DISTINCT a.sha256 FROM artifacts a "
                        "LEFT JOIN archived_blobs b ON b.sha256 = a.sha256 "
                        "WHERE b.sha256 IS NULL ORDER BY a.sha256"
                    )
                ]
            finally:
                snap.close()

            uploaded = 0
            for sha256 in pending:
                local_path = self.blob_path(sha256)
                if not local_path.is_file():
                    raise StoreError(
                        f"cannot sync catalog: local blob missing for {sha256}"
                    )
                self.cold_archive.put_blob(sha256, local_path)
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO archived_blobs (sha256, archived_at) "
                        "VALUES (?, ?)",
                        (sha256, _utc_now()),
                    )
                    conn.commit()
                uploaded += 1

            self.cold_archive.put_catalog(backup_path)
        evicted, evicted_bytes = self._evict_hot_cache()
        return ColdSyncReport(
            uploaded=uploaded,
            evicted=evicted,
            evicted_bytes=evicted_bytes,
        )
