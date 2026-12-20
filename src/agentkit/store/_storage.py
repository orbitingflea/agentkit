"""Local SQLite catalog and content-addressed filesystem blob storage primitive."""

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

from agentkit.store._types import Artifact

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


@dataclass(frozen=True, slots=True)
class StagedBlob:
    """Temporary uploaded blob awaiting commit into the local store."""

    path: Path
    size: int
    sha256: str


class LocalStore:
    """Thread-safe local artifact catalog backed by SQLite and content-addressed blobs."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.blobs_dir = data_dir / "blobs"
        self.tmp_dir = data_dir / "tmp"
        self.db_path = data_dir / "catalog.sqlite3"
        self._lock = threading.Lock()
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(_SCHEMA)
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

    def open_artifact(self, artifact_id: str) -> tuple[Artifact, BinaryIO] | None:
        """Atomically fetch metadata and open the matching blob handle for artifact_id."""
        with self._lock:
            artifact = self.get_artifact(artifact_id)
            if artifact is None:
                return None
            return artifact, self.blob_path(artifact.sha256).open("rb")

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
