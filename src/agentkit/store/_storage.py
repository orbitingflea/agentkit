"""SQLite artifact catalog and content-addressed local blob storage."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import os
import secrets
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import BinaryIO

from agentkit.store._types import CHUNK_SIZE, ArtifactMeta

_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    content_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class ArtifactStore:
    """Local content-addressed blob store and SQLite artifact catalog."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._blobs_dir = data_dir / "blobs"
        self._db_path = data_dir / "catalog.sqlite"
        self._data_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(self._data_dir, 0o700)
        self._blobs_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(self._blobs_dir, 0o700)
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA)
        os.chmod(self._db_path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def blob_path(self, sha256: str) -> Path:
        return self._blobs_dir / sha256[:2] / sha256

    def write_blob(
        self, stream: BinaryIO | io.BufferedIOBase, content_length: int
    ) -> str:
        """Stream exactly content_length bytes into content-addressed storage."""
        hasher = hashlib.sha256()
        remaining = content_length
        fd, tmp_name = tempfile.mkstemp(dir=self._blobs_dir, prefix=".tmp-")
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "wb") as fh:
                while remaining > 0:
                    chunk = stream.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ValueError("truncated request body")
                    fh.write(chunk)
                    hasher.update(chunk)
                    remaining -= len(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            digest = hasher.hexdigest()
            dest = self.blob_path(digest)
            dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            os.replace(tmp_path, dest)
            return digest
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def get(self, artifact_id: str) -> tuple[ArtifactMeta, str] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT artifact_id, owner, sha256, size, content_type "
                "FROM artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return None
        return (
            ArtifactMeta(
                artifact_id=row["artifact_id"],
                sha256=row["sha256"],
                size=row["size"],
                content_type=row["content_type"],
            ),
            row["owner"],
        )

    def create(
        self, owner: str, sha256: str, size: int, content_type: str
    ) -> ArtifactMeta:
        artifact_id = secrets.token_hex(24)
        now = _utc_now()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO artifacts "
                "(artifact_id, owner, sha256, size, content_type, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (artifact_id, owner, sha256, size, content_type, now, now),
            )
        return ArtifactMeta(
            artifact_id=artifact_id,
            sha256=sha256,
            size=size,
            content_type=content_type,
        )

    def update(
        self, artifact_id: str, sha256: str, size: int, content_type: str
    ) -> ArtifactMeta:
        now = _utc_now()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE artifacts "
                "SET sha256 = ?, size = ?, content_type = ?, updated_at = ? "
                "WHERE artifact_id = ?",
                (sha256, size, content_type, now, artifact_id),
            )
        return ArtifactMeta(
            artifact_id=artifact_id,
            sha256=sha256,
            size=size,
            content_type=content_type,
        )
