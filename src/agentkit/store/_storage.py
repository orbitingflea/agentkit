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
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from agentkit.store._archive import RcloneArchive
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
        cold_archive: RcloneArchive | None = None,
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
        return self.blobs_dir / sha256[:2] / sha256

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

    def _require_owned_artifact(
        self, conn: sqlite3.Connection, artifact_id: str, owner: str
    ) -> str:
        row = conn.execute(
            "SELECT owner, sha256 FROM artifacts WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        if row is None:
            raise ArtifactNotFoundError("artifact not found")
        if row[0] != owner:
            raise ArtifactOwnershipError("artifact belongs to another owner")
        return row[1]

    def _lookup_owned_aliases(
        self, conn: sqlite3.Connection, owner: str, aliases: tuple[str, ...]
    ) -> dict[str, tuple[str, str]]:
        if not aliases:
            return {}
        placeholders = ", ".join("?" for _ in aliases)
        matches = conn.execute(
            "SELECT a.alias, a.artifact_id, t.owner, t.sha256 "
            "FROM artifact_aliases AS a "
            "JOIN artifacts AS t ON t.artifact_id = a.artifact_id "
            f"WHERE a.alias IN ({placeholders})",
            aliases,
        ).fetchall()
        for alias, _matched_id, matched_owner, _matched_sha in matches:
            if matched_owner != owner:
                raise ArtifactOwnershipError(
                    f"alias {alias!r} belongs to another owner"
                )
        return {alias: (target, sha) for alias, target, _, sha in matches}

    def _check_aliases_for_artifact(
        self,
        conn: sqlite3.Connection,
        owner: str,
        artifact_id: str,
        aliases: tuple[str, ...],
    ) -> None:
        matched = self._lookup_owned_aliases(conn, owner, aliases)
        if any(mid != artifact_id for mid, _ in matched.values()):
            raise AliasConflictError("alias is already bound to a different artifact")

    def verify_artifact_owner(self, artifact_id: str, owner: str) -> None:
        """Verify that artifact_id exists and belongs to owner."""
        with self._connect() as conn:
            self._require_owned_artifact(conn, artifact_id, owner)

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

    @contextlib.contextmanager
    def _download_cold_blob(
        self,
        sha256: str,
        *,
        tmp_dir: Path | None = None,
    ) -> Generator[Path]:
        assert self.cold_archive is not None
        fd, tmp_name = tempfile.mkstemp(prefix=".cold-", dir=tmp_dir or self.tmp_dir)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            self.cold_archive.get_blob(sha256, tmp_path)
            if _sha256_file(tmp_path) != sha256:
                raise StoreError(f"cold blob integrity mismatch for {sha256}")
            yield tmp_path
        finally:
            tmp_path.unlink(missing_ok=True)

    def _fetch_cold_blob(self, sha256: str) -> BinaryIO:
        with self._download_cold_blob(sha256) as tmp_path:
            dest = self.blob_path(sha256)
            dest.parent.mkdir(parents=True, exist_ok=True)
            handle = tmp_path.open("rb")
            try:
                os.replace(tmp_path, dest)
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
        sync_dir: Path,
        archived: Mapping[str, int],
    ) -> tuple[Path, dict[str, Path], int]:
        snap_path = sync_dir / "catalog.sqlite3"
        with self._file_lock(".store.lock"):
            with self._connect() as src:
                dst = sqlite3.connect(snap_path)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
            expected = self._read_snapshot_blobs(snap_path)
            pending: dict[str, Path] = {}
            skipped = 0
            for sha256, size in sorted(expected.items()):
                if archived.get(f"{sha256[:2]}/{sha256}") == size:
                    skipped += 1
                    continue
                local_blob = self.blob_path(sha256)
                pinned = sync_dir / sha256
                try:
                    os.link(local_blob, pinned)
                except FileNotFoundError as exc:
                    raise StoreError(
                        f"missing local blob for snapshot: {sha256}"
                    ) from exc
                pending[sha256] = pinned
        return snap_path, pending, skipped

    def _read_snapshot_blobs(self, snapshot_path: Path) -> dict[str, int]:
        conn = sqlite3.connect(snapshot_path)
        try:
            rows = conn.execute(
                "SELECT DISTINCT sha256, size FROM artifacts"
            ).fetchall()
        finally:
            conn.close()
        return {row[0]: row[1] for row in rows}

    def _evict_hot_cache(
        self,
        archived: Mapping[str, int],
        max_cache_bytes: int | None,
        sync_dir: Path,
    ) -> tuple[int, int]:
        if max_cache_bytes is None:
            return 0, 0
        total_bytes = 0
        candidates: list[tuple[int, str, int, Path]] = []
        for shard in sorted(self.blobs_dir.iterdir()):
            if not shard.is_dir():
                continue
            for path in sorted(shard.iterdir()):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                size = stat.st_size
                total_bytes += size
                if archived.get(f"{shard.name}/{path.name}") == size:
                    candidates.append((stat.st_mtime_ns, path.name, size, path))
        if total_bytes <= max_cache_bytes:
            return 0, 0
        candidates.sort()
        evicted_blobs = 0
        evicted_bytes = 0
        for _mtime_ns, sha256, size, path in candidates:
            if total_bytes <= max_cache_bytes:
                break
            with self._download_cold_blob(sha256, tmp_dir=sync_dir):
                pass
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            total_bytes -= size
            evicted_blobs += 1
            evicted_bytes += size
        return evicted_blobs, evicted_bytes

    def sync_cold(self, *, max_cache_bytes: int | None = None) -> SyncResult:
        """Back up referenced blobs and a catalog snapshot to cold storage, then evict hot cache."""
        if self.cold_archive is None:
            raise StoreError("cold archive is not configured")
        if max_cache_bytes is not None and max_cache_bytes < 0:
            raise StoreError("max_cache_bytes must be non-negative")
        with self._file_lock(".sync.lock"), self._sync_workspace() as sync_dir:
            probe = self.blobs_dir / ".sync-probe"
            probe.touch()
            try:
                archived = self.cold_archive.list_blobs()
            finally:
                probe.unlink(missing_ok=True)
            if probe.name in archived:
                raise StoreError("cold archive must not alias local blobs directory")
            snapshot_path, pending, skipped = self._snapshot_for_sync(
                sync_dir,
                archived,
            )
            uploaded = 0
            for sha256, pinned in pending.items():
                self.cold_archive.put_blob(sha256, pinned)
                archived[f"{sha256[:2]}/{sha256}"] = pinned.stat().st_size
                uploaded += 1
            snap_hash = _sha256_file(snapshot_path)[:12]
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            self.cold_archive.put_catalog(
                snapshot_path,
                f"{stamp}-{snap_hash}.sqlite3",
            )
            evicted_blobs, evicted_bytes = self._evict_hot_cache(
                archived,
                max_cache_bytes,
                sync_dir,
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
        aliases: Sequence[str],
        resolve: Callable[
            [sqlite3.Connection, tuple[str, ...]], tuple[str, str | None]
        ],
    ) -> Artifact:
        norm = normalize_aliases(aliases)
        dest = self.blob_path(staged.sha256)
        now = _utc_now()
        with self._file_lock(".store.lock"):
            with self._connect() as conn:
                target_id, old_sha256 = resolve(conn, norm)
                dest.parent.mkdir(parents=True, exist_ok=True)
                created_blob = not dest.exists()
                if created_blob:
                    os.replace(staged.path, dest)
                try:
                    conn.execute(
                        "INSERT INTO artifacts "
                        "(artifact_id, owner, size, sha256, content_type, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(artifact_id) DO UPDATE SET "
                        "size = excluded.size, sha256 = excluded.sha256, "
                        "content_type = excluded.content_type",
                        (
                            target_id,
                            owner,
                            staged.size,
                            staged.sha256,
                            content_type,
                            now,
                        ),
                    )
                    self._insert_aliases(conn, target_id, norm)
                    artifact = self._fetch_artifact(conn, target_id)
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

        def _resolve(
            conn: sqlite3.Connection, norm: tuple[str, ...]
        ) -> tuple[str, str | None]:
            if self._lookup_owned_aliases(conn, owner, norm):
                raise AliasConflictError(
                    "alias is already bound to a different artifact"
                )
            return secrets.token_hex(16), None

        return self._commit_artifact(owner, content_type, staged, aliases, _resolve)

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

        def _resolve(
            conn: sqlite3.Connection, norm: tuple[str, ...]
        ) -> tuple[str, str | None]:
            old_sha256 = self._require_owned_artifact(conn, artifact_id, owner)
            self._check_aliases_for_artifact(conn, owner, artifact_id, norm)
            return artifact_id, old_sha256

        return self._commit_artifact(owner, content_type, staged, aliases, _resolve)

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
        fixed = set(aliases)
        if not fixed.isdisjoint(move_aliases):
            raise StoreValidationError("an alias cannot be both fixed and movable")

        def _resolve(
            conn: sqlite3.Connection, norm: tuple[str, ...]
        ) -> tuple[str, str | None]:
            owned = self._lookup_owned_aliases(conn, owner, norm)
            matched = {target for alias, target in owned.items() if alias in fixed}
            if len(matched) > 1:
                raise AliasConflictError("aliases map to multiple artifacts")
            if not matched:
                return secrets.token_hex(16), None
            artifact_id, sha256 = next(iter(matched))
            if if_content_type is not None:
                stored = conn.execute(
                    "SELECT content_type FROM artifacts WHERE artifact_id = ?",
                    (artifact_id,),
                ).fetchone()
                if stored[0] != if_content_type:
                    raise ArtifactPreconditionError("content type does not match")
            return artifact_id, sha256

        return self._commit_artifact(
            owner, content_type, staged, (*aliases, *move_aliases), _resolve
        )

    def put_artifact(
        self,
        artifact_id: str,
        owner: str,
        content_type: str,
        staged: StagedBlob,
        *,
        aliases: Sequence[str] = (),
    ) -> Artifact:
        """Store staged under artifact_id, enforcing ownership and alias invariants."""

        def _resolve(
            conn: sqlite3.Connection, norm: tuple[str, ...]
        ) -> tuple[str, str | None]:
            row = conn.execute(
                "SELECT owner, sha256 FROM artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
            if row is not None and row[0] != owner:
                raise ArtifactOwnershipError("artifact belongs to another owner")
            self._check_aliases_for_artifact(conn, owner, artifact_id, norm)
            return artifact_id, row[1] if row is not None else None

        return self._commit_artifact(owner, content_type, staged, aliases, _resolve)

    def bind_aliases(
        self, artifact_id: str, owner: str, aliases: Sequence[str]
    ) -> Artifact:
        """Bind additional external aliases to an existing artifact owned by owner."""
        norm = normalize_aliases(aliases)
        if not norm:
            raise StoreValidationError("at least one alias is required")
        with self._file_lock(".store.lock"), self._connect() as conn:
            self._require_owned_artifact(conn, artifact_id, owner)
            self._check_aliases_for_artifact(conn, owner, artifact_id, norm)
            self._insert_aliases(conn, artifact_id, norm)
            artifact = self._fetch_artifact(conn, artifact_id)
            conn.commit()
        assert artifact is not None
        return artifact
