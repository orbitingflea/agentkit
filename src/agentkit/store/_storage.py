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
from collections import deque
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from agentkit._store_access._core import ask, unknown_answer
from agentkit._store_access._types import (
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
from agentkit.store._archive import ResticArchive, blob_relpath
from agentkit.store._sync import sha256_file, sync

_CHUNK_SIZE = 64 * 1024
_EXPORT_BATCH_BYTES = 1 << 30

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


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True, slots=True)
class StagedBlob:
    """Uploaded blob, synced to disk, awaiting commit into the local store."""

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
        # The caller can change the working directory later.
        self.data_dir = data_dir.absolute()
        self.blobs_dir = self.data_dir / "blobs"
        self.tmp_dir = self.data_dir / "tmp"
        self.db_path = self.data_dir / "catalog.sqlite3"
        self.cold_archive = cold_archive
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
        self._clean_stale_tmp()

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
            case ["bind", _] if question[0] == "bind":
                return answer
            case ["insert"] | ["replace", _] | ["replace", _, _] if (
                question[0] == "write"
            ):
                return answer
            case _:
                raise unknown_answer(answer)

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
    def _file_lock(
        self, name: str, *, wait: bool = True, shared: bool = False
    ) -> Generator[bool]:
        lock_path = self.data_dir / name
        flags = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (
            0 if wait else fcntl.LOCK_NB
        )
        with lock_path.open("a+b") as handle:
            try:
                fcntl.flock(handle.fileno(), flags)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _remove_leftovers(self, *patterns: str) -> None:
        for pattern in patterns:
            for leftover in self.tmp_dir.glob(pattern):
                if leftover.is_symlink() or not leftover.is_dir():
                    leftover.unlink(missing_ok=True)
                    continue
                shutil.rmtree(leftover, ignore_errors=True)
                if leftover.exists():
                    with contextlib.suppress(OSError):
                        os.chmod(leftover, 0o700)
                    for root, dirs, _ in os.walk(leftover, topdown=True):
                        for name in dirs:
                            subdir = os.path.join(root, name)
                            if not os.path.islink(subdir):
                                with contextlib.suppress(OSError):
                                    os.chmod(subdir, 0o700)
                    shutil.rmtree(leftover, ignore_errors=True)

    def _clean_stale_tmp(self) -> None:
        for lock_name, patterns in (
            (".export.lock", (".export-*",)),
            (".stage.lock", (".stage-*", ".cold-*")),
        ):
            if any(any(self.tmp_dir.glob(p)) for p in patterns):
                with self._file_lock(lock_name, wait=False) as locked:
                    if locked:
                        self._remove_leftovers(*patterns)

    def _open_resolved(
        self, lookup: Callable[[], Artifact | None]
    ) -> tuple[Artifact, BinaryIO] | None:
        with contextlib.ExitStack() as opened, self._file_lock(".store.lock"):
            artifact = lookup()
            if artifact is None:
                return None
            sha256 = artifact.sha256
            has_archive = str(int(self.cold_archive is not None))
            question = ["look", str(artifact.size), has_archive]
            handle: BinaryIO | None = None
            with contextlib.suppress(FileNotFoundError):
                handle = opened.enter_context(self.blob_path(sha256).open("rb"))
                question.append(str(os.fstat(handle.fileno()).st_size))
            match ask([question]):
                case ["serve"] if handle is not None:
                    opened.pop_all()
                    return artifact, handle
                case ["fetch"]:
                    pass
                case ["lost"]:
                    raise StoreError(f"local blob not found: {sha256}")
                case ["damaged"]:
                    raise StoreError(f"local blob has the wrong size: {sha256}")
                case answer:
                    raise unknown_answer(answer)
        return artifact, self._fetch_cold_blob(sha256)

    def open_artifact(self, artifact_id: str) -> tuple[Artifact, BinaryIO] | None:
        """Fetch metadata and open the matching blob handle, fetching from cold storage if needed."""
        return self._open_resolved(lambda: self.get_artifact(artifact_id))

    def open_artifact_by_alias(self, alias: str) -> tuple[Artifact, BinaryIO] | None:
        """Resolve alias and open the matching blob handle, fetching from cold storage if needed."""
        return self._open_resolved(lambda: self.get_artifact_by_alias(alias))

    def open_local(self, artifact: Artifact | None) -> BinaryIO | None:
        """Open the content of an artifact, or return None if it is not on the disk."""
        if artifact is None:
            return None
        try:
            return self.blob_path(artifact.sha256).open("rb")
        except FileNotFoundError:
            return None

    def _fetch_cold_blob(self, sha256: str) -> BinaryIO:
        assert self.cold_archive is not None
        with (
            self._file_lock(".stage.lock", shared=True),
            tempfile.TemporaryDirectory(prefix=".cold-", dir=self.tmp_dir) as tmp,
            contextlib.ExitStack() as opened,
        ):
            self.cold_archive.restore([sha256], Path(tmp))
            restored = Path(tmp) / blob_relpath(sha256)
            fetched = sha256_file(restored)
            handle = opened.enter_context(restored.open("rb"))
            with self._file_lock(".store.lock"), self._connect() as conn:
                is_used = bool(self._facts(conn, "WHERE t.sha256 = ?", sha256))
                match ask([("keep", sha256, fetched, str(int(is_used)))]):
                    case ["publish"]:
                        restored.touch()
                        dest = self.blob_path(sha256)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(restored, dest)
                    case ["serve"]:
                        pass
                    case ["refuse"]:
                        raise StoreError(f"cold blob integrity mismatch for {sha256}")
                    case answer:
                        raise unknown_answer(answer)
            opened.pop_all()
            return handle

    def sync_cold(self, *, max_cache_bytes: int | None = None) -> SyncResult:
        """Archive new blobs with the catalog, then evict blobs verified by read-back."""
        if self.cold_archive is None:
            raise StoreError("cold archive is not configured")
        if max_cache_bytes is not None and max_cache_bytes < 0:
            raise StoreError("max_cache_bytes must be non-negative")
        with self._file_lock(".sync.lock"):
            self._clean_stale_tmp()
            return sync(
                self.data_dir,
                self.cold_archive,
                self.tmp_dir / ".sync",
                lambda: self._file_lock(".store.lock"),
                max_cache_bytes,
            )

    def merge_packs(self) -> None:
        """Merge small packs in the cold archive while no sync runs."""
        if self.cold_archive is None:
            raise StoreError("cold archive is not configured")
        with self._file_lock(".sync.lock"):
            self.cold_archive.merge_packs()

    def export(
        self,
        artifact_ids: Iterable[str] | None = None,
        *,
        batch_bytes: int = _EXPORT_BATCH_BYTES,
    ) -> Generator[Path]:
        """Yield directories with one file for each artifact, named by its ID.

        Without IDs, export every artifact. Each directory goes away when the caller
        asks for the next one. Local files and their order of eviction stay the same.
        Only one export runs at a time.
        """
        with self._file_lock(".export.lock"):
            self._remove_leftovers(".export-*")
            yield from self._export_batches(artifact_ids, batch_bytes)

    def _export_batches(
        self, artifact_ids: Iterable[str] | None, batch_bytes: int
    ) -> Generator[Path]:
        with self._connect() as conn:
            rows = conn.execute("SELECT artifact_id, sha256 FROM artifacts")
            known = dict(rows)
        wanted = set(known if artifact_ids is None else artifact_ids)
        if missing := wanted - known.keys():
            raise ArtifactNotFoundError(f"artifact not found: {min(missing)}")
        archived = self.cold_archive.list_blobs() if self.cold_archive else {}
        remaining = deque(sorted(wanted, key=lambda i: archived.get(known[i], "")))
        while remaining:
            with self._exported(remaining, batch_bytes) as directory:
                yield directory

    @contextlib.contextmanager
    def _exported(self, remaining: deque[str], batch_bytes: int) -> Generator[Path]:
        with tempfile.TemporaryDirectory(prefix=".export-", dir=self.tmp_dir) as tmp:
            staged = Path(tmp) / "staged"
            exported = Path(tmp) / "exported"
            exported.mkdir()
            content: dict[str, str] = {}
            cold: set[str] = set()
            total = 0
            with self._file_lock(".store.lock"), self._connect() as conn:
                while remaining:
                    artifact_id = remaining[0]
                    sha256, size = conn.execute(
                        "SELECT sha256, size FROM artifacts WHERE artifact_id = ?",
                        (artifact_id,),
                    ).fetchone()
                    if content and total + size > batch_bytes:
                        break
                    remaining.popleft()
                    content[artifact_id] = sha256
                    total += size
                for sha256 in set(content.values()):
                    link = staged / blob_relpath(sha256)
                    link.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(self.blob_path(sha256), link)
                    except FileNotFoundError:
                        cold.add(sha256)
            if cold:
                if self.cold_archive is None:
                    raise StoreError(f"local blob not found: {min(cold)}")
                self.cold_archive.restore(cold, staged)
            for artifact_id, sha256 in content.items():
                # A copy, so that the caller cannot change the store through a link.
                copy = exported / artifact_id
                shutil.copyfile(staged / blob_relpath(sha256), copy)
                if sha256_file(copy) != sha256:
                    raise StoreError(f"blob integrity mismatch for {sha256}")
            shutil.rmtree(staged)
            yield exported

    @contextlib.contextmanager
    def stage_upload(
        self,
        read_chunk: Callable[[int], bytes],
    ) -> Generator[StagedBlob]:
        """Stream bytes into a temporary file, yielding its size and SHA-256."""
        with self._file_lock(".stage.lock", shared=True):
            fd, tmp_name = tempfile.mkstemp(prefix=".stage-", dir=self.tmp_dir)
            tmp_path = Path(tmp_name)
            hasher = hashlib.sha256()
            size = 0
            try:
                with os.fdopen(fd, "wb") as handle:
                    while chunk := read_chunk(_CHUNK_SIZE):
                        size += len(chunk)
                        hasher.update(chunk)
                        handle.write(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
                yield StagedBlob(path=tmp_path, size=size, sha256=hasher.hexdigest())
            finally:
                tmp_path.unlink(missing_ok=True)

    def _commit_artifact(
        self,
        owner: str,
        content_type: str,
        staged: StagedBlob,
        find_target: Callable[[sqlite3.Connection], tuple[str, ...]],
        aliases: Sequence[str] = (),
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
            conn.execute("BEGIN")
            try:
                os.replace(staged.path, dest)
                _fsync_dir(dest.parent)
                _fsync_dir(self.blobs_dir)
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
                    uncommitted = conn.in_transaction
                    if not uncommitted:
                        with contextlib.suppress(sqlite3.Error):
                            uncommitted = (
                                conn.execute(
                                    "SELECT 1 FROM artifacts "
                                    "WHERE artifact_id = ? AND sha256 = ?",
                                    (artifact_id, staged.sha256),
                                ).fetchone()
                                is None
                            )
                    if uncommitted:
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
    ) -> Artifact:
        """Create a new artifact with a fresh random ID."""
        return self._commit_artifact(
            owner, content_type, staged, lambda _conn: ("new",)
        )

    def replace_artifact(
        self,
        artifact_id: str,
        owner: str,
        content_type: str,
        staged: StagedBlob,
    ) -> Artifact:
        """Overwrite an existing artifact owned by owner."""
        return self._commit_artifact(
            owner,
            content_type,
            staged,
            lambda conn: self._exact(conn, artifact_id),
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
