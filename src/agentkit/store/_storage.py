"""Bounded local hot cache, atomic staging, cold cloud rotation, and read-through."""

from __future__ import annotations

import gzip
import hashlib
import os
import stat
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from agentkit.store._db import StoreDB
from agentkit.store._errors import (
    StoreError,
    StoreForbiddenError,
    StoreLimitError,
    StoreNotFoundError,
)
from agentkit.store._models import (
    DEFAULT_CACHE_MAX_BYTES,
    DEFAULT_MAX_UPLOAD_BYTES,
    Artifact,
    TokenRecord,
    mint_artifact_id,
    validate_artifact_id,
)

_IO_CHUNK = 65_536


class ReadableStream(Protocol):
    """Minimal binary stream interface accepted by upload staging."""

    def read(self, size: int = -1, /) -> bytes: ...


@dataclass(frozen=True, slots=True)
class RotationReport:
    """Summary of one hot-to-cold sync, catalog backup, and cache eviction pass."""

    archived: int
    evicted: int
    evicted_bytes: int


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, mode=0o700, exist_ok=True)


def _open_regular_readonly(path: Path) -> BinaryIO:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise StoreError(f"refusing non-regular file: {path}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def _object_relpath(artifact_id: str, version: int, suffix: str) -> str:
    aid = validate_artifact_id(artifact_id)
    if type(version) is not int or version < 1:
        raise StoreError(f"invalid version: {version!r}")
    return f"objects/{aid[4:6]}/{aid}/v{version}.{suffix}"


class BlobStorage:
    """Manages local hot cache files and append-only compressed cold backups."""

    def __init__(
        self,
        db: StoreDB,
        cache_dir: Path,
        cold_dir: Path | None = None,
        *,
        cache_max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    ) -> None:
        self._db = db
        self._cache_dir = cache_dir
        self.cold_dir = cold_dir
        self._cache_max_bytes = cache_max_bytes
        self._max_upload_bytes = max_upload_bytes
        self._rotate_lock = threading.Lock()
        _ensure_private_dir(self._cache_dir)
        _ensure_private_dir(self._cache_dir / ".tmp")
        if self.cold_dir is not None:
            _ensure_private_dir(self.cold_dir)
            _ensure_private_dir(self.cold_dir / ".tmp")

    def stage_stream(
        self,
        stream: ReadableStream,
        *,
        content_length: int | None = None,
    ) -> tuple[Path, int, str]:
        """Stream an upload to a private temporary file while hashing SHA-256."""
        if content_length is not None and content_length > self._max_upload_bytes:
            raise StoreLimitError(
                f"upload exceeds max size ({self._max_upload_bytes} bytes)"
            )
        tmp_dir = self._cache_dir / ".tmp"
        _ensure_private_dir(tmp_dir)
        fd, raw_name = tempfile.mkstemp(prefix="stage-", dir=str(tmp_dir))
        tmp_path = Path(raw_name)
        hasher = hashlib.sha256()
        total = 0
        remaining = content_length
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "wb") as out:
                while True:
                    if remaining is not None:
                        if remaining <= 0:
                            break
                        to_read = min(_IO_CHUNK, remaining)
                    else:
                        to_read = _IO_CHUNK
                    chunk = stream.read(to_read)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self._max_upload_bytes:
                        raise StoreLimitError(
                            f"upload exceeds max size ({self._max_upload_bytes} bytes)"
                        )
                    hasher.update(chunk)
                    out.write(chunk)
                    if remaining is not None:
                        remaining -= len(chunk)
                out.flush()
                os.fsync(out.fileno())
            if content_length is not None and total != content_length:
                raise StoreError("truncated upload stream")
            return tmp_path, total, hasher.hexdigest()
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def commit_staged(self, tmp_path: Path, artifact_id: str, version: int) -> str:
        """Atomically move a staged file into the cache and return its relative path."""
        try:
            rel = _object_relpath(artifact_id, version, "bin")
            dest = self._cache_dir / rel
            _ensure_private_dir(dest.parent)
            os.replace(tmp_path, dest)
            return rel
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def remove_cache_rel(self, rel: str | None) -> None:
        if not rel:
            return
        try:
            (self._cache_dir / rel).unlink(missing_ok=True)
        except OSError:
            pass

    def create_artifact(
        self,
        caller: TokenRecord,
        stream: ReadableStream,
        *,
        content_length: int,
        kind: str = "blob",
        content_type: str | None = None,
        filename: str | None = None,
        meta: Mapping[str, Any] | None = None,
        aliases: Sequence[tuple[str, str]] = (),
    ) -> Artifact:
        """Stage, commit, and register a new artifact owned by `caller`."""
        tmp_path, size_bytes, digest = self.stage_stream(
            stream, content_length=content_length
        )
        aid = mint_artifact_id()
        cache_rel = self.commit_staged(tmp_path, aid, 1)
        try:
            return self._db.create_artifact(
                artifact_id=aid,
                kind=kind,
                owner=caller.principal,
                content_type=content_type,
                filename=filename,
                size_bytes=size_bytes,
                sha256=digest,
                meta=meta,
                cache_path=cache_rel,
                aliases=aliases,
            )
        except Exception:
            self.remove_cache_rel(cache_rel)
            raise

    def update_artifact(
        self,
        caller: TokenRecord,
        artifact_id: str,
        stream: ReadableStream,
        *,
        content_length: int,
        content_type: str | None = None,
        filename: str | None = None,
        meta: Mapping[str, Any] | None = None,
        aliases: Sequence[tuple[str, str]] = (),
    ) -> Artifact:
        """Overwrite an existing artifact owned by `caller` with a new version."""
        existing = self._db.get_artifact(artifact_id)
        if existing is None:
            raise StoreNotFoundError(f"artifact not found: {artifact_id}")
        if existing.owner != caller.principal:
            raise StoreForbiddenError(f"caller does not own artifact {artifact_id}")
        tmp_path, size_bytes, digest = self.stage_stream(
            stream, content_length=content_length
        )
        cache_rel = self.commit_staged(tmp_path, artifact_id, existing.version + 1)
        try:
            updated, old_cache = self._db.update_artifact(
                artifact_id=artifact_id,
                owner=caller.principal,
                expected_version=existing.version,
                size_bytes=size_bytes,
                sha256=digest,
                cache_path=cache_rel,
                content_type=content_type,
                filename=filename,
                meta=meta,
                aliases=aliases,
            )
            if old_cache:
                self.remove_cache_rel(old_cache)
            return updated
        except Exception:
            self.remove_cache_rel(cache_rel)
            raise

    def _restore_from_cold(self, artifact: Artifact) -> Path:
        if self.cold_dir is None or not artifact.cold_key:
            raise StoreError(
                f"artifact payload unavailable in cache or cold store: {artifact.id}"
            )
        cold_path = self.cold_dir / artifact.cold_key
        if not cold_path.exists():
            raise StoreError(
                f"cold archive missing for {artifact.id}: {artifact.cold_key}"
            )
        tmp_dir = self._cache_dir / ".tmp"
        _ensure_private_dir(tmp_dir)
        fd, raw_name = tempfile.mkstemp(prefix="restore-", dir=str(tmp_dir))
        tmp_path = Path(raw_name)
        hasher = hashlib.sha256()
        total = 0
        try:
            os.chmod(tmp_path, 0o600)
            with (
                _open_regular_readonly(cold_path) as raw_in,
                gzip.GzipFile(fileobj=raw_in, mode="rb") as gz_in,
                os.fdopen(fd, "wb") as out,
            ):
                while True:
                    chunk = gz_in.read(_IO_CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    hasher.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            if total != artifact.size_bytes or hasher.hexdigest() != artifact.sha256:
                raise StoreError(f"cold archive integrity mismatch for {artifact.id}")
            rel = self.commit_staged(tmp_path, artifact.id, artifact.version)
            self._db.mark_restored(artifact.id, artifact.version, rel)
            return self._cache_dir / rel
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def open_payload(self, artifact: Artifact) -> BinaryIO:
        """Open a read-only handle to the payload, restoring from cold storage on miss."""
        path: Path | None = None
        if artifact.cache_path:
            local = self._cache_dir / artifact.cache_path
            try:
                st = os.lstat(local)
                if stat.S_ISREG(st.st_mode) and st.st_size == artifact.size_bytes:
                    self._db.touch_accessed(artifact.id)
                    path = local
            except OSError:
                pass
        if path is None:
            path = self._restore_from_cold(artifact)
        return _open_regular_readonly(path)

    def read_bytes(self, artifact: Artifact) -> bytes:
        """Read full payload bytes for an artifact from cache or cold read-through."""
        with self.open_payload(artifact) as fh:
            return fh.read()

    def _write_gzip_tmp(
        self, cold_dir: Path, src_path: Path, prefix: str
    ) -> tuple[Path, int, str]:
        tmp_dir = cold_dir / ".tmp"
        _ensure_private_dir(tmp_dir)
        fd, raw_name = tempfile.mkstemp(prefix=prefix, dir=str(tmp_dir))
        tmp_path = Path(raw_name)
        hasher = hashlib.sha256()
        total = 0
        try:
            os.chmod(tmp_path, 0o600)
            with (
                _open_regular_readonly(src_path) as src,
                os.fdopen(fd, "wb") as raw_out,
            ):
                with gzip.GzipFile(
                    filename="", mode="wb", fileobj=raw_out, mtime=0
                ) as gz:
                    while True:
                        chunk = src.read(_IO_CHUNK)
                        if not chunk:
                            break
                        total += len(chunk)
                        hasher.update(chunk)
                        gz.write(chunk)
                raw_out.flush()
                os.fsync(raw_out.fileno())
            return tmp_path, total, hasher.hexdigest()
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _archive_one(self, cold_dir: Path, artifact: Artifact) -> bool:
        assert artifact.cache_path is not None
        local = self._cache_dir / artifact.cache_path
        cold_key = _object_relpath(artifact.id, artifact.version, "gz")
        dest = cold_dir / cold_key
        _ensure_private_dir(dest.parent)
        if not dest.exists():
            tmp_path, size, digest = self._write_gzip_tmp(cold_dir, local, "cold-")
            try:
                if size != artifact.size_bytes or digest != artifact.sha256:
                    raise StoreError(
                        f"cache integrity mismatch while archiving {artifact.id}"
                    )
                os.replace(tmp_path, dest)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        return self._db.mark_archived(artifact.id, artifact.version, cold_key)

    def _backup_catalog(self, cold_dir: Path) -> None:
        catalog_dir = cold_dir / "catalog"
        _ensure_private_dir(catalog_dir)
        tmp_dir = cold_dir / ".tmp"
        _ensure_private_dir(tmp_dir)
        fd_db, raw_db = tempfile.mkstemp(prefix="catalog-db-", dir=str(tmp_dir))
        os.close(fd_db)
        tmp_db = Path(raw_db)
        tmp_gz: Path | None = None
        try:
            self._db.backup_to(tmp_db)
            tmp_gz, _, _ = self._write_gzip_tmp(cold_dir, tmp_db, "catalog-gz-")
            os.replace(tmp_gz, catalog_dir / "catalog-latest.sqlite.gz")
        except Exception:
            if tmp_gz is not None:
                tmp_gz.unlink(missing_ok=True)
            raise
        finally:
            tmp_db.unlink(missing_ok=True)

    def rotate(self) -> RotationReport:
        """Archive hot artifacts to cold storage, back up the catalog, and evict LRU cache."""
        cold_dir = self.cold_dir
        if cold_dir is None:
            return RotationReport(archived=0, evicted=0, evicted_bytes=0)
        with self._rotate_lock:
            archived = 0
            for artifact in self._db.list_hot():
                if self._archive_one(cold_dir, artifact):
                    archived += 1
            self._backup_catalog(cold_dir)
            evicted = 0
            evicted_bytes = 0
            cached_total = self._db.total_cached_bytes()
            if cached_total > self._cache_max_bytes:
                for artifact in self._db.list_synced():
                    if cached_total <= self._cache_max_bytes:
                        break
                    assert artifact.cold_key is not None
                    cold_path = cold_dir / artifact.cold_key
                    if not cold_path.is_file():
                        continue
                    if self._db.mark_cold(artifact.id, artifact.version):
                        self.remove_cache_rel(artifact.cache_path)
                        cached_total -= artifact.size_bytes
                        evicted += 1
                        evicted_bytes += artifact.size_bytes
            return RotationReport(
                archived=archived,
                evicted=evicted,
                evicted_bytes=evicted_bytes,
            )
