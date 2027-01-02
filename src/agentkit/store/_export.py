"""Batched artifact export and leftover staging cleanup for LocalStore."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import tempfile
from collections import deque
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from agentkit._store_access._types import ArtifactNotFoundError, StoreError
from agentkit.store._archive import blob_relpath

if TYPE_CHECKING:
    from agentkit.store._storage import LocalStore

EXPORT_BATCH_BYTES = 1 << 30
_COPY_BUFFER_BYTES = 256 * 1024


def _copy_and_hash(src_path: Path, dst_path: Path, buf: bytearray) -> str:
    digest = hashlib.sha256()
    view = memoryview(buf)
    with src_path.open("rb") as src, dst_path.open("wb") as dst:
        while size := src.readinto(buf):
            chunk = view[:size]
            digest.update(chunk)
            dst.write(chunk)
    return digest.hexdigest()


def remove_leftovers(tmp_dir: Path, *patterns: str) -> None:
    """Remove leftover temporary files and directories matching patterns."""
    for pattern in patterns:
        for leftover in tmp_dir.glob(pattern):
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


def export_artifacts(
    store: LocalStore,
    artifact_ids: Iterable[str] | None = None,
    *,
    batch_bytes: int = EXPORT_BATCH_BYTES,
) -> Generator[Path]:
    """Yield directories with one file for each artifact, named by its ID."""
    with store._file_lock(".export.lock"):
        remove_leftovers(store.tmp_dir, ".export-*")
        yield from _export_batches(store, artifact_ids, batch_bytes)


def _export_batches(
    store: LocalStore, artifact_ids: Iterable[str] | None, batch_bytes: int
) -> Generator[Path]:
    with store._connect() as conn:
        rows = conn.execute("SELECT artifact_id, sha256 FROM artifacts")
        known = dict(rows)
    wanted = set(known if artifact_ids is None else artifact_ids)
    if missing := wanted - known.keys():
        raise ArtifactNotFoundError(f"artifact not found: {min(missing)}")
    archived = store.cold_archive.list_blobs() if store.cold_archive else {}
    remaining = deque(sorted(wanted, key=lambda i: archived.get(known[i], "")))
    while remaining:
        with _exported(store, remaining, batch_bytes) as directory:
            yield directory


@contextlib.contextmanager
def _exported(
    store: LocalStore, remaining: deque[str], batch_bytes: int
) -> Generator[Path]:
    with tempfile.TemporaryDirectory(prefix=".export-", dir=store.tmp_dir) as tmp:
        staged = Path(tmp) / "staged"
        exported = Path(tmp) / "exported"
        exported.mkdir()
        content: dict[str, str] = {}
        cold: set[str] = set()
        total = 0
        with store._file_lock(".store.lock"), store._connect() as conn:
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
                    os.link(store.blob_path(sha256), link)
                except FileNotFoundError:
                    cold.add(sha256)
        if cold:
            if store.cold_archive is None:
                raise StoreError(f"local blob not found: {min(cold)}")
            store.cold_archive.restore(cold, staged)
        buf = bytearray(_COPY_BUFFER_BYTES)
        for artifact_id, sha256 in content.items():
            src_path = staged / blob_relpath(sha256)
            copy = exported / artifact_id
            if _copy_and_hash(src_path, copy, buf) != sha256:
                raise StoreError(f"blob integrity mismatch for {sha256}")
        shutil.rmtree(staged)
        yield exported
