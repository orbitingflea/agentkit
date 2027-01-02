"""Does each step that the store program asks for during a sync."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import sqlite3
from collections.abc import Callable, Iterable
from pathlib import Path

from agentkit._store_access._core import follow
from agentkit._store_access._types import StoreError, SyncResult
from agentkit.store._archive import ResticArchive, blob_relpath

_CATALOG = "catalog.sqlite3"
SQLITE_TIMEOUT_SECONDS = 60.0


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file as lowercase hex digits."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class _Steps:
    def __init__(
        self,
        data_dir: Path,
        archive: ResticArchive,
        work: Path,
        store_lock: Callable[[], contextlib.AbstractContextManager[object]],
    ) -> None:
        self._data_dir = data_dir
        self._archive = archive
        self._work = work
        self._snapshot = work / "snapshot"
        self._readback = work / "readback"
        self._fresh_cache = work / "restic-cache"
        self._store_lock = store_lock
        self._archived: set[str] = set()
        self.held = contextlib.ExitStack()
        self.workspace = contextlib.ExitStack()
        self.result: SyncResult | None = None

    def act(self, directive: list[str]) -> list[str] | None:
        """Do one step and return what the program must know about it."""
        match directive:
            case ["capture"]:
                return self._capture()
            case ["link", *names]:
                return self._link(names)
            case ["hash", *names]:
                return ["hashed", *_hashes(self._snapshot, names)]
            case ["back_up"]:
                self._archived.update(self._archive.backup(self._snapshot))
                return ["backed_up"]
            case ["survey"]:
                return self._survey()
            case ["read_back", *names]:
                self._archive.restore(
                    names, self._readback, cache_dir=self._fresh_cache
                )
                return ["restored", *_hashes(self._readback, names)]
            case ["delete", *names]:
                with self._store_lock():
                    for sha256 in names:
                        (self._data_dir / blob_relpath(sha256)).unlink(missing_ok=True)
                return ["deleted"]
            case ["finish", *counts]:
                self.result = SyncResult(*map(int, counts))
                return None
            case ["fail", "overlap"]:
                raise StoreError("the cold repository and the store share a directory")
            case ["fail", "local_damage", sha256]:
                raise StoreError(f"local blob integrity mismatch for {sha256}")
            case ["fail", "archive_damage", sha256]:
                raise StoreError(f"cold blob integrity mismatch for {sha256}")
        raise StoreError(f"unexpected step from the store program: {directive}")

    def _capture(self) -> list[str]:
        shutil.rmtree(self._work, ignore_errors=True)
        self._work.mkdir()
        self.workspace.callback(shutil.rmtree, self._work, ignore_errors=True)
        self._archived = set(self._archive.list_blobs())
        self.held.enter_context(self._store_lock())
        self._snapshot.mkdir()
        with (
            contextlib.closing(
                sqlite3.connect(
                    self._data_dir / _CATALOG, timeout=SQLITE_TIMEOUT_SECONDS
                )
            ) as source,
            contextlib.closing(sqlite3.connect(self._snapshot / _CATALOG)) as copy,
        ):
            source.backup(copy)
            rows = copy.execute("SELECT DISTINCT sha256 FROM artifacts").fetchall()
        report = ["captured"]
        for (sha256,) in rows:
            report += (sha256, str(int(sha256 in self._archived)))
        return report

    def _link(self, names: list[str]) -> list[str]:
        for sha256 in names:
            link = self._snapshot / blob_relpath(sha256)
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(self._data_dir / blob_relpath(sha256), link)
            except FileNotFoundError as exc:
                raise StoreError(f"missing local blob for snapshot: {sha256}") from exc
        self.held.close()
        return ["linked"]

    def _survey(self) -> list[str]:
        report = ["surveyed"]
        for path in sorted(self._data_dir.glob("blobs/*/*")):
            with contextlib.suppress(FileNotFoundError):
                stat = path.stat()
                report += (
                    path.name,
                    str(stat.st_size),
                    str(max(0, stat.st_mtime_ns)),
                    str(int(path.name in self._archived)),
                )
        return report


def _hashes(root: Path, names: Iterable[str]) -> list[str]:
    return [sha256_file(root / blob_relpath(name)) for name in names]


def sync(
    data_dir: Path,
    archive: ResticArchive,
    work: Path,
    store_lock: Callable[[], contextlib.AbstractContextManager[object]],
    max_cache_bytes: int | None,
) -> SyncResult:
    """Archive new content with the catalog, then delete what the limit asks for."""
    steps = _Steps(data_dir, archive, work, store_lock)
    start = [
        "sync",
        "" if max_cache_bytes is None else str(max_cache_bytes),
        archive.repository,
        os.path.realpath(archive.repository.removeprefix("local:")),
        os.path.realpath(data_dir),
        os.path.realpath(data_dir / "blobs"),
        os.path.realpath(work),
    ]
    with steps.workspace, steps.held:
        follow(start, steps.act)
    assert steps.result is not None
    return steps.result
