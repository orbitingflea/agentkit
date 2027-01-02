"""Append-only restic archive for content-addressed blobs and catalog snapshots."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentkit._store_access._types import StoreError, StoreValidationError

_BACKEND_SCHEME_RE = re.compile(r"[a-z][a-z0-9]+")
_BLOB_PATH_RE = re.compile(r"/blobs/[0-9a-f]{2}/([0-9a-f]{64})$")
_RCLONE_ARGS = "serve restic --stdio --drive-use-trash=false"
_PACK_SIZE_MIB = 64
_SMALL_PACK_MIB = 48
_PARALLEL_RESTORES = 4
_RESTIC_LOCK_EXIT_CODE = 11


class _ResticCommandError(StoreError):
    def __init__(self, command: str, returncode: int, detail: str) -> None:
        self.command = command
        self.returncode = returncode
        self.detail = detail
        super().__init__(
            f"restic {command} failed with exit code {returncode}: {detail}"
        )


def blob_relpath(sha256: str) -> Path:
    """Return the relative path that names a blob locally and in the archive."""
    return Path("blobs", sha256[:2], sha256)


def _local_repository_path(repository: str) -> str | None:
    kind, sep, rest = repository.partition(":")
    if not sep or not _BACKEND_SCHEME_RE.fullmatch(kind):
        return repository
    if kind == "local":
        return rest
    return None


class ResticArchive:
    """Archive whose snapshot paths identify blobs by content hash.

    The repository is a restic URL or an absolute path.
    """

    def __init__(
        self,
        repository: str,
        password_file: Path,
        *,
        restic_bin: str = "restic",
    ) -> None:
        local_path = _local_repository_path(repository)
        if local_path is not None and not os.path.isabs(local_path):
            raise StoreValidationError(
                "cold repository must be a restic URL or absolute path"
            )
        self.repository = repository
        self._command = (
            restic_bin,
            "--repo",
            repository,
            "--password-file",
            str(password_file.absolute()),
        )
        self._lock = threading.Lock()
        self.snapshot_by_blob: dict[str, str] = {}

    def _run(
        self,
        *args: str,
        cwd: Path | None = None,
        stdin: bytes = b"",
        may_delete: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        rclone_args = _RCLONE_ARGS if may_delete else f"{_RCLONE_ARGS} --append-only"
        try:
            proc = subprocess.run(
                [*self._command, f"--option=rclone.args={rclone_args}", *args],
                cwd=cwd,
                input=stdin,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            raise StoreError(f"failed to run {self._command[0]}: {exc}") from exc
        if proc.returncode != 0:
            detail = proc.stderr.decode(errors="replace").strip()
            raise _ResticCommandError(args[0], proc.returncode, detail)
        return proc

    def list_blobs(self) -> dict[str, str]:
        """Return the snapshot ID holding each blob, from complete snapshots only."""
        proc = self._run("snapshots", "--json", "--no-lock")
        blobs: dict[str, str] = {}
        try:
            snapshots = json.loads(proc.stdout)
            if not isinstance(snapshots, list):
                raise TypeError("expected snapshot list")
            for snapshot in snapshots:
                if not isinstance(snapshot, dict):
                    raise TypeError("expected snapshot object")
                paths = snapshot["paths"]
                if not isinstance(paths, list):
                    raise TypeError("expected snapshot paths list")
                if snapshot["summary"]["total_files_processed"] != len(paths):
                    continue
                snapshot_id = snapshot["id"]
                if not isinstance(snapshot_id, str) or not snapshot_id:
                    raise TypeError("expected snapshot id string")
                for path in paths:
                    if match := _BLOB_PATH_RE.search(path):
                        blobs[match[1]] = snapshot_id
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise StoreError(f"malformed restic snapshots output: {exc}") from exc
        with self._lock:
            self.snapshot_by_blob = {**self.snapshot_by_blob, **blobs}
        return blobs

    def backup(self, root: Path) -> dict[str, str]:
        """Store every file below root as one snapshot and return archived blob snapshots."""
        files = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())
        args = (
            "backup",
            "--json",
            "--quiet",
            "--no-scan",
            "--host=agentkit-store",
            f"--pack-size={_PACK_SIZE_MIB}",
            "--files-from-raw=-",
        )
        stdin = b"".join(os.fsencode(path) + b"\0" for path in files)
        try:
            proc = self._run(*args, cwd=root, stdin=stdin)
        except _ResticCommandError as exc:
            if exc.returncode != _RESTIC_LOCK_EXIT_CODE:
                raise
            self._run("unlock", "--quiet")
            proc = self._run(*args, cwd=root, stdin=stdin)
        try:
            summary = json.loads(proc.stdout.splitlines()[-1])
            if not isinstance(summary, dict):
                raise TypeError("expected backup summary object")
            snapshot = summary["snapshot_id"]
            if not isinstance(snapshot, str) or not snapshot:
                raise TypeError("expected snapshot_id string")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise StoreError(f"malformed restic backup output: {exc}") from exc
        added: dict[str, str] = {}
        for path in files:
            if match := _BLOB_PATH_RE.search(f"/{path}"):
                added[match[1]] = snapshot
        if added:
            with self._lock:
                self.snapshot_by_blob = {**self.snapshot_by_blob, **added}
        return added

    def restore(
        self, blobs: Iterable[str], target: Path, *, cache_dir: Path | None = None
    ) -> None:
        """Restore blobs below target at their content-addressed paths.

        An empty cache_dir makes restic read everything from the repository. The
        default cache can hold metadata that is already damaged in the repository.
        It also allows only one try, so that every file comes from a single restore.
        """
        wanted = set(blobs)
        known = self.snapshot_by_blob
        if not wanted <= known.keys():
            known = self.list_blobs()
        if missing := wanted - known.keys():
            raise StoreError(f"cold blob not found: {min(missing)}")
        by_snapshot: defaultdict[str, list[str]] = defaultdict(list)
        for sha256 in sorted(wanted):
            by_snapshot[known[sha256]].append(f"/{blob_relpath(sha256)}\n")

        def restore_from(snapshot: str) -> None:
            command = [
                "restore",
                snapshot,
                "--quiet",
                "--no-lock",
                *((f"--cache-dir={cache_dir.absolute()}",) if cache_dir else ()),
                f"--target={target.absolute()}",
                "--include-file=/dev/stdin",
            ]
            patterns = "".join(by_snapshot[snapshot]).encode()
            try:
                self._run(*command, stdin=patterns)
            except StoreError:
                if cache_dir:
                    raise
                # A merge can delete a pack after restic has looked up its place.
                self._run(*command, stdin=patterns)

        with ThreadPoolExecutor(_PARALLEL_RESTORES) as pool:
            list(pool.map(restore_from, by_snapshot))

    def merge_packs(self) -> None:
        """Rewrite small packs as large ones, and keep every snapshot.

        No backup may run at the same time.
        """
        # A backup that was killed leaves a lock, which would stop the merge.
        self._run("unlock", "--quiet")
        self._run(
            "prune",
            "--quiet",
            f"--pack-size={_PACK_SIZE_MIB}",
            f"--repack-smaller-than={_SMALL_PACK_MIB}M",
            "--max-unused=unlimited",
            may_delete=True,
        )
