"""Cold archive protocol and rclone-backed implementation."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Protocol

from agentkit.store._types import StoreError

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _rclone_error(action: str, proc: subprocess.CompletedProcess[str]) -> StoreError:
    detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
    return StoreError(f"rclone {action} failed: {detail}")


class ColdArchive(Protocol):
    """Content-addressed cold storage backend for blobs and catalog snapshots."""

    def list_blobs(self) -> set[str]:
        """Return SHA-256 hashes of all blobs present in cold storage."""
        ...

    def put_blob(self, sha256: str, local_path: Path) -> None:
        """Upload local_path to cold storage under its SHA-256 content address."""
        ...

    def get_blob(self, sha256: str, dest_path: Path) -> None:
        """Download the blob for sha256 from cold storage to dest_path."""
        ...

    def put_catalog(self, local_path: Path) -> None:
        """Upload a consistent SQLite catalog snapshot to cold storage."""
        ...

    def get_catalog(self, dest_path: Path) -> None:
        """Download the SQLite catalog snapshot from cold storage to dest_path."""
        ...


class RcloneArchive:
    """ColdArchive backed by an rclone remote or local path."""

    def __init__(self, remote: str, *, rclone_bin: str = "rclone") -> None:
        cleaned = remote.rstrip("/")
        if not cleaned:
            raise StoreError("cold archive remote must not be empty")
        self.remote = cleaned
        self._rclone = rclone_bin

    def _remote_path(self, rel: str) -> str:
        sep = "" if self.remote.endswith(":") else "/"
        return f"{self.remote}{sep}{rel}"

    def _run(
        self,
        args: list[str],
        *,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        try:
            proc = subprocess.run(
                [self._rclone, *args],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise StoreError(f"failed to run rclone: {exc}") from exc
        if check and proc.returncode != 0:
            raise _rclone_error(args[0], proc)
        return proc

    def list_blobs(self) -> set[str]:
        proc = self._run(
            ["lsf", "-R", "--files-only", self._remote_path("blobs")],
            check=False,
        )
        if proc.returncode == 3:
            return set()
        if proc.returncode != 0:
            raise _rclone_error("lsf", proc)
        found: set[str] = set()
        for line in proc.stdout.splitlines():
            name = line.strip().rsplit("/", 1)[-1]
            if _SHA256_RE.fullmatch(name):
                found.add(name)
        return found

    def put_blob(self, sha256: str, local_path: Path) -> None:
        self._run(
            [
                "copyto",
                "--ignore-existing",
                str(local_path),
                self._remote_path(f"blobs/{sha256[:2]}/{sha256}"),
            ]
        )

    def get_blob(self, sha256: str, dest_path: Path) -> None:
        self._run(
            [
                "copyto",
                self._remote_path(f"blobs/{sha256[:2]}/{sha256}"),
                str(dest_path),
            ]
        )

    def put_catalog(self, local_path: Path) -> None:
        self._run(["copyto", str(local_path), self._remote_path("catalog.sqlite3")])

    def get_catalog(self, dest_path: Path) -> None:
        self._run(["copyto", self._remote_path("catalog.sqlite3"), str(dest_path)])
