"""Cold archive protocol and rclone-backed implementation."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from agentkit.store._types import StoreError


class ColdArchive(Protocol):
    """Remote storage backend for content-addressed blobs and catalog backups."""

    def put_blob(self, sha256: str, local_path: Path) -> None:
        """Upload local_path to the cold archive under sha256."""

    def get_blob(self, sha256: str, dest_path: Path) -> None:
        """Download the blob for sha256 into dest_path."""

    def put_catalog(self, local_path: Path) -> None:
        """Upload a SQLite catalog snapshot to the cold archive."""

    def get_catalog(self, dest_path: Path) -> None:
        """Download the latest SQLite catalog snapshot into dest_path."""


class RcloneArchive:
    """ColdArchive backed by the rclone CLI over a single remote prefix."""

    def __init__(self, remote_root: str, *, rclone_bin: str = "rclone") -> None:
        cleaned = remote_root.rstrip("/")
        if not cleaned:
            raise StoreError("cold remote prefix must not be empty")
        self.remote_root = cleaned
        self._rclone_bin = rclone_bin

    def blob_remote(self, sha256: str) -> str:
        """Return the remote path derived from content hash sha256."""
        return f"{self.remote_root}/blobs/{sha256[:2]}/{sha256}"

    def catalog_remote(self) -> str:
        """Return the remote path for the catalog backup."""
        return f"{self.remote_root}/catalog/catalog.sqlite3"

    def _run(self, *args: str) -> None:
        binary = shutil.which(self._rclone_bin)
        if binary is None:
            raise StoreError(f"rclone binary not found: {self._rclone_bin}")
        proc = subprocess.run(
            [binary, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (
                proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            )
            raise StoreError(f"rclone {args[0]} failed: {detail}")

    def put_blob(self, sha256: str, local_path: Path) -> None:
        """Upload local_path to the content-addressed cold path."""
        self._run("copyto", str(local_path), self.blob_remote(sha256))

    def get_blob(self, sha256: str, dest_path: Path) -> None:
        """Download the content-addressed cold blob into dest_path."""
        self._run("copyto", self.blob_remote(sha256), str(dest_path))

    def put_catalog(self, local_path: Path) -> None:
        """Upload a catalog snapshot to the cold archive."""
        self._run("copyto", str(local_path), self.catalog_remote())

    def get_catalog(self, dest_path: Path) -> None:
        """Download the catalog snapshot from the cold archive."""
        self._run("copyto", self.catalog_remote(), str(dest_path))
