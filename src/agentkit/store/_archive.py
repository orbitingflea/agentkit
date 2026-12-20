"""Rclone-backed cold archive for content-addressed blobs and catalog snapshots."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from agentkit.store._types import StoreError

_RCLONE_DIR_NOT_FOUND = 3


class RcloneArchive:
    """Cold archive storing blobs by content hash and catalog snapshots via rclone."""

    def __init__(self, remote: str, *, rclone_bin: str = "rclone") -> None:
        normalized = remote.strip().rstrip("/")
        if not normalized:
            raise StoreError("cold archive remote must not be empty")
        self.remote = normalized
        self._prefix = normalized if normalized.endswith(":") else f"{normalized}/"
        self.rclone_bin = rclone_bin

    def _remote_path(self, rel: str) -> str:
        return f"{self._prefix}{rel}"

    def _blob_remote(self, sha256: str) -> str:
        return self._remote_path(f"blobs/{sha256[:2]}/{sha256}")

    def _run(
        self,
        *args: str,
        ok_codes: tuple[int, ...] = (0,),
    ) -> subprocess.CompletedProcess[str]:
        try:
            proc = subprocess.run(
                [self.rclone_bin, *args],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise StoreError(f"failed to run {self.rclone_bin}: {exc}") from exc
        if proc.returncode not in ok_codes:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise StoreError(f"rclone {args[0]} failed: {detail}")
        return proc

    def list_blobs(self) -> dict[str, int]:
        """List archived blob sizes keyed by relative shard path (<shard>/<sha256>)."""
        proc = self._run(
            "lsjson",
            "-R",
            "--files-only",
            self._remote_path("blobs"),
            ok_codes=(0, _RCLONE_DIR_NOT_FOUND),
        )
        if proc.returncode == _RCLONE_DIR_NOT_FOUND:
            return {}
        try:
            entries = json.loads(proc.stdout)
        except ValueError as exc:
            raise StoreError(f"invalid rclone lsjson output: {exc}") from exc
        return {entry["Path"]: entry["Size"] for entry in entries}

    def put_blob(self, sha256: str, src_path: Path) -> None:
        """Upload one local blob to its content-addressed cold path."""
        self._run("copyto", str(src_path), self._blob_remote(sha256))

    def get_blob(self, sha256: str, dest_path: Path) -> None:
        """Download one content-addressed blob from cold storage into dest_path."""
        self._run("copyto", self._blob_remote(sha256), str(dest_path))

    def put_catalog(self, src_path: Path, snapshot_name: str) -> None:
        """Upload an immutable SQLite catalog snapshot to cold storage."""
        self._run(
            "copyto",
            str(src_path),
            self._remote_path(f"catalogs/{snapshot_name}"),
        )
