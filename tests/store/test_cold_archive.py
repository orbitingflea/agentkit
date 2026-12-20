from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from agentkit.store import (
    LocalStore,
    RcloneArchive,
    StoreClient,
    StoreError,
    StoreHttpError,
    issue_token,
    restore_catalog,
    serve,
)


class _DirColdArchive:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.put_calls = 0
        self.get_calls = 0

    def blob_path(self, sha256: str) -> Path:
        return self.root / "blobs" / sha256[:2] / sha256

    def catalog_path(self) -> Path:
        return self.root / "catalog" / "catalog.sqlite3"

    def put_blob(self, sha256: str, local_path: Path) -> None:
        self.put_calls += 1
        dest = self.blob_path(sha256)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)

    def get_blob(self, sha256: str, dest_path: Path) -> None:
        self.get_calls += 1
        src = self.blob_path(sha256)
        if not src.is_file():
            raise StoreError(f"missing cold blob: {sha256}")
        shutil.copy2(src, dest_path)

    def put_catalog(self, local_path: Path) -> None:
        dest = self.catalog_path()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)

    def get_catalog(self, dest_path: Path) -> None:
        src = self.catalog_path()
        if not src.is_file():
            raise StoreError("missing cold catalog")
        shutil.copy2(src, dest_path)


def _put(store: LocalStore, artifact_id: str, payload: bytes) -> str:
    chunks = iter([payload])
    with store.stage_upload(lambda _n: next(chunks, b"")) as staged:
        artifact = store.put_artifact(
            artifact_id, "alice", "application/octet-stream", staged
        )
    return artifact.sha256


def test_sync_cold_eviction_lru_and_read_through(tmp_path: Path) -> None:
    cold = _DirColdArchive(tmp_path / "cold")
    store = LocalStore(tmp_path / "data", cold_archive=cold, cache_max_bytes=15)

    sha_a = _put(store, "a" * 32, b"A" * 10)
    sha_b = _put(store, "b" * 32, b"B" * 10)
    os.utime(store.blob_path(sha_a), (1000, 1000))
    os.utime(store.blob_path(sha_b), (2000, 2000))

    opened_a = store.open_artifact("a" * 32)
    assert opened_a is not None
    opened_a[1].close()

    report = store.sync_cold()
    assert report.uploaded == 2
    assert report.evicted == 1
    assert report.evicted_bytes == 10
    assert store.blob_path(sha_a).is_file()
    assert not store.blob_path(sha_b).is_file()
    assert cold.blob_path(sha_b).read_bytes() == b"B" * 10
    assert cold.catalog_path().is_file()

    report2 = store.sync_cold()
    assert report2.uploaded == 0
    assert report2.evicted == 0

    opened_b = store.open_artifact("b" * 32)
    assert opened_b is not None
    with opened_b[1] as handle:
        assert handle.read() == b"B" * 10
    assert store.blob_path(sha_b).is_file()
    assert cold.get_calls == 1


def test_unarchived_blob_is_never_evicted(tmp_path: Path) -> None:
    cold = _DirColdArchive(tmp_path / "cold")
    store = LocalStore(tmp_path / "data", cold_archive=cold, cache_max_bytes=0)

    sha_unarchived = _put(store, "c" * 32, b"C" * 12)
    evicted, evicted_bytes = store._evict_hot_cache()
    assert evicted == 0
    assert evicted_bytes == 0
    assert store.blob_path(sha_unarchived).is_file()


def test_sync_fails_loud_on_missing_unarchived_blob(tmp_path: Path) -> None:
    cold = _DirColdArchive(tmp_path / "cold")
    store = LocalStore(tmp_path / "data", cold_archive=cold)
    sha = _put(store, "e" * 32, b"vanished")
    store.blob_path(sha).unlink()
    with pytest.raises(StoreError, match="local blob missing"):
        store.sync_cold()
    assert not cold.catalog_path().exists()


def test_http_cold_read_through_corruption_and_restore(tmp_path: Path) -> None:
    cold = _DirColdArchive(tmp_path / "cold")
    tokens_path = tmp_path / "tokens.json"
    token = issue_token(tokens_path, "alice")
    data_dir = tmp_path / "data"

    server = serve(
        data_dir=data_dir,
        tokens_path=tokens_path,
        host="127.0.0.1",
        port=0,
        cold_archive=cold,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}"
    try:
        client = StoreClient(url, token)
        art1 = client.upload_bytes(b"cold payload one", content_type="text/plain")
        art2 = client.upload_bytes(b"corrupt test", content_type="text/plain")

        syncer = LocalStore(data_dir, cold_archive=cold, cache_max_bytes=0)
        report = syncer.sync_cold()
        assert report.uploaded == 2
        assert report.evicted == 2
        assert not syncer.blob_path(art1.sha256).exists()

        assert client.download_bytes(art1.artifact_id) == b"cold payload one"

        cold.blob_path(art2.sha256).write_bytes(b"tampered bytes")
        with pytest.raises(StoreHttpError) as exc_info:
            client.download_bytes(art2.artifact_id)
        assert exc_info.value.status == 500
        assert not syncer.blob_path(art2.sha256).exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    recovered_dir = tmp_path / "recovered"
    restore_catalog(recovered_dir, cold)
    with pytest.raises(StoreError, match="refusing to overwrite"):
        restore_catalog(recovered_dir, cold)

    recovered_store = LocalStore(recovered_dir, cold_archive=cold)
    opened = recovered_store.open_artifact(art1.artifact_id)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"cold payload one"


def test_restore_rejects_corrupt_or_incomplete_catalog(tmp_path: Path) -> None:
    cold = _DirColdArchive(tmp_path / "cold")
    cold.catalog_path().parent.mkdir(parents=True, exist_ok=True)
    cold.catalog_path().write_bytes(b"not a sqlite file")
    with pytest.raises(StoreError, match="invalid catalog backup"):
        restore_catalog(tmp_path / "bad1", cold)

    cold.catalog_path().unlink()
    conn = sqlite3.connect(cold.catalog_path())
    try:
        conn.execute("CREATE TABLE artifacts (artifact_id TEXT PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(StoreError, match="invalid catalog backup"):
        restore_catalog(tmp_path / "bad2", cold)


def test_rclone_archive_and_cli_commands(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_rclone = fake_bin / "rclone"
    fake_rclone.write_text(
        "#!/usr/bin/env python3\n"
        "import shutil, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1] == 'copyto'\n"
        "src, dst = Path(sys.argv[2]), Path(sys.argv[3])\n"
        "dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "shutil.copy2(src, dst)\n",
        encoding="utf-8",
    )
    fake_rclone.chmod(stat.S_IRWXU)

    remote_root = tmp_path / "remote"
    data_dir = tmp_path / "data"
    store = LocalStore(data_dir)
    _put(store, "d" * 32, b"rclone payload")

    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
    }
    sync_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "store",
            "sync-cold",
            "--data-dir",
            str(data_dir),
            "--cold-remote",
            str(remote_root),
            "--cache-max-bytes",
            "0",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert sync_proc.returncode == 0, sync_proc.stderr
    summary = json.loads(sync_proc.stdout)
    assert summary == {
        "evicted": 1,
        "evicted_bytes": len(b"rclone payload"),
        "uploaded": 1,
    }

    restored_dir = tmp_path / "restored"
    restore_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "store",
            "restore-catalog",
            "--data-dir",
            str(restored_dir),
            "--cold-remote",
            str(remote_root),
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert restore_proc.returncode == 0, restore_proc.stderr
    archive = RcloneArchive(str(remote_root), rclone_bin=str(fake_rclone))
    restored_store = LocalStore(restored_dir, cold_archive=archive)
    opened = restored_store.open_artifact("d" * 32)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"rclone payload"
