from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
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
    issue_token,
    restore_catalog,
    serve,
)


class FakeColdArchive:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.catalog: bytes | None = None
        self.put_calls: list[str] = []
        self.get_calls: list[str] = []
        self.on_put_blob = None

    def list_blobs(self) -> set[str]:
        return set(self.blobs)

    def put_blob(self, sha256: str, local_path: Path) -> None:
        self.put_calls.append(sha256)
        if self.on_put_blob is not None:
            self.on_put_blob(sha256, local_path)
        self.blobs[sha256] = local_path.read_bytes()

    def get_blob(self, sha256: str, dest_path: Path) -> None:
        self.get_calls.append(sha256)
        if sha256 not in self.blobs:
            raise StoreError(f"remote blob {sha256} not found")
        dest_path.write_bytes(self.blobs[sha256])

    def put_catalog(self, local_path: Path) -> None:
        self.catalog = local_path.read_bytes()

    def get_catalog(self, dest_path: Path) -> None:
        if self.catalog is None:
            raise StoreError("remote catalog not found")
        dest_path.write_bytes(self.catalog)


def _put(store: LocalStore, artifact_id: str, payload: bytes, owner: str = "alice"):
    chunks = iter([payload])
    with store.stage_upload(lambda _n: next(chunks, b"")) as staged:
        return store.put_artifact(
            artifact_id, owner, "application/octet-stream", staged
        )


def test_sync_lru_eviction_and_cold_rehydration(tmp_path: Path) -> None:
    archive = FakeColdArchive()
    store = LocalStore(tmp_path / "data", cold_archive=archive, max_cache_bytes=20)

    a = _put(store, "1" * 32, b"a" * 10)
    b = _put(store, "2" * 32, b"b" * 10)
    c = _put(store, "3" * 32, b"c" * 10)

    os.utime(store.blob_path(a.sha256), (1000, 1000))
    os.utime(store.blob_path(b.sha256), (2000, 2000))
    os.utime(store.blob_path(c.sha256), (3000, 3000))

    opened = store.open_artifact(a.artifact_id)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"a" * 10

    result = store.sync_cold()
    assert result.uploaded_blobs == 3
    assert result.evicted_blobs == 1
    assert result.evicted_bytes == 10
    assert result.cached_bytes == 20
    assert store.blob_path(a.sha256).is_file()
    assert not store.blob_path(b.sha256).exists()
    assert store.blob_path(c.sha256).is_file()

    result2 = store.sync_cold()
    assert result2.uploaded_blobs == 0
    assert result2.evicted_blobs == 0
    assert archive.put_calls == sorted([a.sha256, b.sha256, c.sha256])

    fetched = store.open_artifact(b.artifact_id)
    assert fetched is not None
    with fetched[1] as handle:
        assert handle.read() == b"b" * 10
    assert store.blob_path(b.sha256).is_file()
    assert archive.get_calls == [b.sha256]

    reopened = store.open_artifact(b.artifact_id)
    assert reopened is not None
    with reopened[1] as handle:
        assert handle.read() == b"b" * 10
    assert archive.get_calls == [b.sha256]
    assert list((tmp_path / "data" / "tmp").iterdir()) == []


def test_sync_concurrent_overwrite_publishes_consistent_snapshot(
    tmp_path: Path,
) -> None:
    archive = FakeColdArchive()
    store = LocalStore(tmp_path / "data", cold_archive=archive, max_cache_bytes=0)

    original = _put(store, "a" * 32, b"original payload")
    replaced_holder: list[str] = []

    def overwrite_mid_sync(sha256: str, _local_path: Path) -> None:
        if sha256 == original.sha256 and not replaced_holder:
            updated = _put(store, "a" * 32, b"replacement payload")
            replaced_holder.append(updated.sha256)
            assert not store.blob_path(original.sha256).exists()

    archive.on_put_blob = overwrite_mid_sync
    res1 = store.sync_cold()
    assert res1.uploaded_blobs == 1
    assert original.sha256 in archive.blobs
    assert len(replaced_holder) == 1
    new_sha = replaced_holder[0]
    assert new_sha not in archive.blobs
    assert store.blob_path(new_sha).is_file()

    snap_path = tmp_path / "snap.sqlite3"
    assert archive.catalog is not None
    snap_path.write_bytes(archive.catalog)
    conn = sqlite3.connect(snap_path)
    try:
        shas = {r[0] for r in conn.execute("SELECT DISTINCT sha256 FROM artifacts")}
    finally:
        conn.close()
    assert shas <= set(archive.blobs)

    archive.on_put_blob = None
    res2 = store.sync_cold()
    assert res2.uploaded_blobs == 1
    assert new_sha in archive.blobs
    assert not store.blob_path(new_sha).exists()
    assert list((tmp_path / "data" / "tmp").iterdir()) == []


def test_corrupt_cold_blob_rejected(tmp_path: Path) -> None:
    archive = FakeColdArchive()
    store = LocalStore(tmp_path / "data", cold_archive=archive, max_cache_bytes=0)
    art = _put(store, "4" * 32, b"valid bytes")
    store.sync_cold()
    assert not store.blob_path(art.sha256).exists()

    archive.blobs[art.sha256] = b"tampered"
    with pytest.raises(StoreError, match="checksum mismatch"):
        store.open_artifact(art.artifact_id)
    assert not store.blob_path(art.sha256).exists()
    assert list((tmp_path / "data" / "tmp").iterdir()) == []


def test_restore_catalog_and_refuse_overwrite(tmp_path: Path) -> None:
    archive = FakeColdArchive()
    src_store = LocalStore(tmp_path / "src", cold_archive=archive, max_cache_bytes=0)
    art = _put(src_store, "5" * 32, b"disaster recovery payload")
    src_store.sync_cold()

    dst_dir = tmp_path / "dst"
    count = restore_catalog(dst_dir, archive)
    assert count == 1

    with pytest.raises(StoreError, match="catalog already exists"):
        restore_catalog(dst_dir, archive)

    restored = LocalStore(dst_dir, cold_archive=archive)
    opened = restored.open_artifact(art.artifact_id)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"disaster recovery payload"


def test_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="non-negative"):
        LocalStore(tmp_path / "neg", max_cache_bytes=-1)
    with pytest.raises(StoreError, match="not configured"):
        LocalStore(tmp_path / "no-cold").sync_cold()
    with pytest.raises(StoreError, match="must not be empty"):
        RcloneArchive("///")


def test_rclone_archive_with_stub_binary(tmp_path: Path) -> None:
    stub = tmp_path / "fake-rclone"
    stub.write_text(
        f"""#!{sys.executable}
import shutil, sys
from pathlib import Path

args = sys.argv[1:]
cmd = args[0]
if cmd == "lsf":
    target = Path(args[-1])
    if not target.exists():
        sys.stderr.write("directory not found\\n")
        raise SystemExit(3)
    for p in sorted(target.rglob("*")):
        if p.is_file():
            print(p.relative_to(target).as_posix())
    raise SystemExit(0)
if cmd == "copyto":
    ignore_existing = "--ignore-existing" in args
    paths = [a for a in args[1:] if not a.startswith("--")]
    src, dst = Path(paths[0]), Path(paths[1])
    if not src.is_file():
        sys.stderr.write("not found\\n")
        raise SystemExit(3)
    if ignore_existing and dst.exists():
        raise SystemExit(0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    raise SystemExit(0)
sys.stderr.write("unsupported\\n")
raise SystemExit(1)
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)

    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=str(stub))
    assert archive.list_blobs() == set()

    store = LocalStore(tmp_path / "data", cold_archive=archive, max_cache_bytes=0)
    art = _put(store, "6" * 32, b"stub rclone payload")
    res = store.sync_cold()
    assert res.uploaded_blobs == 1
    assert res.evicted_blobs == 1
    assert archive.list_blobs() == {art.sha256}

    opened = store.open_artifact(art.artifact_id)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"stub rclone payload"

    restored_dir = tmp_path / "restored"
    assert restore_catalog(restored_dir, archive) == 1

    bad_archive = RcloneArchive(str(remote_dir), rclone_bin=str(tmp_path / "missing"))
    with pytest.raises(StoreError, match="failed to run rclone"):
        bad_archive.list_blobs()


@pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")
def test_rclone_archive_and_cli_end_to_end(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote"
    data_dir = tmp_path / "data"
    tokens_path = tmp_path / "tokens.json"
    token = issue_token(tokens_path, "host")

    archive = RcloneArchive(str(remote_dir))
    assert archive.list_blobs() == set()

    server = serve(
        data_dir=data_dir,
        tokens_path=tokens_path,
        host="127.0.0.1",
        port=0,
        cold_archive=archive,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}"

    try:
        client = StoreClient(url, token)
        art_text = client.upload_bytes(
            b"cold tier e2e payload", content_type="text/plain"
        )
        art_second = client.upload_bytes(
            b"second blob", content_type="application/octet-stream"
        )

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "agentkit",
                "store",
                "sync",
                "--data-dir",
                str(data_dir),
                "--cold-remote",
                str(remote_dir),
                "--max-cache-bytes",
                "0",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        summary = json.loads(proc.stdout)
        assert summary["uploaded_blobs"] == 2
        assert summary["evicted_blobs"] == 2
        assert summary["cached_bytes"] == 0

        blob_text = data_dir / "blobs" / art_text.sha256[:2] / art_text.sha256
        blob_second = data_dir / "blobs" / art_second.sha256[:2] / art_second.sha256
        assert not blob_text.exists()
        assert not blob_second.exists()
        assert archive.list_blobs() == {art_text.sha256, art_second.sha256}
        assert (remote_dir / "catalog.sqlite3").is_file()

        assert client.download_bytes(art_text.artifact_id) == b"cold tier e2e payload"
        assert client.download_bytes(art_second.artifact_id) == b"second blob"
        assert blob_text.is_file()
        assert hashlib.sha256(blob_text.read_bytes()).hexdigest() == art_text.sha256

        restored_dir = tmp_path / "restored"
        restore_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "agentkit",
                "store",
                "restore",
                "--data-dir",
                str(restored_dir),
                "--cold-remote",
                str(remote_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert restore_proc.returncode == 0, restore_proc.stdout + restore_proc.stderr
        assert "Restored 2 artifacts" in restore_proc.stdout
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
