from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agentkit.store import (
    LocalStore,
    RcloneArchive,
    StoreClient,
    StoreError,
    StoreHttpError,
    issue_token,
    serve,
)

_FAKE_RCLONE = """#!{python}
import json
import shutil
import sys
from pathlib import Path

args = sys.argv[1:]
if args[:3] == ["lsjson", "-R", "--files-only"]:
    root = Path(args[3])
    if not root.exists():
        print("directory not found", file=sys.stderr)
        sys.exit(3)
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            entries.append(
                {{
                    "Path": path.relative_to(root).as_posix(),
                    "Name": path.name,
                    "Size": path.stat().st_size,
                    "IsDir": False,
                }}
            )
    print(json.dumps(entries))
    sys.exit(0)
if args[:1] == ["copyto"] and len(args) == 3:
    src = Path(args[1])
    dst = Path(args[2])
    if not src.is_file():
        print(f"not found: {{src}}", file=sys.stderr)
        sys.exit(1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    sys.exit(0)
print(f"unsupported args: {{args}}", file=sys.stderr)
sys.exit(1)
"""


@pytest.fixture
def rclone_bin(tmp_path: Path) -> str:
    installed = shutil.which("rclone")
    if installed is not None:
        return installed
    script = tmp_path / "bin" / "rclone"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(_FAKE_RCLONE.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)
    return str(script)


def _put_bytes(
    store: LocalStore,
    artifact_id: str,
    data: bytes,
    *,
    owner: str = "alice",
    content_type: str = "application/octet-stream",
) -> str:
    chunks = iter([data])
    with store.stage_upload(lambda _n: next(chunks, b"")) as staged:
        artifact = store.put_artifact(artifact_id, owner, content_type, staged)
    return artifact.sha256


def test_rclone_archive_remote_normalization(tmp_path: Path) -> None:
    assert RcloneArchive("gdrive:store/")._remote_path("catalog.sqlite3") == (
        "gdrive:store/catalog.sqlite3"
    )
    assert RcloneArchive("gdrive:store")._remote_path("blobs/ab/cd") == (
        "gdrive:store/blobs/ab/cd"
    )
    assert RcloneArchive("gdrive:")._remote_path("catalog.sqlite3") == (
        "gdrive:catalog.sqlite3"
    )
    assert RcloneArchive("gdrive:/")._remote_path("blobs") == "gdrive:blobs"
    local = RcloneArchive(f"{tmp_path}/archive/")
    assert local._remote_path("blobs") == f"{tmp_path}/archive/blobs"

    for bad in ("", "   ", "/"):
        with pytest.raises(StoreError, match="must not be empty"):
            RcloneArchive(bad)


def test_sync_cold_uploads_blobs_catalog_and_is_idempotent(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    sha_a = _put_bytes(store, "a" * 32, b"alpha payload")
    sha_b = _put_bytes(store, "b" * 32, b"beta payload")

    first = store.sync_cold()
    assert first.uploaded_blobs == 2
    assert first.skipped_blobs == 0
    assert first.evicted_blobs == 0
    assert first.evicted_bytes == 0

    assert (remote_dir / "blobs" / sha_a[:2] / sha_a).read_bytes() == b"alpha payload"
    assert (remote_dir / "blobs" / sha_b[:2] / sha_b).read_bytes() == b"beta payload"

    catalogs = sorted((remote_dir / "catalogs").glob("*.sqlite3"))
    assert len(catalogs) == 1
    conn = sqlite3.connect(catalogs[-1])
    try:
        rows = conn.execute(
            "SELECT artifact_id, sha256 FROM artifacts ORDER BY artifact_id"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("a" * 32, sha_a), ("b" * 32, sha_b)]

    second = store.sync_cold()
    assert second.uploaded_blobs == 0
    assert second.skipped_blobs == 2
    assert second.evicted_blobs == 0


def test_sync_cold_reuploads_size_mismatch_and_blocks_eviction_on_corruption(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    sha = _put_bytes(store, "1" * 32, b"full payload content")
    assert store.sync_cold().uploaded_blobs == 1

    remote_blob = remote_dir / "blobs" / sha[:2] / sha
    remote_blob.write_bytes(b"short")
    resync = store.sync_cold()
    assert resync.uploaded_blobs == 1
    assert resync.skipped_blobs == 0
    assert remote_blob.read_bytes() == b"full payload content"

    remote_blob.write_bytes(b"Xull payload content")
    with pytest.raises(StoreError, match="integrity mismatch"):
        store.sync_cold(max_cache_bytes=0)
    assert store.blob_path(sha).read_bytes() == b"full payload content"
    opened = store.open_artifact("1" * 32)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"full payload content"


def test_sync_after_local_loss_preserves_prior_catalog_snapshots(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    sha = _put_bytes(store, "e" * 32, b"preserved record")
    assert store.sync_cold().uploaded_blobs == 1
    before = sorted((remote_dir / "catalogs").glob("*.sqlite3"))
    assert len(before) == 1

    shutil.rmtree(data_dir)
    empty_store = LocalStore(data_dir, cold_archive=archive)
    assert empty_store.sync_cold().uploaded_blobs == 0
    after = sorted((remote_dir / "catalogs").glob("*.sqlite3"))
    assert len(after) == 2
    assert before[0] in after

    conn = sqlite3.connect(before[0])
    try:
        rows = conn.execute("SELECT artifact_id, sha256 FROM artifacts").fetchall()
    finally:
        conn.close()
    assert rows == [("e" * 32, sha)]


def test_eviction_and_cold_read_through_over_http(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    tokens_path = tmp_path / "tokens.json"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    token = issue_token(tokens_path, "alice")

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
    client = StoreClient(f"http://{host}:{port}", token)
    try:
        a1 = client.upload_bytes(b"1" * 60, content_type="text/plain")
        a2 = client.upload_bytes(b"2" * 60, content_type="text/plain")
        a3 = client.upload_bytes(b"3" * 60, content_type="text/plain")

        now = time.time()
        os.utime(server.store.blob_path(a1.sha256), (now - 300, now - 300))
        os.utime(server.store.blob_path(a2.sha256), (now - 200, now - 200))
        os.utime(server.store.blob_path(a3.sha256), (now - 100, now - 100))

        sync_store = LocalStore(data_dir, cold_archive=archive)
        res = sync_store.sync_cold(max_cache_bytes=120)
        assert res.uploaded_blobs == 3
        assert res.evicted_blobs == 1
        assert res.evicted_bytes == 60
        assert not server.store.blob_path(a1.sha256).exists()
        assert server.store.blob_path(a2.sha256).exists()
        assert server.store.blob_path(a3.sha256).exists()

        res2 = sync_store.sync_cold(max_cache_bytes=120)
        assert res2.uploaded_blobs == 0
        assert res2.skipped_blobs == 3
        assert res2.evicted_blobs == 0

        assert client.download_bytes(a1.artifact_id) == b"1" * 60
        assert server.store.blob_path(a1.sha256).read_bytes() == b"1" * 60
        assert list((data_dir / "tmp").iterdir()) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_eviction_never_deletes_unarchived_blobs(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    archived_sha = _put_bytes(store, "a" * 32, b"archived-blob")
    assert store.sync_cold(max_cache_bytes=0).evicted_blobs == 1
    assert not store.blob_path(archived_sha).exists()

    unarchived_sha = hashlib.sha256(b"not-in-cold").hexdigest()
    unarchived_path = store.blob_path(unarchived_sha)
    unarchived_path.parent.mkdir(parents=True, exist_ok=True)
    unarchived_path.write_bytes(b"not-in-cold")

    res = store.sync_cold(max_cache_bytes=0)
    assert res.evicted_blobs == 0
    assert unarchived_path.is_file()


def test_empty_initialized_store_still_evicts_archived_orphan(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    orphan = b"already backed up orphan"
    sha = hashlib.sha256(orphan).hexdigest()
    local_path = store.blob_path(sha)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(orphan)
    archive.put_blob(sha, local_path)

    res = store.sync_cold(max_cache_bytes=0)
    assert res.uploaded_blobs == 0
    assert res.skipped_blobs == 0
    assert res.evicted_blobs == 1
    assert res.evicted_bytes == len(orphan)
    assert not local_path.exists()


def test_missing_local_blob_and_corrupt_cold_blob_fail_loudly(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    sha = _put_bytes(store, "c" * 32, b"original")
    store.blob_path(sha).unlink()
    with pytest.raises(StoreError, match="missing local blob"):
        store.sync_cold()
    assert not (remote_dir / "catalogs").exists()

    sha2 = _put_bytes(store, "c" * 32, b"good data")
    assert store.sync_cold().uploaded_blobs == 1
    store.blob_path(sha2).unlink()
    (remote_dir / "blobs" / sha2[:2] / sha2).write_bytes(b"corrupted")

    with pytest.raises(StoreError, match="integrity mismatch"):
        store.open_artifact("c" * 32)
    assert not store.blob_path(sha2).exists()
    assert list((data_dir / "tmp").iterdir()) == []


def test_http_returns_500_on_corrupt_cold_blob(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    tokens_path = tmp_path / "tokens.json"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    token = issue_token(tokens_path, "alice")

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
    client = StoreClient(f"http://{host}:{port}", token)
    try:
        art = client.upload_bytes(b"valid payload")
        LocalStore(data_dir, cold_archive=archive).sync_cold(max_cache_bytes=0)
        (remote_dir / "blobs" / art.sha256[:2] / art.sha256).write_bytes(b"tampered")
        with pytest.raises(StoreHttpError) as exc_info:
            client.download_bytes(art.artifact_id)
        assert exc_info.value.status == 500
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_sync_cli_and_negative_cache_budget_rejected(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    store = LocalStore(
        data_dir,
        cold_archive=RcloneArchive(str(remote_dir), rclone_bin=rclone_bin),
    )
    sha = _put_bytes(store, "d" * 32, b"cli sync body")

    with pytest.raises(StoreError, match="non-negative"):
        store.sync_cold(max_cache_bytes=-1)

    bin_dir = str(Path(rclone_bin).parent)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}

    proc_ok = subprocess.run(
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
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    payload = json.loads(proc_ok.stdout)
    assert payload == {
        "evicted_blobs": 1,
        "evicted_bytes": len(b"cli sync body"),
        "skipped_blobs": 0,
        "uploaded_blobs": 1,
    }
    assert not store.blob_path(sha).exists()
    assert (remote_dir / "blobs" / sha[:2] / sha).read_bytes() == b"cli sync body"


def test_misplaced_remote_blob_is_reuploaded_to_correct_shard(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    sha = _put_bytes(store, "f" * 32, b"shard placement check")
    wrong_shard = "00" if sha[:2] != "00" else "ff"
    wrong_path = remote_dir / "blobs" / wrong_shard / sha
    wrong_path.parent.mkdir(parents=True, exist_ok=True)
    wrong_path.write_bytes(b"shard placement check")

    res = store.sync_cold(max_cache_bytes=0)
    assert res.uploaded_blobs == 1
    assert res.skipped_blobs == 0
    assert res.evicted_blobs == 1
    assert (
        remote_dir / "blobs" / sha[:2] / sha
    ).read_bytes() == b"shard placement check"
    opened = store.open_artifact("f" * 32)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"shard placement check"


def test_sync_cold_succeeds_during_concurrent_artifact_replacements(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    archive = RcloneArchive(str(remote_dir), rclone_bin=rclone_bin)
    store = LocalStore(data_dir, cold_archive=archive)

    _put_bytes(store, "2" * 32, b"initial-version")
    stop = threading.Event()
    errors: list[Exception] = []

    def writer() -> None:
        idx = 0
        try:
            while not stop.is_set():
                _put_bytes(store, "2" * 32, f"version-{idx}".encode())
                idx += 1
        except (OSError, sqlite3.Error, StoreError) as exc:
            errors.append(exc)

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        for _ in range(3):
            store.sync_cold(max_cache_bytes=0)
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert errors == []
    assert len(list((remote_dir / "catalogs").glob("*.sqlite3"))) == 3
    assert list((data_dir / "tmp").iterdir()) == []


def test_eviction_preserves_blob_when_archive_shares_data_dir(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    store = LocalStore(
        data_dir,
        cold_archive=RcloneArchive(str(data_dir), rclone_bin=rclone_bin),
    )
    sha = _put_bytes(store, "3" * 32, b"only-copy")

    with pytest.raises(StoreError, match="alias local blobs"):
        store.sync_cold(max_cache_bytes=0)

    assert store.blob_path(sha).read_bytes() == b"only-copy"
    assert not (data_dir / "catalogs").exists()
    assert not (data_dir / "blobs" / ".sync-probe").exists()
    assert list((data_dir / "tmp").iterdir()) == []


def test_sync_reclaims_stale_hardlinks_from_interrupted_sync(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    data_dir = tmp_path / "data"
    remote_dir = tmp_path / "remote"
    store = LocalStore(
        data_dir,
        cold_archive=RcloneArchive(str(remote_dir), rclone_bin=rclone_bin),
    )
    sha = _put_bytes(store, "4" * 32, b"z" * 1024)
    stale_dir = data_dir / "tmp" / ".sync"
    stale_dir.mkdir(parents=True, exist_ok=True)
    os.link(store.blob_path(sha), stale_dir / sha)

    res = store.sync_cold(max_cache_bytes=0)
    assert res.evicted_blobs == 1
    assert not store.blob_path(sha).exists()
    assert list((data_dir / "tmp").iterdir()) == []


def test_open_artifact_by_alias_cold_archive_read_through(
    tmp_path: Path,
    rclone_bin: str,
) -> None:
    remote_dir = tmp_path / "remote"
    store = LocalStore(
        tmp_path / "data",
        cold_archive=RcloneArchive(str(remote_dir), rclone_bin=rclone_bin),
    )
    chunks = iter([b"cold-transcript-bytes"])
    with store.stage_upload(lambda _n: next(chunks, b"")) as staged:
        art = store.upsert_by_aliases(
            "alice", "application/json", staged, ("t3:cold-1", "agy:native-1")
        )
    assert store.sync_cold(max_cache_bytes=0).evicted_blobs == 1
    assert not store.blob_path(art.sha256).exists()

    catalogs = sorted((remote_dir / "catalogs").glob("*.sqlite3"))
    conn = sqlite3.connect(catalogs[-1])
    try:
        rows = conn.execute(
            "SELECT alias, artifact_id FROM artifact_aliases ORDER BY alias"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("agy:native-1", art.artifact_id), ("t3:cold-1", art.artifact_id)]

    opened = store.open_artifact_by_alias("agy:native-1")
    assert opened is not None
    meta, handle = opened
    with handle:
        assert handle.read() == b"cold-transcript-bytes"
    assert meta == art
