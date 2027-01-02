from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path

import pytest
from store_helpers import serve_in_thread, stage_bytes, upsert_bytes

from agentkit.store import (
    ArtifactNotFoundError,
    LocalStore,
    ResticArchive,
    StoreClient,
    StoreError,
    StoreHttpError,
    StoreValidationError,
    SyncResult,
    issue_token,
    serve,
)
from agentkit.store._sync import sha256_file

_CONTENT_SQL = (
    "SELECT alias, sha256 FROM artifact_aliases "
    "JOIN artifacts USING (artifact_id) ORDER BY alias"
)


class _Repo:
    """A real restic repository in a local directory."""

    def __init__(self, root: Path) -> None:
        self.path = root / "remote"
        self.password_file = root / "restic-password"
        self.archive = ResticArchive(str(self.path), self.password_file)

    def restic(self, *args: str) -> bytes:
        return subprocess.run(
            [
                "restic",
                f"--repo={self.path}",
                f"--password-file={self.password_file}",
                *args,
            ],
            capture_output=True,
            check=True,
        ).stdout

    def snapshot_ids(self) -> list[str]:
        """Return snapshot IDs, oldest first."""
        snapshots = json.loads(self.restic("snapshots", "--json"))
        return [s["id"] for s in sorted(snapshots, key=lambda s: s["time"])]

    def catalog_rows(self, snapshot: str, sql: str, scratch: Path) -> list[tuple]:
        path = scratch / f"{snapshot}.sqlite3"
        path.write_bytes(self.restic("dump", snapshot, "/catalog.sqlite3"))
        conn = sqlite3.connect(path)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def archive_as(self, sha256: str, data: bytes, scratch: Path) -> None:
        """Archive data under the path that names sha256."""
        root = scratch / f"view-{sha256}"
        path = root / "blobs" / sha256[:2] / sha256
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        self.archive.backup(root)


@pytest.fixture(scope="session")
def empty_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("empty-repo")
    (root / "restic-password").write_text("test-only\n", encoding="utf-8")
    _Repo(root).restic("init")
    return root


@pytest.fixture
def repo(tmp_path: Path, empty_repo: Path, monkeypatch: pytest.MonkeyPatch) -> _Repo:
    monkeypatch.setenv("RESTIC_CACHE_DIR", str(tmp_path / "restic-cache"))
    shutil.copytree(empty_repo, tmp_path, dirs_exist_ok=True)
    return _Repo(tmp_path)


def _put_bytes(store: LocalStore, alias: str, data: bytes) -> str:
    return upsert_bytes(
        store, "alice", data, [alias], content_type="application/octet-stream"
    ).sha256


@pytest.fixture
def served(tmp_path: Path, repo: _Repo) -> Generator[tuple[LocalStore, StoreClient]]:
    tokens_path = tmp_path / "tokens.json"
    token = issue_token(tokens_path, "alice")
    server = serve(
        data_dir=tmp_path / "data",
        tokens_path=tokens_path,
        host="127.0.0.1",
        port=0,
        cold_archive=repo.archive,
    )
    with serve_in_thread(server) as url:
        yield server.store, StoreClient(url, token)


def test_sync_archives_new_blobs_and_every_catalog(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    sha_a = _put_bytes(store, "test:a", b"alpha payload")
    sha_b = _put_bytes(store, "test:b", b"beta payload")

    assert store.sync_cold() == SyncResult(2, 0, 0, 0)
    assert store.sync_cold() == SyncResult(0, 2, 0, 0)
    sha_c = _put_bytes(store, "test:a", b"alpha payload, longer")
    assert store.sync_cold() == SyncResult(1, 1, 0, 0)

    snapshots = repo.snapshot_ids()
    old = [("test:a", sha_a), ("test:b", sha_b)]
    new = [("test:a", sha_c), ("test:b", sha_b)]
    assert [repo.catalog_rows(s, _CONTENT_SQL, tmp_path) for s in snapshots] == [
        old,
        old,
        new,
    ]
    blobs = repo.archive.list_blobs()
    assert blobs == {sha_a: snapshots[0], sha_b: snapshots[0], sha_c: snapshots[2]}
    # The replaced version is gone locally and stays readable in the archive.
    assert not store.blob_path(sha_a).exists()
    repo.archive.restore([sha_a, sha_c], tmp_path / "out")
    restored = {
        p.name: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()
    }
    assert restored == {sha_a: b"alpha payload", sha_c: b"alpha payload, longer"}


def test_eviction_and_cold_read_over_http(
    tmp_path: Path, repo: _Repo, served: tuple[LocalStore, StoreClient]
) -> None:
    store, client = served
    artifacts = [client.upload_file(bytes([n]) * 60) for n in range(4)]
    now = time.time()
    for age, artifact in zip((400, 300, 200, 100), artifacts, strict=True):
        os.utime(store.blob_path(artifact.sha256), (now - age, now - age))

    # A separate archive object, like the separate sync process on a host.
    sync_store = LocalStore(
        tmp_path / "data",
        cold_archive=ResticArchive(str(repo.path), repo.password_file),
    )
    assert sync_store.sync_cold(max_cache_bytes=240) == SyncResult(4, 0, 0, 0)
    # Over the budget, eviction goes on to seven eighths of it: 175 bytes.
    assert sync_store.sync_cold(max_cache_bytes=200) == SyncResult(0, 4, 2, 120)
    assert [store.blob_path(a.sha256).exists() for a in artifacts] == [
        False,
        False,
        True,
        True,
    ]
    assert sync_store.sync_cold(max_cache_bytes=200) == SyncResult(0, 4, 0, 0)

    assert client.download_bytes(artifacts[0].artifact_id) == bytes(60)
    assert store.blob_path(artifacts[0].sha256).read_bytes() == bytes(60)
    assert list(store.tmp_dir.iterdir()) == []

    # The blob just read is now the newest, so the next eviction keeps it.
    assert sync_store.sync_cold(max_cache_bytes=120) == SyncResult(0, 4, 2, 120)
    assert store.blob_path(artifacts[0].sha256).exists()


def test_eviction_handles_only_archived_blobs(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    orphans = {hashlib.sha256(d).hexdigest(): d for d in (b"archived", b"not archived")}
    for sha, data in orphans.items():
        store.blob_path(sha).parent.mkdir(parents=True, exist_ok=True)
        store.blob_path(sha).write_bytes(data)
    archived, unarchived = orphans
    repo.archive_as(archived, b"archived", tmp_path)

    assert store.sync_cold(max_cache_bytes=0) == SyncResult(0, 0, 1, 8)
    assert not store.blob_path(archived).exists()
    assert store.blob_path(unarchived).read_bytes() == b"not archived"


def test_one_bad_readback_keeps_the_whole_batch(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    good = _put_bytes(store, "test:1", b"good payload")
    bad = _put_bytes(store, "test:2", b"full payload")
    repo.archive_as(bad, b"Xull payload", tmp_path)

    with pytest.raises(StoreError, match=f"integrity mismatch for {bad}"):
        store.sync_cold(max_cache_bytes=0)
    assert store.blob_path(good).read_bytes() == b"good payload"
    assert store.blob_path(bad).read_bytes() == b"full payload"
    assert list(store.tmp_dir.iterdir()) == []


def test_missing_local_blob_stops_the_backup(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    store.blob_path(_put_bytes(store, "test:c", b"original")).unlink()
    with pytest.raises(StoreError, match="missing local blob"):
        store.sync_cold()
    assert repo.snapshot_ids() == []


def test_bad_cold_read_is_an_error_not_wrong_content(
    tmp_path: Path, repo: _Repo, served: tuple[LocalStore, StoreClient]
) -> None:
    store, client = served
    wrong = client.upload_file(b"right content")
    repo.archive_as(wrong.sha256, b"wrong content", tmp_path)
    store.blob_path(wrong.sha256).unlink()
    lost = client.upload_file(b"never archived")
    store.blob_path(lost.sha256).unlink()

    with pytest.raises(StoreError, match="integrity mismatch"):
        store.open_artifact(wrong.artifact_id)
    with pytest.raises(StoreError, match="cold blob not found"):
        store.open_artifact(lost.artifact_id)
    for artifact in (wrong, lost):
        with pytest.raises(StoreHttpError) as exc_info:
            client.download_bytes(artifact.artifact_id)
        assert exc_info.value.status == 500
        assert not store.blob_path(artifact.sha256).exists()
    assert list(store.tmp_dir.iterdir()) == []


def test_a_truncated_local_file_is_not_served(
    tmp_path: Path, served: tuple[LocalStore, StoreClient]
) -> None:
    store, client = served
    artifact = client.upload_file(b"whole content")
    store.sync_cold()
    path = store.blob_path(artifact.sha256)

    path.write_bytes(b"whole")
    with pytest.raises(StoreError, match="wrong size"):
        LocalStore(store.data_dir).open_artifact(artifact.artifact_id)
    assert client.download_bytes(artifact.artifact_id) == b"whole content"
    assert path.read_bytes() == b"whole content"


def test_a_cold_read_does_not_keep_replaced_content(
    tmp_path: Path, repo: _Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    old = _put_bytes(store, "test:a", b"old content")
    store.sync_cold(max_cache_bytes=0)
    restore = repo.archive.restore

    def replace_during_restore(names: list[str], target: Path) -> None:
        restore(names, target)
        _put_bytes(store, "test:a", b"new content")

    monkeypatch.setattr(repo.archive, "restore", replace_during_restore)
    opened = store.open_artifact_by_alias("test:a")
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"old content"
    assert not store.blob_path(old).exists()


@pytest.mark.parametrize("cached", [False, True], ids=["content", "metadata"])
def test_damaged_pack_blocks_eviction(
    tmp_path: Path, repo: _Repo, cached: bool
) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    sha = _put_bytes(store, "test:9", os.urandom(4096))
    store.sync_cold()
    # Restic caches only the packs with directory metadata.
    cache = {p.name for p in (tmp_path / "restic-cache").rglob("data/*/*")}
    packs = [
        p
        for p in (repo.path / "data").rglob("*")
        if p.is_file() and (p.name in cache) == cached
    ]
    assert packs
    for pack in packs:
        pack.chmod(0o600)
        pack.write_bytes(bytes(pack.stat().st_size))

    with pytest.raises(StoreError, match="restic restore failed"):
        store.sync_cold(max_cache_bytes=0)
    assert store.blob_path(sha).exists()


def test_an_incomplete_snapshot_archives_nothing(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    sha = _put_bytes(store, "test:7", b"unreadable once")
    path = store.blob_path(sha)
    path.chmod(0)
    with pytest.raises(StoreError, match="exit code 3"):
        repo.archive.backup(store.data_dir)
    assert len(repo.snapshot_ids()) == 1
    assert repo.archive.list_blobs() == {}
    with pytest.raises(PermissionError):
        store.sync_cold()
    assert len(repo.snapshot_ids()) == 1

    path.chmod(0o600)
    assert store.sync_cold(max_cache_bytes=0) == SyncResult(1, 0, 1, 15)
    opened = store.open_artifact_by_alias("test:7")
    assert opened is not None
    assert opened[0] == store.get_artifact_by_alias("test:7")
    with opened[1] as handle:
        assert handle.read() == b"unreadable once"


def test_a_damaged_local_file_is_not_archived(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    _put_bytes(store, "test:1", b"good payload")
    bad = _put_bytes(store, "test:2", b"full payload")
    store.blob_path(bad).write_bytes(b"Xull payload")
    with pytest.raises(StoreError, match=f"local blob integrity mismatch for {bad}"):
        store.sync_cold(max_cache_bytes=0)
    assert repo.snapshot_ids() == []
    assert len(list(store.blobs_dir.glob("*/*"))) == 2
    # Only one step holds the store lock, and it ends with the failed sync.
    store.blob_path(bad).write_bytes(b"full payload")
    assert store.sync_cold() == SyncResult(2, 0, 0, 0)


@pytest.mark.parametrize("where", ["", "blobs/repo", "..", "../link", "tmp/.sync"])
def test_a_repository_inside_the_store_is_refused(
    tmp_path: Path, repo: _Repo, where: str
) -> None:
    data_dir = tmp_path / "store" / "data"
    LocalStore(data_dir)
    (tmp_path / "store" / "link").symlink_to(data_dir / "tmp")
    shutil.copytree(repo.path, data_dir / where, dirs_exist_ok=True)
    for prefix in ("", "local:"):
        archive = ResticArchive(f"{prefix}{data_dir / where}", repo.password_file)
        store = LocalStore(data_dir, cold_archive=archive)
        with pytest.raises(StoreError, match="share a directory"):
            store.sync_cold(max_cache_bytes=0)
    assert (data_dir / where / "config").is_file()


def test_a_repository_in_a_linked_work_directory_is_refused(
    tmp_path: Path, repo: _Repo
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "tmp").symlink_to(tmp_path, target_is_directory=True)
    path = shutil.copytree(repo.path, tmp_path / ".sync")
    archive = ResticArchive(str(path), repo.password_file)
    store = LocalStore(tmp_path / "data", cold_archive=archive)
    with pytest.raises(StoreError, match="share a directory"):
        store.sync_cold()
    assert (path / "config").is_file()


def test_leftovers_that_stay_stop_a_sync(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    _put_bytes(store, "test:1", b"payload")
    leftover = store.tmp_dir / ".sync" / "restic-cache"
    (leftover / "file").mkdir(parents=True)
    leftover.chmod(0o500)
    try:
        with pytest.raises(FileExistsError):
            store.sync_cold(max_cache_bytes=0)
    finally:
        leftover.chmod(0o700)
    assert repo.snapshot_ids() == []


def test_only_one_sync_works_at_a_time_and_none_removes_snapshots(
    tmp_path: Path, repo: _Repo
) -> None:
    log = tmp_path / "commands"
    restic = tmp_path / "restic"
    restic.write_text(
        "#!/bin/sh\n"
        f'echo "$$ $*" >> {log}\n'
        'restic "$@"\n'
        "code=$?\n"
        f'echo "$$ end" >> {log}\n'
        "exit $code\n",
        encoding="utf-8",
    )
    restic.chmod(0o700)
    archive = ResticArchive(str(repo.path), repo.password_file, restic_bin=str(restic))
    data_dir = tmp_path / "data"
    sha = _put_bytes(LocalStore(data_dir), "test:1", b"payload")
    results: list[SyncResult] = []

    def run() -> None:
        store = LocalStore(data_dir, cold_archive=archive)
        results.append(store.sync_cold(max_cache_bytes=0))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert results == [SyncResult(1, 0, 1, 7), SyncResult(0, 1, 0, 0)]

    store = LocalStore(data_dir, cold_archive=archive)
    opened = store.open_artifact_by_alias("test:1")
    assert opened is not None
    opened[1].close()
    assert store.blob_path(sha).exists()
    lines = [line.split() for line in log.read_text().splitlines()]
    starts, ends = lines[::2], lines[1::2]
    assert [(line[0], "end") for line in starts] == [tuple(line) for line in ends]
    commands = [
        word
        for line in starts
        for word in line
        if word in ("snapshots", "backup", "restore", "forget", "prune", "rewrite")
    ]
    assert commands == ["snapshots", "backup", "restore"] * 2


def _data_packs(repo: _Repo) -> int:
    return sum(p.is_file() for p in (repo.path / "data").rglob("*"))


def test_a_merge_keeps_all_snapshots_and_content(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    content = {}
    for n in range(12):
        data = os.urandom(2048)
        content[_put_bytes(store, "test:1", data)] = data
        store.sync_cold()
    snapshots = repo.snapshot_ids()
    packs = _data_packs(repo)

    # A backup that was killed leaves its lock.
    with subprocess.Popen(
        ["restic", f"--repo={repo.path}", f"--password-file={repo.password_file}"]
        + ["backup", "--stdin"],
        stdin=subprocess.PIPE,
    ) as backup:
        deadline = time.monotonic() + 30
        while not list((repo.path / "locks").iterdir()):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        backup.kill()

    command = [sys.executable, "-m", "agentkit", "store", "merge-packs"]
    command += ["--data-dir", str(store.data_dir)]
    command += ["--cold-repo", str(repo.path), str(repo.password_file)]
    subprocess.run(command, check=True)

    assert _data_packs(repo) < packs / 2
    assert repo.snapshot_ids() == snapshots
    repo.restic("check", "--read-data")
    fresh = tmp_path / "fresh-cache"
    repo.archive.restore(content, tmp_path / "out", cache_dir=fresh)
    restored = {
        p.name: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()
    }
    assert restored == content


def test_a_merge_waits_for_a_sync(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    merge = threading.Thread(target=store.merge_packs)
    with (store.data_dir / ".sync.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        merge.start()
        merge.join(timeout=1.0)
        assert merge.is_alive()
    merge.join(timeout=60.0)
    assert not merge.is_alive()


def test_a_cold_read_tries_twice(tmp_path: Path, repo: _Repo) -> None:
    failures = tmp_path / "failures"
    restic = tmp_path / "restic"
    restic.write_text(
        "#!/bin/sh\n"
        f'case "$*" in *" restore "*) if [ -s {failures} ]; then\n'
        f"sed -i 1d {failures}; exit 1; fi;; esac\n"
        'exec restic "$@"\n',
        encoding="utf-8",
    )
    restic.chmod(0o700)
    archive = ResticArchive(str(repo.path), repo.password_file, restic_bin=str(restic))
    store = LocalStore(tmp_path / "data", cold_archive=archive)
    failures.touch()
    _put_bytes(store, "test:1", b"payload")
    # The check before a deletion must not mix files from two tries.
    failures.write_text("1\n", encoding="utf-8")
    with pytest.raises(StoreError, match="restic restore failed"):
        store.sync_cold(max_cache_bytes=0)
    assert failures.read_text() == ""
    assert store.sync_cold(max_cache_bytes=0).evicted_blobs == 1

    failures.write_text("1\n2\n", encoding="utf-8")
    with pytest.raises(StoreError, match="restic restore failed"):
        store.open_artifact_by_alias("test:1")
    failures.write_text("1\n", encoding="utf-8")
    opened = store.open_artifact_by_alias("test:1")
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"payload"


def test_export_gives_every_artifact_in_batches(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    expected: dict[str, bytes] = {}
    aliases: dict[str, str] = {}

    def put(alias: str, data: bytes) -> None:
        _put_bytes(store, alias, data)
        artifact = store.get_artifact_by_alias(alias)
        assert artifact is not None
        expected[artifact.artifact_id] = data
        aliases[artifact.artifact_id] = alias

    for n in range(3):
        put(f"test:{n}", bytes([n]) * 60)
        store.sync_cold(max_cache_bytes=0)
    put("test:same", bytes(60))
    put("test:local", b"never archived")

    # An export that was killed leaves its files.
    (store.tmp_dir / ".export-killed" / "staged").mkdir(parents=True)
    exported: dict[str, bytes] = {}
    local: list[Path] = []
    sizes = []
    for batch in store.export(batch_bytes=130):
        files = list(batch.iterdir())
        sizes.append(len(files))
        for path in files:
            exported[path.name] = path.read_bytes()
            path.write_bytes(b"changed by the caller")
        locked = batch / "locked"
        locked.mkdir()
        (locked / "file").touch()
        locked.chmod(0o500)
        if len(sizes) == 1:
            later = min(expected.keys() - exported.keys())
            put(aliases[later], b"replaced during the export")
            local = sorted(store.blobs_dir.glob("*/*"))
    assert exported == expected
    assert len(sizes) > 1
    assert sorted(store.blobs_dir.glob("*/*")) == local
    assert all(sha256_file(path) == path.name for path in local)
    assert list(store.tmp_dir.iterdir()) == []
    with pytest.raises(ArtifactNotFoundError):
        next(store.export(["no-such-artifact"]))


def test_export_with_a_relative_directory_survives_chdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = LocalStore(Path("data"))
    contents = {b"first", b"second"}
    for data in contents:
        _put_bytes(store, f"test:{data.decode()}", data)
    other = tmp_path / "other"
    LocalStore(other / "data")

    exported = set()
    for batch in store.export(batch_bytes=1):
        exported |= {path.read_bytes() for path in batch.iterdir()}
        monkeypatch.chdir(other)
    assert exported == contents
    assert list((tmp_path / "data" / "tmp").iterdir()) == []


def test_export_stops_at_bad_content(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    sha = _put_bytes(store, "test:1", b"right content")
    repo.archive_as(sha, b"wrong content", tmp_path)
    store.blob_path(sha).unlink()
    with pytest.raises(StoreError, match=f"integrity mismatch for {sha}"):
        next(store.export())
    assert list(store.tmp_dir.iterdir()) == []


def test_export_cli_runs_the_command_on_each_batch(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    ids = []
    for alias in ("test:1", "test:2"):
        _put_bytes(store, alias, alias.encode())
        artifact = store.get_artifact_by_alias(alias)
        assert artifact is not None
        ids.append(artifact.artifact_id)
    store.sync_cold(max_cache_bytes=0)
    (tmp_path / "ids").write_text(f"{ids[1]}\n", encoding="utf-8")

    command = [sys.executable, "-m", "agentkit", "store", "export"]
    command += ["--data-dir", str(store.data_dir), "--ids", str(tmp_path / "ids")]
    command += ["--cold-repo", str(repo.path), str(repo.password_file)]
    command += ["--", "sh", "-c", "head -v -c 99 -- *; exit 3"]
    proc = subprocess.run(command, text=True, capture_output=True, check=False)
    assert proc.returncode == 3, proc.stderr
    assert proc.stdout == f"==> {ids[1]} <==\ntest:2"


def test_sync_cli_and_negative_cache_budget(tmp_path: Path, repo: _Repo) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    sha = _put_bytes(store, "test:d", b"cli sync body")
    with pytest.raises(StoreError, match="non-negative"):
        store.sync_cold(max_cache_bytes=-1)

    def sync(repository: Path) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-m", "agentkit", "store", "sync", "--json"]
        command += ["--data-dir", str(store.data_dir), "--max-cache-bytes", "0"]
        command += ["--cold-repo", str(repository), str(repo.password_file)]
        return subprocess.run(command, text=True, capture_output=True, check=False)

    failed = sync(tmp_path / "not-a-repository")
    assert failed.returncode == 1
    assert "restic snapshots failed" in failed.stderr
    assert store.blob_path(sha).exists()

    proc = sync(repo.path)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "evicted_blobs": 1,
        "evicted_bytes": len(b"cli sync body"),
        "skipped_blobs": 0,
        "uploaded_blobs": 1,
    }
    assert not store.blob_path(sha).exists()


def test_sync_succeeds_during_concurrent_replacements(
    tmp_path: Path, repo: _Repo
) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    _put_bytes(store, "test:2", b"initial-version")
    stop = threading.Event()
    errors: list[Exception] = []

    def writer() -> None:
        idx = 0
        try:
            while not stop.is_set():
                _put_bytes(store, "test:2", f"version-{idx}".encode())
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
    assert len(repo.snapshot_ids()) == 3
    assert list(store.tmp_dir.iterdir()) == []


def test_sync_reclaims_hardlinks_from_interrupted_sync(
    tmp_path: Path, repo: _Repo
) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    sha = _put_bytes(store, "test:4", b"z" * 1024)
    stale_dir = store.tmp_dir / ".sync"
    stale_dir.mkdir()
    os.link(store.blob_path(sha), stale_dir / sha)

    assert store.sync_cold(max_cache_bytes=0).evicted_blobs == 1
    assert not store.blob_path(sha).exists()
    assert list(store.tmp_dir.iterdir()) == []


def test_startup_and_sync_clean_stale_tmp_entries(tmp_path: Path, repo: _Repo) -> None:
    data_dir = tmp_path / "data"
    store = LocalStore(data_dir, cold_archive=repo.archive)
    sha = _put_bytes(store, "test:stale-export", b"payload")
    os.utime(store.blob_path(sha), (-10, -10))
    assert store.sync_cold(max_cache_bytes=0).evicted_blobs == 1

    startup_stale = store.tmp_dir / ".export-crashed-startup" / "locked"
    startup_stale.mkdir(parents=True)
    (startup_stale / "artifact").write_bytes(b"leftover")
    startup_stale.chmod(0o500)
    unreadable = store.tmp_dir / ".export-crashed-startup" / "unreadable"
    unreadable.mkdir()
    (unreadable / "artifact").write_bytes(b"leftover")
    unreadable.chmod(0o000)
    (store.tmp_dir / ".stage-crashed").write_bytes(b"leftover")
    cold_stale = store.tmp_dir / ".cold-crashed"
    cold_stale.mkdir()
    (cold_stale / "blob").write_bytes(b"leftover")
    LocalStore(data_dir, cold_archive=repo.archive)
    assert list(store.tmp_dir.iterdir()) == []

    sync_stale = store.tmp_dir / ".export-crashed-sync" / "locked"
    sync_stale.mkdir(parents=True)
    (sync_stale / "artifact").write_bytes(b"leftover")
    sync_stale.chmod(0o500)
    (store.tmp_dir / ".export-stray-link").symlink_to(tmp_path / "missing-target")
    (store.tmp_dir / ".stage-crashed-sync").write_bytes(b"leftover")
    store.sync_cold(max_cache_bytes=0)
    assert list(store.tmp_dir.iterdir()) == []

    with stage_bytes(store, b"live") as staged:
        LocalStore(data_dir, cold_archive=repo.archive)
        assert staged.path.exists()


def test_startup_and_sync_skip_active_export_without_blocking(
    tmp_path: Path, repo: _Repo
) -> None:
    data_dir = tmp_path / "data"
    store = LocalStore(data_dir, cold_archive=repo.archive)
    _put_bytes(store, "test:active-export", b"live-export-bytes")
    artifact = store.get_artifact_by_alias("test:active-export")
    assert artifact is not None

    export_gen = store.export()
    try:
        batch_dir = next(export_gen)
        exported_file = batch_dir / artifact.artifact_id
        assert exported_file.read_bytes() == b"live-export-bytes"

        other = LocalStore(data_dir, cold_archive=repo.archive)
        assert other.sync_cold(max_cache_bytes=0).evicted_blobs == 1
        assert exported_file.read_bytes() == b"live-export-bytes"
        assert len(list(store.tmp_dir.glob(".export-*"))) == 1
    finally:
        export_gen.close()

    assert list(store.tmp_dir.glob(".export-*")) == []


def test_export_rechecks_batch_budget_after_concurrent_replacement(
    tmp_path: Path,
) -> None:
    store = LocalStore(tmp_path / "data")
    expected: dict[str, bytes] = {}
    aliases: dict[str, str] = {}

    def put(alias: str, data: bytes) -> None:
        _put_bytes(store, alias, data)
        artifact = store.get_artifact_by_alias(alias)
        assert artifact is not None
        expected[artifact.artifact_id] = data
        aliases[artifact.artifact_id] = alias

    for idx in range(4):
        put(f"test:{idx}", bytes([idx]) * 40)

    exported: dict[str, bytes] = {}
    batch_totals: list[int] = []
    for batch in store.export(batch_bytes=100):
        files = list(batch.iterdir())
        batch_totals.append(sum(path.stat().st_size for path in files))
        for path in files:
            exported[path.name] = path.read_bytes()
        if len(batch_totals) == 1:
            for artifact_id in sorted(expected.keys() - exported.keys()):
                put(aliases[artifact_id], b"x" * 70)

    assert exported == expected
    assert batch_totals == [80, 70, 70]


def test_sync_keeps_backed_up_blobs_evictable_under_concurrent_list_blobs(
    tmp_path: Path, repo: _Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data", cold_archive=repo.archive)
    sha = _put_bytes(store, "test:race", b"payload")
    real_run = repo.archive._run
    real_backup = repo.archive.backup
    stale_snapshot_fetched = threading.Event()
    backup_done = threading.Event()
    first_snapshots_done = False

    def gated_run(*args: str, **kwargs):
        nonlocal first_snapshots_done
        result = real_run(*args, **kwargs)
        if args and args[0] == "snapshots":
            if first_snapshots_done:
                stale_snapshot_fetched.set()
                assert backup_done.wait(timeout=30.0)
            else:
                first_snapshots_done = True
        return result

    stale_thread = threading.Thread(target=repo.archive.list_blobs)

    def backup_with_concurrent_list(root: Path) -> dict[str, str]:
        stale_thread.start()
        assert stale_snapshot_fetched.wait(timeout=30.0)
        added = real_backup(root)
        backup_done.set()
        stale_thread.join(timeout=30.0)
        assert not stale_thread.is_alive()
        return added

    monkeypatch.setattr(repo.archive, "_run", gated_run)
    monkeypatch.setattr(repo.archive, "backup", backup_with_concurrent_list)

    assert store.sync_cold(max_cache_bytes=0) == SyncResult(1, 0, 1, 7)
    assert not store.blob_path(sha).exists()
    assert sha in repo.archive.snapshot_by_blob


@pytest.mark.parametrize(
    "repository",
    [
        "",
        "repo",
        "./repo",
        "../repo",
        "./a:b",
        "..\\repo:copy",
        ":repo",
        "C:/repo",
        "local:",
        "local:repo",
        "local:./repo",
    ],
)
def test_relative_local_cold_repo_is_rejected_up_front(
    tmp_path: Path, repository: str
) -> None:
    password_file = tmp_path / "restic-password"
    password_file.write_text("test-only\n", encoding="utf-8")
    with pytest.raises(StoreValidationError, match="restic URL or absolute path"):
        ResticArchive(repository, password_file)


@pytest.mark.parametrize(
    "repository",
    [
        "/tmp/repo",
        "/tmp/a:b",
        "local:/tmp/repo",
        "rclone:drive:agentkit-store",
        "s3:https://s3.amazonaws.com/bucket",
        "sftp:user@host:/srv/repo",
        "rest:http://127.0.0.1:8000/",
    ],
)
def test_valid_cold_repo_locations_are_accepted(
    tmp_path: Path, repository: str
) -> None:
    password_file = tmp_path / "restic-password"
    archive = ResticArchive(repository, password_file)
    assert archive.repository == repository


def test_sync_cli_rejects_relative_local_cold_repo_up_front(
    tmp_path: Path, repo: _Repo
) -> None:
    data_dir = tmp_path / "data"
    command = [
        sys.executable,
        "-m",
        "agentkit",
        "store",
        "sync",
        "--data-dir",
        str(data_dir),
        "--cold-repo",
        "remote",
        str(repo.password_file),
    ]
    env = dict(os.environ)
    if pythonpath := env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            str(Path(entry).resolve())
            for entry in pythonpath.split(os.pathsep)
            if entry
        )
    proc = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "restic URL or absolute path" in proc.stderr
    assert not data_dir.exists()
    assert repo.snapshot_ids() == []


@pytest.mark.parametrize(
    "stdout",
    [
        b"",
        b"{not-json",
        b"null",
        b"{}",
        b"[null]",
        b"[{}]",
        b'[{"id": "snap1", "paths": null, "summary": {"total_files_processed": 0}}]',
        b'[{"id": "snap1", "paths": ["/blobs/aa/'
        + b"a" * 64
        + b'"], "summary": null}]',
        b'[{"id": "snap1", "paths": [123], "summary": {"total_files_processed": 1}}]',
        b'[{"id": null, "paths": ["/blobs/aa/'
        + b"a" * 64
        + b'"], "summary": {"total_files_processed": 1}}]',
    ],
)
def test_restic_list_blobs_wraps_malformed_json_in_store_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: bytes
) -> None:
    archive = ResticArchive(str(tmp_path / "repo"), tmp_path / "pw")
    monkeypatch.setattr(
        archive,
        "_run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["restic"], returncode=0, stdout=stdout, stderr=b""
        ),
    )
    with pytest.raises(StoreError, match="malformed restic snapshots output"):
        archive.list_blobs()


@pytest.mark.parametrize(
    "stdout",
    [
        b"",
        b"not-json\n",
        b"null\n",
        b"[]\n",
        b"{}\n",
        b'{"snapshot_id": null}\n',
        b'{"snapshot_id": ""}\n',
        b'{"snapshot_id": 123}\n',
    ],
)
def test_restic_backup_wraps_malformed_json_in_store_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: bytes
) -> None:
    archive = ResticArchive(str(tmp_path / "repo"), tmp_path / "pw")
    root = tmp_path / "root"
    root.mkdir()
    (root / "file.bin").write_bytes(b"data")
    monkeypatch.setattr(
        archive,
        "_run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["restic"], returncode=0, stdout=stdout, stderr=b""
        ),
    )
    with pytest.raises(StoreError, match="malformed restic backup output"):
        archive.backup(root)


def _write_fake_restic(tmp_path: Path, script_body: str) -> tuple[Path, Path]:
    log_path = tmp_path / "restic-log.jsonl"
    script = tmp_path / "fake-restic"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"LOG = Path({str(log_path)!r})\n"
        "args = sys.argv[1:]\n"
        "cmd = next((a for a in args if a in ('backup', 'unlock', 'snapshots', 'restore')), '')\n"
        "rclone_opt = next((a for a in args if a.startswith('--option=rclone.args=')), '')\n"
        "with LOG.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'cmd': cmd, 'args': args, 'rclone_opt': rclone_opt}) + '\\n')\n"
        + script_body,
        encoding="utf-8",
    )
    script.chmod(0o700)
    return script, log_path


def _read_fake_restic_log(log_path: Path) -> list[tuple[str, list[str], str]]:
    entries: list[tuple[str, list[str], str]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line:
            row = json.loads(line)
            entries.append((row["cmd"], row["args"], row["rclone_opt"]))
    return entries


def test_restic_backup_unlocks_stale_lock_and_retries_once(tmp_path: Path) -> None:
    lock_marker = tmp_path / "exclusive.lock"
    lock_marker.write_text("stale", encoding="utf-8")
    script, log_path = _write_fake_restic(
        tmp_path,
        f"LOCK = Path({str(lock_marker)!r})\n"
        "if cmd == 'unlock':\n"
        "    LOCK.unlink(missing_ok=True)\n"
        "    sys.exit(0)\n"
        "if cmd == 'backup' and LOCK.exists():\n"
        "    sys.stderr.write('unable to create lock in backend: repository is already locked exclusively by PID 99999 on host\\n')\n"
        "    sys.exit(11)\n"
        "if cmd == 'backup':\n"
        "    sys.stdout.write(json.dumps({'snapshot_id': 'snap-after-unlock'}) + '\\n')\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
    )
    archive = ResticArchive(
        str(tmp_path / "repo"), tmp_path / "pw", restic_bin=str(script)
    )
    root = tmp_path / "snapshot"
    sha = hashlib.sha256(b"payload").hexdigest()
    blob = root / "blobs" / sha[:2] / sha
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"payload")

    added = archive.backup(root)
    assert added == {sha: "snap-after-unlock"}
    assert archive.snapshot_by_blob[sha] == "snap-after-unlock"
    calls = _read_fake_restic_log(log_path)
    assert [cmd for cmd, _args, _opt in calls] == ["backup", "unlock", "backup"]
    assert "--append-only" in calls[1][2]
    assert "--quiet" in calls[1][1]


def test_restic_backup_propagates_persistent_lock_after_one_unlock(
    tmp_path: Path,
) -> None:
    script, log_path = _write_fake_restic(
        tmp_path,
        "if cmd == 'unlock':\n"
        "    sys.exit(0)\n"
        "if cmd == 'backup':\n"
        "    sys.stderr.write('repository is already locked exclusively by PID 1234 on other-host\\n')\n"
        "    sys.exit(11)\n"
        "sys.exit(1)\n",
    )
    archive = ResticArchive(
        str(tmp_path / "repo"), tmp_path / "pw", restic_bin=str(script)
    )
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "catalog.sqlite3").write_bytes(b"db")

    with pytest.raises(StoreError, match="repository is already locked exclusively"):
        archive.backup(root)
    calls = _read_fake_restic_log(log_path)
    assert [cmd for cmd, _args, _opt in calls] == ["backup", "unlock", "backup"]


def test_restic_backup_does_not_unlock_on_non_lock_error(tmp_path: Path) -> None:
    script, log_path = _write_fake_restic(
        tmp_path,
        "if cmd == 'backup':\n"
        "    sys.stderr.write('open /blobs/aa/file: permission denied\\n')\n"
        "    sys.exit(3)\n"
        "sys.exit(1)\n",
    )
    archive = ResticArchive(
        str(tmp_path / "repo"), tmp_path / "pw", restic_bin=str(script)
    )
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "catalog.sqlite3").write_bytes(b"db")

    with pytest.raises(StoreError, match="exit code 3"):
        archive.backup(root)
    calls = _read_fake_restic_log(log_path)
    assert [cmd for cmd, _args, _opt in calls] == ["backup"]


def test_restic_backup_does_not_unlock_when_non_lock_exit_mentions_lock_phrase(
    tmp_path: Path,
) -> None:
    script, log_path = _write_fake_restic(
        tmp_path,
        "if cmd == 'backup':\n"
        "    sys.stderr.write('open /tmp/repository is already locked/file: permission denied\\n')\n"
        "    sys.exit(3)\n"
        "sys.exit(1)\n",
    )
    archive = ResticArchive(
        str(tmp_path / "repo"), tmp_path / "pw", restic_bin=str(script)
    )
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "catalog.sqlite3").write_bytes(b"db")

    with pytest.raises(StoreError, match="exit code 3"):
        archive.backup(root)
    calls = _read_fake_restic_log(log_path)
    assert [cmd for cmd, _args, _opt in calls] == ["backup"]


def test_sync_capture_connects_with_configured_sqlite_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    _put_bytes(store, "test:timeout", b"payload")
    real_connect = sqlite3.connect
    captured_timeouts: list[float | None] = []

    def tracking_connect(database, *args, **kwargs) -> sqlite3.Connection:
        if Path(database) == store.db_path:
            captured_timeouts.append(kwargs.get("timeout"))
        return real_connect(database, *args, **kwargs)

    script, _log_path = _write_fake_restic(
        tmp_path,
        "if cmd == 'snapshots':\n"
        "    sys.stdout.write('[]\\n')\n"
        "    sys.exit(0)\n"
        "if cmd == 'backup':\n"
        "    sys.stdout.write(json.dumps({'snapshot_id': 'snap-1'}) + '\\n')\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
    )
    sync_store = LocalStore(
        store.data_dir,
        cold_archive=ResticArchive(
            str(tmp_path / "repo"), tmp_path / "pw", restic_bin=str(script)
        ),
    )
    monkeypatch.setattr("sqlite3.connect", tracking_connect)
    result = sync_store.sync_cold()
    assert result == SyncResult(1, 0, 0, 0)
    assert captured_timeouts
    assert all(timeout is not None and timeout >= 60.0 for timeout in captured_timeouts)
