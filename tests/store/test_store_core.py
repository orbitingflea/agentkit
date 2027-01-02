from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import pytest
from store_helpers import create_bytes, stage_bytes, upsert_bytes

import agentkit.store._storage as store_storage
from agentkit.store import (
    AliasConflictError,
    ArtifactOwnershipError,
    LocalStore,
    ResticArchive,
    StoreError,
)
from agentkit.store._archive import blob_relpath
from agentkit.store._storage import fsync_dir as _real_fsync_dir


def test_a_repeated_new_id_leaves_the_existing_artifact_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    monkeypatch.setattr("secrets.token_hex", lambda _n: "a" * 32)
    first = create_bytes(store, "alice", b"first")
    for owner in ("alice", "bob"):
        with pytest.raises(StoreError, match="already in use"):
            create_bytes(store, owner, b"second")
        with pytest.raises(StoreError, match="already in use"):
            upsert_bytes(store, owner, b"second", ["n:1"])
    assert store.get_artifact(first.artifact_id) == first
    assert store.get_artifact_by_alias("n:1") is None
    files = [path.name for path in store.blobs_dir.glob("*/*")]
    assert files == [first.sha256]


def test_most_aliases_need_few_sql_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_connect = sqlite3.connect

    def connect(*args, **options) -> sqlite3.Connection:
        conn = real_connect(*args, **options)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        return conn

    monkeypatch.setattr("sqlite3.connect", connect)
    store = LocalStore(tmp_path / "data")
    aliases = [f"n:{index}" for index in range(1024)]
    first = upsert_bytes(store, "alice", b"first", aliases)
    second = upsert_bytes(store, "alice", b"second", aliases)
    assert second.artifact_id == first.artifact_id
    assert len(second.aliases) == 1024


def test_content_stays_while_another_artifact_uses_it(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    shared = upsert_bytes(store, "alice", b"shared", ["n:1"])
    upsert_bytes(store, "bob", b"shared", ["n:2"])
    path = store.blob_path(shared.sha256)
    upsert_bytes(store, "alice", b"changed", ["n:1"])
    assert path.exists()
    upsert_bytes(store, "bob", b"changed too", ["n:2"])
    assert not path.exists()


def test_a_refused_write_changes_nothing(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    first = upsert_bytes(store, "alice", b"first", ["n:1"])
    second = upsert_bytes(store, "alice", b"second", ["n:2"])
    foreign = upsert_bytes(store, "bob", b"foreign", ["n:3"])
    with pytest.raises(AliasConflictError):
        upsert_bytes(store, "alice", b"new", ["n:1", "n:2"])
    with pytest.raises(ArtifactOwnershipError, match="n:3"):
        upsert_bytes(store, "alice", b"new", ["n:1"], move_aliases=["n:3"])
    for artifact in (first, second, foreign):
        assert store.get_artifact(artifact.artifact_id) == artifact
    assert len(list(store.blobs_dir.glob("*/*"))) == 3


def test_a_missing_program_stops_writes_but_not_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    first = upsert_bytes(store, "alice", b"first", ["n:1"])
    monkeypatch.setenv("AGENTKIT_STORE_CORE_BIN", "/missing/store-core")
    with pytest.raises(StoreError, match="could not run"):
        upsert_bytes(store, "alice", b"second", ["n:1"])
    assert store.get_artifact_by_alias("n:1") == first
    monkeypatch.setenv("AGENTKIT_STORE_CORE_BIN", "false")
    with pytest.raises(StoreError, match="failed with 1"):
        upsert_bytes(store, "alice", b"second", ["n:1"])
    assert store.get_artifact_by_alias("n:1") == first


def test_an_unknown_answer_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    first = upsert_bytes(store, "bob", b"first", ["n:1"])
    monkeypatch.setenv("AGENTKIT_STORE_CORE_BIN", "true")
    with pytest.raises(StoreError, match="unknown answer"):
        upsert_bytes(store, "alice", b"second", ["n:1"])
    with pytest.raises(StoreError, match="unknown answer"):
        store.verify_artifact_owner(first.artifact_id, "alice")
    assert store.get_artifact_by_alias("n:1") == first


def test_any_text_can_be_an_owner_or_a_content_type(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    owner = "alice\n\tn\u00e4me %09"
    first = create_bytes(store, owner, b"content")
    with stage_bytes(store, b"new") as staged:
        store.replace_artifact(first.artifact_id, owner, "text/plain\n\t", staged)
    changed = store.bind_aliases(first.artifact_id, owner, ["n:%09"])
    assert (changed.owner, changed.content_type) == (owner, "text/plain\n\t")
    with pytest.raises(ArtifactOwnershipError):
        store.verify_artifact_owner(first.artifact_id, "alice")


def test_store_core_line_encoding_matches_quote_across_edge_inputs() -> None:
    from urllib.parse import quote

    from agentkit._store_access._core import _fields, _line

    samples = [
        ("", "fixed", "provider:sess-1/2~3_4.5", "0123456789abcdef"),
        ("text/plain\n", "trailing\n", "a\tb", "a%20b", "a b", "caf\u00e9", "a+b"),
        ("owner\r\n", "%09", "https://example.com/x?y=1#z", "\u2603"),
    ]
    for fields in samples:
        expected = ("\t".join(quote(f, safe="/:") for f in fields) + "\n").encode()
        encoded = _line(fields)
        assert encoded == expected
        assert _fields(encoded) == list(fields)
    with pytest.raises(UnicodeEncodeError):
        _line(("ok", "bad\ud800surrogate"))


def test_chunked_alias_lookups_preserve_order_conflicts_and_shared_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_connect = sqlite3.connect

    def connect(*args, **options) -> sqlite3.Connection:
        conn = real_connect(*args, **options)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 6)
        return conn

    monkeypatch.setattr("sqlite3.connect", connect)
    store = LocalStore(tmp_path / "data")
    shared_payload = b"shared-chunk-payload"
    first = upsert_bytes(store, "alice", shared_payload, ["n:a1", "n:a2"])
    second = upsert_bytes(store, "alice", shared_payload, ["n:b1", "n:b2"])
    foreign = upsert_bytes(store, "bob", b"bob-payload", ["n:f1"])
    misses = [f"n:miss{i}" for i in range(7)]

    assert (
        store.find_artifact_by_aliases([*misses[:4], "n:b1", "n:a1", "n:miss7"])
        == second
    )
    assert store.find_artifact_by_aliases([*misses, "n:a2", "n:b1"]) == first
    assert store.find_artifact_by_aliases(misses) is None

    with pytest.raises(AliasConflictError):
        upsert_bytes(
            store,
            "alice",
            b"conflict",
            [*misses[:5], "n:a1", "n:miss7", "n:b1"],
        )
    with pytest.raises(ArtifactOwnershipError, match="n:f1"):
        upsert_bytes(
            store,
            "alice",
            b"foreign",
            [*misses[:5], "n:a1"],
            move_aliases=["n:miss7", "n:f1"],
        )

    with store._connect() as conn:
        decision = store._decide(
            conn,
            ("write", "0" * 64, "0"),
            "alice",
            ("named",),
            iter(
                [
                    ("fixed", "n:miss0"),
                    ("fixed", "n:miss1"),
                    ("fixed", "n:miss2"),
                    ("fixed", "n:miss3"),
                    ("fixed", "n:miss4"),
                    ("fixed", "n:a1"),
                    ("fixed", "n:a1"),
                    ("fixed", "n:miss5"),
                    ("fixed", "n:a2"),
                ]
            ),
        )
    assert decision == ["replace", first.artifact_id]

    updated = upsert_bytes(
        store,
        "alice",
        b"replaced-first",
        ["n:a1", "n:a2", *misses[:6]],
    )
    assert updated.artifact_id == first.artifact_id
    assert store.blob_path(shared_payload_sha := first.sha256).exists()
    upsert_bytes(
        store,
        "alice",
        b"replaced-second",
        ["n:b1", "n:b2", *(f"n:other{i}" for i in range(6))],
    )
    assert not store.blob_path(shared_payload_sha).exists()
    assert store.get_artifact(foreign.artifact_id) == foreign


def test_commit_interrupt_keeps_committed_blob_and_cleans_uncommitted_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    real_connect = sqlite3.connect

    class InterruptAfterCommit(sqlite3.Connection):
        def commit(self) -> None:
            super().commit()
            raise KeyboardInterrupt

    class InterruptBeforeCommit(sqlite3.Connection):
        def commit(self) -> None:
            raise KeyboardInterrupt

    class RollbackOnCommitError(sqlite3.Connection):
        def commit(self) -> None:
            self.rollback()
            raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(
        "sqlite3.connect",
        lambda *args, **kwargs: real_connect(
            *args, factory=InterruptAfterCommit, **kwargs
        ),
    )
    with pytest.raises(KeyboardInterrupt):
        upsert_bytes(store, "alice", b"committed payload", ["n:committed"])
    committed = store.get_artifact_by_alias("n:committed")
    assert committed is not None
    assert store.blob_path(committed.sha256).read_bytes() == b"committed payload"
    opened = store.open_artifact(committed.artifact_id)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == b"committed payload"

    monkeypatch.setattr(
        "sqlite3.connect",
        lambda *args, **kwargs: real_connect(
            *args, factory=InterruptBeforeCommit, **kwargs
        ),
    )
    with pytest.raises(KeyboardInterrupt):
        upsert_bytes(store, "alice", b"rolled back payload", ["n:uncommitted"])
    assert store.get_artifact_by_alias("n:uncommitted") is None
    assert [path.name for path in store.blobs_dir.glob("*/*")] == [committed.sha256]

    monkeypatch.setattr(
        "sqlite3.connect",
        lambda *args, **kwargs: real_connect(
            *args, factory=RollbackOnCommitError, **kwargs
        ),
    )
    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        upsert_bytes(
            store, "alice", b"auto rolled back payload", ["n:auto-rolled-back"]
        )
    assert store.get_artifact_by_alias("n:auto-rolled-back") is None
    assert [path.name for path in store.blobs_dir.glob("*/*")] == [committed.sha256]


def test_concurrent_local_store_init_across_processes(tmp_path: Path) -> None:
    src_root = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": src_root}
    worker = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from agentkit.store import LocalStore\n"
        "data_dir, ready_file, go_file = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])\n"
        "ready_file.touch()\n"
        "while not go_file.exists():\n"
        "    time.sleep(0.002)\n"
        "store = LocalStore(data_dir)\n"
        "with store._connect() as conn:\n"
        "    mode = conn.execute('PRAGMA journal_mode').fetchone()[0]\n"
        "assert mode.lower() == 'wal', mode\n"
    )
    for trial in range(10):
        trial_dir = tmp_path / f"trial-{trial}"
        data_dir = trial_dir / "data"
        go_file = trial_dir / "go"
        trial_dir.mkdir()
        procs: list[subprocess.Popen[str]] = []
        ready_files: list[Path] = []
        try:
            for idx in range(6):
                ready = trial_dir / f"ready-{idx}"
                ready_files.append(ready)
                procs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            worker,
                            str(data_dir),
                            str(ready),
                            str(go_file),
                        ],
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                )
            deadline = time.monotonic() + 30.0
            while not all(ready.exists() for ready in ready_files):
                exited = [
                    (idx, proc.returncode)
                    for idx, proc in enumerate(procs)
                    if proc.poll() is not None
                ]
                assert exited == [], f"trial {trial} worker exited early: {exited}"
                assert time.monotonic() < deadline, (
                    f"trial {trial} timed out waiting for workers"
                )
                time.sleep(0.01)
            go_file.touch()
            failures = []
            for proc in procs:
                _out, err = proc.communicate(timeout=30)
                if proc.returncode != 0:
                    failures.append((proc.returncode, err))
            assert failures == [], f"trial {trial} failed: {failures}"
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

    store = LocalStore(tmp_path / "timeout-check")
    with store._connect() as conn:
        timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert timeout >= 60000


def test_cold_blob_publish_fsyncs_file_and_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"restored cold payload"
    events: list[tuple[str, object]] = []
    restored_stat: list[tuple[int, int]] = []

    class _FakeArchive(ResticArchive):
        def __init__(self, on_restore: list[bool]) -> None:
            super().__init__(str(tmp_path / "repo"), tmp_path / "pw")
            self._replace_during_restore = on_restore

        def restore(
            self,
            blobs: Iterable[str],
            target: Path,
            *,
            cache_dir: Path | None = None,
        ) -> None:
            del cache_dir
            for sha256 in blobs:
                out = target / blob_relpath(sha256)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(payload)
                st = out.stat()
                restored_stat.clear()
                restored_stat.append((st.st_dev, st.st_ino))
            if self._replace_during_restore:
                upsert_bytes(store, "alice", b"replacement payload", ["n:cold"])

    replace_flag: list[bool] = []
    store = LocalStore(
        tmp_path / "data",
        cold_archive=_FakeArchive(replace_flag),
    )
    artifact = upsert_bytes(store, "alice", payload, ["n:cold"])
    dest = store.blob_path(artifact.sha256)
    dest.unlink()

    real_fsync = os.fsync
    real_replace = os.replace

    def tracking_fsync(fd: int) -> None:
        st = os.fstat(fd)
        if restored_stat and (st.st_dev, st.st_ino) == restored_stat[0]:
            events.append(("fsync_blob", dest))
        real_fsync(fd)

    def tracking_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        if Path(dst) == dest:
            events.append(("replace", dest))
        real_replace(src, dst)

    def tracking_fsync_dir(directory: str | Path) -> None:
        events.append(("fsync_dir", Path(directory)))
        _real_fsync_dir(directory)

    monkeypatch.setattr(os, "fsync", tracking_fsync)
    monkeypatch.setattr(os, "replace", tracking_replace)
    monkeypatch.setattr(store_storage, "fsync_dir", tracking_fsync_dir)

    opened = store.open_artifact(artifact.artifact_id)
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == payload
    assert dest.read_bytes() == payload
    assert events == [
        ("fsync_blob", dest),
        ("replace", dest),
        ("fsync_dir", dest.parent),
        ("fsync_dir", store.blobs_dir),
    ]

    events.clear()
    dest.unlink()
    replace_flag.append(True)
    opened = store.open_artifact_by_alias("n:cold")
    assert opened is not None
    with opened[1] as handle:
        assert handle.read() == payload
    assert not dest.exists()
    assert ("replace", dest) not in events
    assert ("fsync_blob", dest) not in events
