from __future__ import annotations

import io
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from agentkit.store import (
    AliasConflictError,
    Artifact,
    ArtifactOwnershipError,
    LocalStore,
    StoreError,
)


def _upsert(
    store: LocalStore, owner: str, data: bytes, aliases: Sequence[str], **options
) -> Artifact:
    with store.stage_upload(io.BytesIO(data).read) as staged:
        return store.upsert_by_aliases(owner, "text/plain", staged, aliases, **options)


def _create(store: LocalStore, owner: str, data: bytes) -> Artifact:
    with store.stage_upload(io.BytesIO(data).read) as staged:
        return store.create_artifact(owner, "text/plain", staged)


def test_a_repeated_new_id_leaves_the_existing_artifact_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    monkeypatch.setattr("secrets.token_hex", lambda _n: "a" * 32)
    first = _create(store, "alice", b"first")
    for owner in ("alice", "bob"):
        with pytest.raises(StoreError, match="already in use"):
            _create(store, owner, b"second")
        with pytest.raises(StoreError, match="already in use"):
            _upsert(store, owner, b"second", ["n:1"])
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
    first = _upsert(store, "alice", b"first", aliases)
    second = _upsert(store, "alice", b"second", aliases)
    assert second.artifact_id == first.artifact_id
    assert len(second.aliases) == 1024


def test_content_stays_while_another_artifact_uses_it(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    shared = _upsert(store, "alice", b"shared", ["n:1"])
    _upsert(store, "bob", b"shared", ["n:2"])
    path = store.blob_path(shared.sha256)
    _upsert(store, "alice", b"changed", ["n:1"])
    assert path.exists()
    _upsert(store, "bob", b"changed too", ["n:2"])
    assert not path.exists()


def test_a_refused_write_changes_nothing(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    first = _upsert(store, "alice", b"first", ["n:1"])
    second = _upsert(store, "alice", b"second", ["n:2"])
    foreign = _upsert(store, "bob", b"foreign", ["n:3"])
    with pytest.raises(AliasConflictError):
        _upsert(store, "alice", b"new", ["n:1", "n:2"])
    with pytest.raises(ArtifactOwnershipError, match="n:3"):
        _upsert(store, "alice", b"new", ["n:1"], move_aliases=["n:3"])
    for artifact in (first, second, foreign):
        assert store.get_artifact(artifact.artifact_id) == artifact
    assert len(list(store.blobs_dir.glob("*/*"))) == 3


def test_a_missing_program_stops_writes_but_not_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    first = _upsert(store, "alice", b"first", ["n:1"])
    monkeypatch.setenv("AGENTKIT_STORE_CORE_BIN", "/missing/store-core")
    with pytest.raises(StoreError, match="could not run"):
        _upsert(store, "alice", b"second", ["n:1"])
    assert store.get_artifact_by_alias("n:1") == first
    monkeypatch.setenv("AGENTKIT_STORE_CORE_BIN", "false")
    with pytest.raises(StoreError, match="failed with 1"):
        _upsert(store, "alice", b"second", ["n:1"])
    assert store.get_artifact_by_alias("n:1") == first


def test_an_unknown_answer_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    first = _upsert(store, "bob", b"first", ["n:1"])
    monkeypatch.setenv("AGENTKIT_STORE_CORE_BIN", "true")
    with pytest.raises(StoreError, match="unknown answer"):
        _upsert(store, "alice", b"second", ["n:1"])
    with pytest.raises(StoreError, match="unknown answer"):
        store.verify_artifact_owner(first.artifact_id, "alice")
    assert store.get_artifact_by_alias("n:1") == first


def test_any_text_can_be_an_owner_or_a_content_type(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    owner = "alice\n\tn\u00e4me %09"
    first = _create(store, owner, b"content")
    with store.stage_upload(io.BytesIO(b"new").read) as staged:
        store.replace_artifact(first.artifact_id, owner, "text/plain\n\t", staged)
    changed = store.bind_aliases(first.artifact_id, owner, ["n:%09"])
    assert (changed.owner, changed.content_type) == (owner, "text/plain\n\t")
    with pytest.raises(ArtifactOwnershipError):
        store.verify_artifact_owner(first.artifact_id, "alice")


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
        _upsert(store, "alice", b"committed payload", ["n:committed"])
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
        _upsert(store, "alice", b"rolled back payload", ["n:uncommitted"])
    assert store.get_artifact_by_alias("n:uncommitted") is None
    assert [path.name for path in store.blobs_dir.glob("*/*")] == [committed.sha256]

    monkeypatch.setattr(
        "sqlite3.connect",
        lambda *args, **kwargs: real_connect(
            *args, factory=RollbackOnCommitError, **kwargs
        ),
    )
    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        _upsert(store, "alice", b"auto rolled back payload", ["n:auto-rolled-back"])
    assert store.get_artifact_by_alias("n:auto-rolled-back") is None
    assert [path.name for path in store.blobs_dir.glob("*/*")] == [committed.sha256]
