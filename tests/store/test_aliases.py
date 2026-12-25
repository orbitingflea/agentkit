from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentkit.store import (
    AliasConflictError,
    Artifact,
    ArtifactNotFoundError,
    ArtifactOwnershipError,
    LocalStore,
    StoreError,
    StoreValidationError,
    validate_alias,
)


def _stage_bytes(store: LocalStore, data: bytes):
    chunks = iter([data])
    return store.stage_upload(lambda _n: next(chunks, b""))


def test_validate_alias_and_artifact_payload_rules() -> None:
    assert validate_alias("t3:abc-123") == "t3:abc-123"
    assert validate_alias("t3:thread:delegated:1") == "t3:thread:delegated:1"
    assert validate_alias("claude.v2:a/b/c") == "claude.v2:a/b/c"
    bad_cases = ("", "no-colon", ":ns", "t3:", "T3:up", "bad ns:k", "t3: lead")
    bad_cases += ("t3:trail ", "t3:a\x00b", "t3:a\nb", "t3:\ud800", f"t3:{'x' * 513}")
    for bad in bad_cases:
        with pytest.raises(StoreValidationError):
            validate_alias(bad)
    payload = {
        "artifact_id": "a" * 32,
        "owner": "alice",
        "size": 1,
        "sha256": "b" * 64,
        "content_type": "text/plain",
        "created_at": "2026-12-21T00:00:00Z",
    }
    assert Artifact.from_dict(payload).aliases == ()
    with pytest.raises(StoreError, match="invalid artifact metadata"):
        Artifact.from_dict({**payload, "aliases": "not-a-list"})
    for bad_aliases in (
        ["no-colon"],
        ["T3:up"],
        ["t3:"],
        ["t3:a", "t3:a"],
        ["t3:b", "t3:a"],
    ):
        with pytest.raises(StoreError, match="invalid artifact metadata"):
            Artifact.from_dict({**payload, "aliases": bad_aliases})
    many = [f"t3:k{i:04d}" for i in range(1025)]
    assert Artifact.from_dict({**payload, "aliases": many}).aliases == tuple(many)


def test_foreign_keys_enforced_and_cascade_delete(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    with _stage_bytes(store, b"payload") as staged:
        created = store.create_artifact(
            "alice", "text/plain", staged, aliases=("t3:thread-1", "claude:sess-1")
        )

    with store._connect() as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO artifact_aliases (alias, artifact_id) VALUES (?, ?)",
                ("t3:orphan", "0" * 32),
            )
        conn.execute(
            "DELETE FROM artifacts WHERE artifact_id = ?", (created.artifact_id,)
        )
        conn.commit()
        rows = conn.execute(
            "SELECT alias FROM artifact_aliases WHERE artifact_id = ?",
            (created.artifact_id,),
        ).fetchall()
    assert rows == []


def test_alias_crud_ownership_conflicts_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = LocalStore(tmp_path / "data")

    with _stage_bytes(store, b"v1") as staged:
        first = store.upsert_by_aliases(
            "alice", "text/plain", staged, ("t3:t1", "claude:c1")
        )
    assert first.aliases == ("claude:c1", "t3:t1")
    assert store.get_artifact_by_alias("t3:t1") == first
    assert store.get_artifact_by_alias("t3:missing") is None

    with _stage_bytes(store, b"v2") as staged:
        second = store.upsert_by_aliases(
            "alice", "text/plain", staged, ("t3:t1", "claude:c1", "codex:x2")
        )
    assert second.artifact_id == first.artifact_id
    assert second.created_at == first.created_at
    assert second.aliases == ("claude:c1", "codex:x2", "t3:t1")
    assert not store.blob_path(first.sha256).exists()

    bound = store.bind_aliases(first.artifact_id, "alice", ("chat:room/1", "t3:t1"))
    assert bound.aliases == ("chat:room/1", "claude:c1", "codex:x2", "t3:t1")

    with _stage_bytes(store, b"other") as staged:
        other = store.create_artifact("alice", "text/plain", staged, aliases=("c:9",))
    assert other.artifact_id != first.artifact_id

    with pytest.raises(AliasConflictError), _stage_bytes(store, b"dup") as s:
        store.create_artifact("alice", "text/plain", s, aliases=("c:9",))
    with pytest.raises(AliasConflictError), _stage_bytes(store, b"merge") as s:
        store.upsert_by_aliases("alice", "text/plain", s, ("t3:t1", "c:9"))
    with pytest.raises(AliasConflictError), _stage_bytes(store, b"steal") as s:
        store.replace_artifact(
            first.artifact_id, "alice", "text/plain", s, aliases=("c:9",)
        )
    with pytest.raises(ArtifactOwnershipError), _stage_bytes(store, b"hijack") as s:
        store.upsert_by_aliases("bob", "text/plain", s, ("t3:t1",))
    with pytest.raises(ArtifactOwnershipError):
        store.bind_aliases(first.artifact_id, "bob", ("chat:bob",))
    with pytest.raises(ArtifactNotFoundError), _stage_bytes(store, b"miss") as s:
        store.replace_artifact("f" * 32, "alice", "text/plain", s)
    with pytest.raises(ArtifactNotFoundError):
        store.bind_aliases("f" * 32, "alice", ("t3:missing",))
    with pytest.raises(StoreValidationError):
        store.bind_aliases(first.artifact_id, "alice", ())
    with pytest.raises(StoreValidationError, match="too many aliases"):
        store.bind_aliases(first.artifact_id, "alice", ("t3:t1",) * 1025)

    def fail_aliases(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("simulated insert failure")

    monkeypatch.setattr(store, "_insert_aliases", fail_aliases)
    with (
        pytest.raises(sqlite3.OperationalError),
        _stage_bytes(store, b"rollback-after-blob-place") as staged,
    ):
        failed_sha = staged.sha256
        store.replace_artifact(
            first.artifact_id, "alice", "text/plain", staged, aliases=("t3:t1",)
        )
    assert not store.blob_path(failed_sha).exists()
    assert store.blob_path(second.sha256).read_bytes() == b"v2"
