from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from store_helpers import stage_bytes, upsert_bytes

from agentkit.store import (
    Artifact,
    ArtifactNotFoundError,
    LocalStore,
    StoreError,
    StoreValidationError,
    validate_alias,
)


def test_validate_alias_and_artifact_payload_rules() -> None:
    assert validate_alias("t3:abc-123") == "t3:abc-123"
    assert validate_alias("t3:thread:delegated:1") == "t3:thread:delegated:1"
    assert validate_alias("claude.v2:a/b/c") == "claude.v2:a/b/c"
    bad_cases = ("", "no-colon", ":ns", "t3:", "T3:up", "bad ns:k", "t3: lead")
    bad_cases += ("t3:trail ", "t3:a\x00b", "t3:a\nb", "t3:\ud800", f"t3:{'x' * 513}")
    bad_cases += tuple(f"t3:a{chr(cp)}b" for cp in (*range(32), 127, 0xD800, 0xDFFF))
    for bad in bad_cases:
        with pytest.raises(StoreValidationError):
            validate_alias(bad)
    for ok in ("t3:a b", "t3:a~b", "t3:a\x80b", "t3:\ud7ff", "t3:\ue000", "t3:café"):
        assert validate_alias(ok) == ok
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
    many = [f"t3:k{i:04d}" for i in range(1025)]
    assert Artifact.from_dict({**payload, "aliases": many}).aliases == tuple(many)


def test_alias_crud_ownership_conflicts_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = LocalStore(tmp_path / "data")

    first = upsert_bytes(store, "alice", b"v1", ("t3:t1", "claude:c1"))
    assert first.aliases == ("claude:c1", "t3:t1")
    assert store.get_artifact_by_alias("t3:t1") == first
    assert store.get_artifact_by_alias("t3:missing") is None

    second = upsert_bytes(store, "alice", b"v2", ("t3:t1", "claude:c1", "codex:x2"))
    assert second.artifact_id == first.artifact_id
    assert second.created_at == first.created_at
    assert second.aliases == ("claude:c1", "codex:x2", "t3:t1")
    assert not store.blob_path(first.sha256).exists()

    bound = store.bind_aliases(first.artifact_id, "alice", ("chat:room/1", "t3:t1"))
    assert bound.aliases == ("chat:room/1", "claude:c1", "codex:x2", "t3:t1")

    other = upsert_bytes(store, "alice", b"other", ("c:9",))
    assert other.artifact_id != first.artifact_id

    with pytest.raises(ArtifactNotFoundError), stage_bytes(store, b"miss") as s:
        store.replace_artifact("f" * 32, "alice", "text/plain", s)
    with pytest.raises(ArtifactNotFoundError):
        store.bind_aliases("f" * 32, "alice", ("t3:missing",))
    with pytest.raises(StoreValidationError):
        store.bind_aliases(first.artifact_id, "alice", ())
    from agentkit._store_access._types import _MAX_ALIASES_PER_CALL

    with pytest.raises(StoreValidationError, match="too many aliases"):
        store.bind_aliases(
            first.artifact_id, "alice", ("t3:t1",) * (_MAX_ALIASES_PER_CALL + 1)
        )

    def fail_aliases(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("simulated insert failure")

    monkeypatch.setattr(store, "_insert_aliases", fail_aliases)
    with (
        pytest.raises(sqlite3.OperationalError),
        stage_bytes(store, b"rollback-after-blob-place") as staged,
    ):
        failed_sha = staged.sha256
        store.replace_artifact(first.artifact_id, "alice", "text/plain", staged)
    assert not store.blob_path(failed_sha).exists()
    assert store.blob_path(second.sha256).read_bytes() == b"v2"
