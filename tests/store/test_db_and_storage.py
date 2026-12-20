"""Unit tests for StoreDB catalog, token lifecycle, and BlobStorage rotation."""

from __future__ import annotations

import gzip
import hashlib
import io
import sqlite3
from pathlib import Path

import pytest

from agentkit.store._db import StoreDB
from agentkit.store._errors import (
    StoreAuthError,
    StoreConflictError,
    StoreError,
    StoreForbiddenError,
    StoreLimitError,
)
from agentkit.store._models import mint_artifact_id
from agentkit.store._storage import BlobStorage


def test_token_lifecycle_never_persists_plaintext(tmp_path: Path) -> None:
    db = StoreDB(tmp_path / "catalog.sqlite")
    raw, rec = db.tokens.mint_token("sandbox-one", "sandbox")
    assert rec.principal == "sandbox-one"
    assert rec.role == "sandbox"
    assert len(raw) == 64

    db_bytes = (tmp_path / "catalog.sqlite").read_bytes()
    assert raw.encode("ascii") not in db_bytes

    authed = db.tokens.authenticate(raw)
    assert authed.principal == "sandbox-one"
    assert authed.role == "sandbox"
    assert authed.last_used_at is not None

    with pytest.raises(StoreConflictError):
        db.tokens.mint_token("sandbox-one", "sandbox", replace=False)

    assert db.tokens.revoke_token("sandbox-one") == 1
    with pytest.raises(StoreAuthError):
        db.tokens.authenticate(raw)

    raw2, _ = db.tokens.mint_token("sandbox-one", "sandbox")
    assert raw2 != raw
    assert db.tokens.authenticate(raw2).principal == "sandbox-one"


def test_alias_ownership_and_resolution(tmp_path: Path) -> None:
    db = StoreDB(tmp_path / "catalog.sqlite")
    aid_a = mint_artifact_id()
    art_a = db.create_artifact(
        artifact_id=aid_a,
        kind="transcript",
        owner="host",
        content_type="application/json",
        filename="t1.t3thread1.json",
        size_bytes=10,
        sha256="a" * 64,
        meta={"format": "t3thread1"},
        cache_path=f"objects/{aid_a[4:6]}/{aid_a}/v1.bin",
        aliases=[("t3", "tid-1"), ("codex", "native-1"), ("chat", "chat-1")],
    )
    assert len(art_a.aliases) == 3

    aid_b = mint_artifact_id()
    db.create_artifact(
        artifact_id=aid_b,
        kind="transcript",
        owner="sandbox-a",
        content_type="application/json",
        filename="t2.t3thread1.json",
        size_bytes=10,
        sha256="b" * 64,
        meta={"format": "t3thread1"},
        cache_path=f"objects/{aid_b[4:6]}/{aid_b}/v1.bin",
        aliases=[("t3", "tid-2")],
    )

    with pytest.raises(StoreConflictError):
        db.bind_aliases(aid_b, "sandbox-a", [("t3", "tid-1")])

    with pytest.raises(StoreForbiddenError):
        db.bind_aliases(aid_a, "sandbox-a", [("chat", "hijack")])

    assert [a.id for a in db.resolve_alias("chat-1")] == [aid_a]
    assert [a.id for a in db.resolve_alias("native-1", namespace="codex")] == [aid_a]
    assert db.resolve_alias("tid-1", owner_filter="sandbox-a") == ()
    assert [a.id for a in db.resolve_alias("tid-2", owner_filter="sandbox-a")] == [
        aid_b
    ]


def test_hot_cold_rotation_lru_eviction_and_read_through(tmp_path: Path) -> None:
    db = StoreDB(tmp_path / "state" / "catalog.sqlite")
    cache_dir = tmp_path / "cache"
    cold_dir = tmp_path / "cold"
    storage = BlobStorage(
        db, cache_dir, cold_dir, cache_max_bytes=120, max_upload_bytes=1024
    )

    p1 = b"A" * 80
    p2 = b"B" * 80

    aid1 = mint_artifact_id()
    tmp1, sz1, sha1 = storage.stage_stream(io.BytesIO(p1), content_length=len(p1))
    rel1 = storage.commit_staged(tmp1, aid1, 1)
    art1 = db.create_artifact(
        artifact_id=aid1,
        kind="blob",
        owner="host",
        content_type="application/octet-stream",
        filename="a.bin",
        size_bytes=sz1,
        sha256=sha1,
        meta={},
        cache_path=rel1,
    )

    aid2 = mint_artifact_id()
    tmp2, sz2, sha2 = storage.stage_stream(io.BytesIO(p2), content_length=len(p2))
    rel2 = storage.commit_staged(tmp2, aid2, 1)
    art2 = db.create_artifact(
        artifact_id=aid2,
        kind="blob",
        owner="host",
        content_type="application/octet-stream",
        filename="b.bin",
        size_bytes=sz2,
        sha256=sha2,
        meta={},
        cache_path=rel2,
    )

    with db._connect() as conn:
        conn.execute(
            "UPDATE artifacts SET last_accessed_at = '2026-01-01T00:00:00Z' WHERE id = ?",
            (aid1,),
        )
        conn.execute(
            "UPDATE artifacts SET last_accessed_at = '2026-12-01T00:00:00Z' WHERE id = ?",
            (aid2,),
        )

    report = storage.rotate()
    assert report.archived == 2
    assert report.evicted == 1
    assert report.evicted_bytes == 80

    after1 = db.get_artifact(aid1)
    after2 = db.get_artifact(aid2)
    assert (
        after1 is not None
        and after1.storage_state == "cold"
        and after1.cache_path is None
    )
    assert (
        after2 is not None
        and after2.storage_state == "synced"
        and after2.cache_path is not None
    )

    backup_gz = cold_dir / "catalog" / "catalog-latest.sqlite.gz"
    assert backup_gz.is_file()
    restored_db = tmp_path / "restored.sqlite"
    restored_db.write_bytes(gzip.decompress(backup_gz.read_bytes()))
    with sqlite3.connect(str(restored_db)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]
    assert count == 2

    restored_bytes = storage.read_bytes(after1)
    assert restored_bytes == p1
    re_hot = db.get_artifact(aid1)
    assert (
        re_hot is not None
        and re_hot.storage_state == "synced"
        and re_hot.cache_path is not None
    )
    assert art1.sha256 == hashlib.sha256(p1).hexdigest()
    assert art2.sha256 == hashlib.sha256(p2).hexdigest()


def test_storage_limits_and_cold_tamper_detection(tmp_path: Path) -> None:
    db = StoreDB(tmp_path / "state" / "catalog.sqlite")
    cold_dir = tmp_path / "cold"
    storage = BlobStorage(
        db, tmp_path / "cache", cold_dir, cache_max_bytes=10, max_upload_bytes=50
    )

    with pytest.raises(StoreLimitError):
        storage.stage_stream(io.BytesIO(b"X" * 51), content_length=51)

    aid = mint_artifact_id()
    payload = b"hello world!" * 2
    tmp, sz, sha = storage.stage_stream(
        io.BytesIO(payload), content_length=len(payload)
    )
    rel = storage.commit_staged(tmp, aid, 1)
    db.create_artifact(
        artifact_id=aid,
        kind="blob",
        owner="host",
        content_type=None,
        filename=None,
        size_bytes=sz,
        sha256=sha,
        meta={},
        cache_path=rel,
    )
    report = storage.rotate()
    assert report.archived == 1
    assert report.evicted == 1

    cold_art = db.get_artifact(aid)
    assert cold_art is not None and cold_art.cold_key is not None
    cold_file = cold_dir / cold_art.cold_key
    cold_file.write_bytes(gzip.compress(b"corrupted payload!!!!!!"))
    with pytest.raises(StoreError, match="integrity mismatch"):
        storage.read_bytes(cold_art)
