from __future__ import annotations

import http.client
import json
import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from agentkit.store import (
    AliasConflictError,
    Artifact,
    ArtifactNotFoundError,
    ArtifactOwnershipError,
    LocalStore,
    RcloneArchive,
    StoreClient,
    StoreError,
    StoreHttpError,
    StoreServer,
    StoreValidationError,
    issue_token,
    serve,
    validate_alias,
)


def test_validate_alias_rules() -> None:
    assert validate_alias("t3:abc-123") == "t3:abc-123"
    assert (
        validate_alias("t3:thread:delegated-task:command%3Amcp%3A123")
        == "t3:thread:delegated-task:command%3Amcp%3A123"
    )
    assert validate_alias("claude.v2:a/b/c") == "claude.v2:a/b/c"

    for bad in (
        "",
        "no-colon",
        ":missing-ns",
        "t3:",
        "T3:uppercase-ns",
        "bad ns:key",
        "t3: leading-space",
        "t3:trailing-space ",
        "t3:ctrl\x00char",
        "t3:newline\nchar",
        "t3:\ud800surrogate",
        f"t3:{'x' * 513}",
    ):
        with pytest.raises(StoreValidationError):
            validate_alias(bad)

    with pytest.raises(StoreError, match="invalid artifact metadata"):
        Artifact.from_dict(
            {
                "artifact_id": "a" * 32,
                "owner": "alice",
                "size": 1,
                "sha256": "b" * 64,
                "content_type": "text/plain",
                "created_at": "2026-12-21T00:00:00Z",
            }
        )


def test_foreign_keys_enforced_and_cascade_delete(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    chunks = iter([b"payload"])
    with store.stage_upload(lambda _n: next(chunks, b"")) as staged:
        created = store.create_artifact(
            "alice",
            "text/plain",
            staged,
            aliases=("t3:thread-1", "claude:sess-1"),
        )

    with store._connect() as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO artifact_aliases (alias, artifact_id) VALUES (?, ?)",
                ("t3:orphan", "0" * 32),
            )
        conn.execute(
            "DELETE FROM artifacts WHERE artifact_id = ?",
            (created.artifact_id,),
        )
        conn.commit()
        remaining = conn.execute(
            "SELECT alias FROM artifact_aliases WHERE artifact_id = ?",
            (created.artifact_id,),
        ).fetchall()
    assert remaining == []


def test_storage_single_ownership_and_conflict_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = LocalStore(tmp_path / "data")

    def stage_upsert(owner: str, data: bytes, aliases: tuple[str, ...]):
        chunks = iter([data])
        with store.stage_upload(lambda _n: next(chunks, b"")) as staged:
            return store.upsert_by_aliases(owner, "text/plain", staged, aliases)

    def stage_replace(
        artifact_id: str,
        owner: str,
        data: bytes,
        aliases: tuple[str, ...] = (),
    ):
        chunks = iter([data])
        with store.stage_upload(lambda _n: next(chunks, b"")) as staged:
            return store.replace_artifact(
                artifact_id,
                owner,
                "text/plain",
                staged,
                aliases=aliases,
            )

    first = stage_upsert("alice", b"v1", ("t3:t1", "claude:c1"))
    assert first.aliases == ("claude:c1", "t3:t1")

    second = stage_upsert("alice", b"v2", ("t3:t1", "claude:c1", "codex:x2"))
    assert second.artifact_id == first.artifact_id
    assert second.created_at == first.created_at
    assert second.aliases == ("claude:c1", "codex:x2", "t3:t1")
    assert not store.blob_path(first.sha256).exists()

    other = stage_upsert("alice", b"other", ("claude:c9",))
    assert other.artifact_id != first.artifact_id

    with pytest.raises(AliasConflictError):
        stage_upsert("alice", b"merge-attempt", ("t3:t1", "claude:c9"))

    with pytest.raises(AliasConflictError):
        stage_replace(first.artifact_id, "alice", b"steal-own-alias", ("claude:c9",))

    with pytest.raises(ArtifactOwnershipError):
        stage_upsert("bob", b"hijack", ("t3:t1",))

    with pytest.raises(ArtifactNotFoundError):
        stage_replace("f" * 32, "alice", b"missing")

    with pytest.raises(ArtifactNotFoundError):
        store.bind_aliases("f" * 32, "alice", ("t3:missing",))

    with pytest.raises(StoreValidationError):
        store.bind_aliases(first.artifact_id, "alice", ())

    def fail_aliases(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("simulated insert failure")

    monkeypatch.setattr(store, "_insert_aliases", fail_aliases)
    chunks = iter([b"rollback-after-blob-place"])
    with (
        pytest.raises(sqlite3.OperationalError),
        store.stage_upload(lambda _n: next(chunks, b"")) as staged,
    ):
        failed_sha = staged.sha256
        store.replace_artifact(
            first.artifact_id,
            "alice",
            "text/plain",
            staged,
            aliases=("t3:t1",),
        )
    assert not store.blob_path(failed_sha).exists()
    assert store.blob_path(second.sha256).read_bytes() == b"v2"


def test_http_alias_upsert_resolve_bind_and_conflicts(
    running_server: dict[str, object],
    tmp_path: Path,
) -> None:
    url = str(running_server["url"])
    alice = StoreClient(url, str(running_server["alice"]))
    bob = StoreClient(url, str(running_server["bob"]))

    created = alice.upsert_bytes_by_aliases(
        ("t3:thread:delegated:1", "claude:sess-1"),
        b"turn 1",
        content_type="application/json",
    )
    assert created.owner == "alice"
    assert created.aliases == ("claude:sess-1", "t3:thread:delegated:1")

    resolved = bob.resolve_alias("t3:thread:delegated:1")
    assert resolved == created
    assert bob.download_bytes_by_alias("claude:sess-1") == b"turn 1"

    updated = alice.upsert_bytes_by_aliases(
        ("t3:thread:delegated:1", "codex:sess-2"),
        b"turn 2",
        content_type="application/json",
    )
    assert updated.artifact_id == created.artifact_id
    assert updated.created_at == created.created_at
    assert updated.aliases == (
        "claude:sess-1",
        "codex:sess-2",
        "t3:thread:delegated:1",
    )

    out_path = tmp_path / "by-alias.json"
    written = bob.download_file_by_alias("codex:sess-2", out_path)
    assert written == len(b"turn 2")
    assert out_path.read_bytes() == b"turn 2"

    bound = alice.bind_aliases(created.artifact_id, ("chat:room/42", "claude:sess-1"))
    assert bound.aliases == (
        "chat:room/42",
        "claude:sess-1",
        "codex:sess-2",
        "t3:thread:delegated:1",
    )

    second = alice.upload_bytes(b"second", aliases=("claude:sess-9",))
    assert second.aliases == ("claude:sess-9",)

    with pytest.raises(StoreHttpError) as exc_info:
        alice.upload_bytes(b"dup-create", aliases=("claude:sess-9",))
    assert exc_info.value.status == 409

    with pytest.raises(StoreHttpError) as exc_info:
        alice.upsert_bytes_by_aliases(("t3:thread:delegated:1", "claude:sess-9"), b"x")
    assert exc_info.value.status == 409

    with pytest.raises(StoreHttpError) as exc_info:
        alice.bind_aliases(created.artifact_id, ("claude:sess-9",))
    assert exc_info.value.status == 409

    with pytest.raises(StoreHttpError) as exc_info:
        bob.upsert_bytes_by_aliases(("t3:thread:delegated:1",), b"hijack")
    assert exc_info.value.status == 403

    with pytest.raises(StoreHttpError) as exc_info:
        bob.bind_aliases(created.artifact_id, ("chat:bob-attempt",))
    assert exc_info.value.status == 403

    with pytest.raises(StoreHttpError) as exc_info:
        bob.resolve_alias("missing-colon")
    assert exc_info.value.status == 400
    assert "invalid alias" in exc_info.value.message

    with pytest.raises(StoreHttpError) as exc_info:
        bob.download_bytes_by_alias("missing-colon")
    assert exc_info.value.status == 400
    assert "invalid alias" in exc_info.value.message

    with pytest.raises(StoreHttpError) as exc_info:
        bob.resolve_alias("t3:does-not-exist")
    assert exc_info.value.status == 404

    with pytest.raises(StoreHttpError) as exc_info:
        alice.upsert_bytes_by_aliases((), b"empty")
    assert exc_info.value.status == 400

    server = running_server["server"]
    assert isinstance(server, StoreServer)
    host, port = server.server_address[:2]
    alice_token = str(running_server["alice"])
    bob_token = str(running_server["bob"])

    conn = http.client.HTTPConnection(str(host), port, timeout=5.0)
    try:
        conn.putrequest("GET", "/v1/aliases?alias=t3:%FF")
        conn.putheader("Authorization", f"Bearer {alice_token}")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 400
    finally:
        conn.close()

    conn = http.client.HTTPConnection(str(host), port, timeout=5.0)
    try:
        conn.putrequest("PUT", f"/v1/artifacts/{created.artifact_id}")
        conn.putheader("Authorization", f"Bearer {bob_token}")
        conn.putheader("Content-Length", "999999")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 403
    finally:
        conn.close()

    conn = http.client.HTTPConnection(str(host), port, timeout=5.0)
    try:
        conn.putrequest("PUT", f"/v1/artifacts/{'f' * 32}")
        conn.putheader("Authorization", f"Bearer {alice_token}")
        conn.putheader("Content-Length", "999999")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 404
    finally:
        conn.close()


def test_alias_cold_archive_backup_and_read_through(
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
        art = client.upsert_bytes_by_aliases(
            ("t3:cold-1", "agy:native-1"),
            b"cold-transcript-bytes",
            content_type="application/json",
        )
        res = LocalStore(data_dir, cold_archive=archive).sync_cold(max_cache_bytes=0)
        assert res.uploaded_blobs == 1
        assert res.evicted_blobs == 1
        assert not server.store.blob_path(art.sha256).exists()

        catalogs = sorted((remote_dir / "catalogs").glob("*.sqlite3"))
        assert len(catalogs) == 1
        conn = sqlite3.connect(catalogs[-1])
        try:
            alias_rows = conn.execute(
                "SELECT alias, artifact_id FROM artifact_aliases ORDER BY alias"
            ).fetchall()
        finally:
            conn.close()
        assert alias_rows == [
            ("agy:native-1", art.artifact_id),
            ("t3:cold-1", art.artifact_id),
        ]

        assert (
            client.download_bytes_by_alias("agy:native-1") == b"cold-transcript-bytes"
        )
        assert server.store.blob_path(art.sha256).read_bytes() == (
            b"cold-transcript-bytes"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_cli_alias_round_trip(
    running_server: dict[str, object],
    tmp_path: Path,
) -> None:
    url = str(running_server["url"])
    alice_token = str(running_server["alice"])
    cfg_path = tmp_path / "client.json"
    env = {**os.environ, "HOME": str(tmp_path)}

    def run_cli(
        *args: str,
        code: int = 0,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [sys.executable, "-m", "agentkit", "store", *args],
            env=env,
            input=stdin,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == code, proc.stdout + proc.stderr
        return proc

    run_cli("login", "--url", url, "--config", str(cfg_path), stdin=f"{alice_token}\n")

    src = tmp_path / "conv.json"
    src.write_bytes(b"first-snapshot")
    put1 = run_cli(
        "put",
        str(src),
        "--alias",
        "t3:conv-1",
        "--alias",
        "claude:s1",
        "--json",
        "--config",
        str(cfg_path),
    )
    meta1 = json.loads(put1.stdout)
    assert meta1["aliases"] == ["claude:s1", "t3:conv-1"]

    src.write_bytes(b"second-snapshot")
    put2 = run_cli(
        "put",
        str(src),
        "--alias",
        "t3:conv-1",
        "--alias",
        "codex:s2",
        "--json",
        "--config",
        str(cfg_path),
    )
    meta2 = json.loads(put2.stdout)
    assert meta2["artifact_id"] == meta1["artifact_id"]
    assert meta2["aliases"] == ["claude:s1", "codex:s2", "t3:conv-1"]

    bind = run_cli(
        "alias",
        "bind",
        meta1["artifact_id"],
        "chat:c3",
        "--json",
        "--config",
        str(cfg_path),
    )
    assert json.loads(bind.stdout)["aliases"] == [
        "chat:c3",
        "claude:s1",
        "codex:s2",
        "t3:conv-1",
    ]

    resolved = run_cli(
        "alias",
        "resolve",
        "chat:c3",
        "--json",
        "--config",
        str(cfg_path),
    )
    assert json.loads(resolved.stdout)["artifact_id"] == meta1["artifact_id"]

    got = run_cli("get", "--alias", "codex:s2", "--config", str(cfg_path))
    assert got.stdout == "second-snapshot"

    run_cli(
        "put",
        str(src),
        "--id",
        "",
        "--alias",
        "t3:conv-1",
        "--config",
        str(cfg_path),
        code=1,
    )

    run_cli("get", "--config", str(cfg_path), code=1)
    run_cli(
        "get",
        meta1["artifact_id"],
        "--alias",
        "codex:s2",
        "--config",
        str(cfg_path),
        code=1,
    )
