from __future__ import annotations

import hashlib
import http.client
import json
import os
import stat
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentkit.store import StoreClient, StoreError, load_client
from agentkit.store._server import StoreServer
from agentkit.store._storage import ArtifactStore
from agentkit.store._tokens import TokenStore, issue_token, revoke_token


@pytest.fixture
def running_store(
    tmp_path: Path,
) -> Iterator[tuple[str, Path, Path]]:
    data_dir = tmp_path / "data"
    tokens_path = tmp_path / "tokens.json"
    store = ArtifactStore(data_dir)
    tokens = TokenStore(tokens_path)
    server = StoreServer(
        ("127.0.0.1", 0),
        store=store,
        tokens=tokens,
        max_bytes=1024,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}"
    try:
        yield url, data_dir, tokens_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_auth_and_token_lifecycle(running_store: tuple[str, Path, Path]) -> None:
    url, _, tokens_path = running_store
    host_port = url.removeprefix("http://")

    conn = http.client.HTTPConnection(host_port, timeout=5)
    conn.request("GET", "/v1/health")
    assert conn.getresponse().status == 401
    conn.close()

    token = issue_token(tokens_path, "boxkit-a")
    assert stat.S_IMODE(tokens_path.stat().st_mode) == 0o600
    assert token not in tokens_path.read_text(encoding="utf-8")

    client = StoreClient(url, token)
    assert client.health() == {"ok": True, "owner": "boxkit-a"}

    new_token = issue_token(tokens_path, "boxkit-a")
    assert new_token != token
    with pytest.raises(StoreError) as old_err:
        client.health()
    assert old_err.value.status == 401
    assert StoreClient(url, new_token).health() == {"ok": True, "owner": "boxkit-a"}

    assert revoke_token(tokens_path, "boxkit-a") == 1
    with pytest.raises(StoreError) as revoked_err:
        StoreClient(url, new_token).health()
    assert revoked_err.value.status == 401


def test_artifact_crud_ownership_and_headers(
    running_store: tuple[str, Path, Path], tmp_path: Path
) -> None:
    url, data_dir, tokens_path = running_store
    tok_a = issue_token(tokens_path, "owner-a")
    tok_b = issue_token(tokens_path, "owner-b")
    client_a = StoreClient(url, tok_a)
    client_b = StoreClient(url, tok_b)

    payload_v1 = b"hello artifact v1"
    meta_v1 = client_a.put_bytes(payload_v1, content_type="text/plain")
    assert len(meta_v1.artifact_id) == 48
    assert meta_v1.sha256 == hashlib.sha256(payload_v1).hexdigest()
    assert meta_v1.size == len(payload_v1)
    assert meta_v1.content_type == "text/plain"

    got_bytes, got_meta = client_b.get_bytes(meta_v1.artifact_id)
    assert got_bytes == payload_v1
    assert got_meta == meta_v1

    out_file = tmp_path / "nested" / "downloaded.txt"
    file_meta = client_b.get_to_file(meta_v1.artifact_id, out_file)
    assert out_file.read_bytes() == payload_v1
    assert file_meta == meta_v1

    unwanted = b"tampered by owner-b"
    unwanted_sha = hashlib.sha256(unwanted).hexdigest()
    with pytest.raises(StoreError) as forbidden:
        client_b.put_bytes(unwanted, artifact_id=meta_v1.artifact_id)
    assert forbidden.value.status == 403
    assert not (data_dir / "blobs" / unwanted_sha[:2] / unwanted_sha).exists()

    payload_v2 = b"updated by owner-a"
    meta_v2 = client_a.put_bytes(
        payload_v2,
        artifact_id=meta_v1.artifact_id,
        content_type="application/octet-stream",
    )
    assert meta_v2.artifact_id == meta_v1.artifact_id
    assert meta_v2.sha256 == hashlib.sha256(payload_v2).hexdigest()
    got_v2, _ = client_b.get_bytes(meta_v1.artifact_id)
    assert got_v2 == payload_v2

    empty_meta = client_a.put_bytes(b"")
    empty_data, _ = client_a.get_bytes(empty_meta.artifact_id)
    assert empty_data == b""


def test_validation_limits_and_path_safety(
    running_store: tuple[str, Path, Path],
) -> None:
    url, data_dir, tokens_path = running_store
    tok = issue_token(tokens_path, "owner-a")
    client = StoreClient(url, tok)
    host_port = url.removeprefix("http://")

    with pytest.raises(StoreError) as too_large:
        client.put_bytes(b"x" * 1025)
    assert too_large.value.status == 413
    assert not list((data_dir / "blobs").glob(".tmp-*"))

    for bad_id in ("../etc/passwd", "short", "0" * 47 + "z", "0" * 48):
        with pytest.raises(StoreError) as not_found:
            client.get_bytes(bad_id)
        assert not_found.value.status == 404

    conn = http.client.HTTPConnection(host_port, timeout=5)
    conn.putrequest("POST", "/v1/artifacts")
    conn.putheader("Authorization", f"Bearer {tok}")
    conn.endheaders()
    assert conn.getresponse().status == 411
    conn.close()

    conn = http.client.HTTPConnection(host_port, timeout=5)
    conn.request(
        "POST",
        "/v1/artifacts",
        body=b"abc",
        headers={
            "Authorization": f"Bearer {tok}",
            "Content-Length": "3",
            "Content-Type": "a" * 200,
        },
    )
    assert conn.getresponse().status == 400
    conn.close()

    conn = http.client.HTTPConnection(host_port, timeout=5)
    conn.request("GET", "/v1/artifacts", headers={"Authorization": f"Bearer {tok}"})
    assert conn.getresponse().status == 404
    conn.close()


def test_cli_round_trip_and_config_loading(
    running_store: tuple[str, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url, _, tokens_path = running_store
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("AGENTKIT_STORE_URL", raising=False)
    monkeypatch.delenv("AGENTKIT_STORE_TOKEN", raising=False)

    cfg_path = home / ".agentkit" / "store.json"
    issue = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "store",
            "token",
            "issue",
            "cli-owner",
            "--tokens",
            str(tokens_path),
            "--url",
            url,
            "--out",
            str(cfg_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert issue.returncode == 0, issue.stderr
    assert issue.stdout == ""
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    assert load_client().health() == {"ok": True, "owner": "cli-owner"}

    src = tmp_path / "sample.bin"
    src.write_bytes(b"\x00\x01binary-data\xff")
    env = {
        **os.environ,
        "HOME": str(home),
    }
    env.pop("AGENTKIT_STORE_URL", None)
    env.pop("AGENTKIT_STORE_TOKEN", None)

    put_res = subprocess.run(
        [sys.executable, "-m", "agentkit", "store", "put", str(src)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert put_res.returncode == 0, put_res.stderr
    artifact_id = put_res.stdout.strip()
    assert len(artifact_id) == 48

    dst = tmp_path / "out.bin"
    get_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "store",
            "get",
            artifact_id,
            "--out",
            str(dst),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert get_res.returncode == 0, get_res.stderr
    assert dst.read_bytes() == src.read_bytes()

    upd_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "store",
            "put",
            "-",
            "--id",
            artifact_id,
            "--json",
        ],
        input=b"stdin-updated",
        env=env,
        capture_output=True,
        check=False,
    )
    assert upd_res.returncode == 0, upd_res.stderr
    meta = json.loads(upd_res.stdout.decode("utf-8"))
    assert meta["artifact_id"] == artifact_id
    assert meta["size"] == len(b"stdin-updated")

    stdout_res = subprocess.run(
        [sys.executable, "-m", "agentkit", "store", "get", artifact_id],
        env=env,
        capture_output=True,
        check=False,
    )
    assert stdout_res.returncode == 0, stdout_res.stderr
    assert stdout_res.stdout == b"stdin-updated"

    revoke_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "store",
            "token",
            "revoke",
            "cli-owner",
            "--tokens",
            str(tokens_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert revoke_res.returncode == 0, revoke_res.stderr
    health_after = subprocess.run(
        [sys.executable, "-m", "agentkit", "store", "health"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert health_after.returncode == 1
    assert "401" in health_after.stderr


def test_digest_mismatch_fails_download(
    running_store: tuple[str, Path, Path], tmp_path: Path
) -> None:
    url, data_dir, tokens_path = running_store
    tok = issue_token(tokens_path, "owner-a")
    client = StoreClient(url, tok)
    meta = client.put_bytes(b"original")
    blob = data_dir / "blobs" / meta.sha256[:2] / meta.sha256
    blob.write_bytes(b"corrupt!")

    dst = tmp_path / "corrupt.bin"
    with pytest.raises(StoreError, match="digest mismatch"):
        client.get_to_file(meta.artifact_id, dst)
    assert not dst.exists()
