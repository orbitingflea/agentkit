from __future__ import annotations

import hashlib
import http.client
import json
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from agentkit.store import (
    StoreClient,
    StoreHttpError,
    StoreServer,
    issue_token,
    revoke_token,
    serve,
)


@pytest.fixture
def running_server(tmp_path: Path):
    tokens_path = tmp_path / "tokens.json"
    data_dir = tmp_path / "data"
    alice = issue_token(tokens_path, "alice")
    bob = issue_token(tokens_path, "bob")
    server = serve(
        data_dir=data_dir,
        tokens_path=tokens_path,
        host="127.0.0.1",
        port=0,
        max_bytes=1024,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}"
    try:
        yield {
            "server": server,
            "url": url,
            "data_dir": data_dir,
            "tokens_path": tokens_path,
            "alice": alice,
            "bob": bob,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_healthz_is_unauthenticated(running_server: dict[str, object]) -> None:
    url = str(running_server["url"])
    with urllib.request.urlopen(f"{url}/healthz", timeout=5.0) as resp:
        assert resp.status == 200
        assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}


def test_upload_download_and_cross_owner_read_write(
    running_server: dict[str, object],
    tmp_path: Path,
) -> None:
    url = str(running_server["url"])
    alice_client = StoreClient(url, str(running_server["alice"]))
    bob_client = StoreClient(url, str(running_server["bob"]))
    data_dir = Path(str(running_server["data_dir"]))

    payload = b"hello artifact world"
    created = alice_client.upload_bytes(payload, content_type="text/plain")
    assert len(created.artifact_id) == 32
    assert created.owner == "alice"
    assert created.size == len(payload)
    assert created.sha256 == hashlib.sha256(payload).hexdigest()
    assert created.content_type == "text/plain"

    assert alice_client.download_bytes(created.artifact_id) == payload
    assert bob_client.download_bytes(created.artifact_id) == payload

    updated_payload = b"updated by owner"
    updated = alice_client.replace_bytes(
        created.artifact_id,
        updated_payload,
        content_type="text/markdown",
    )
    assert updated.artifact_id == created.artifact_id
    assert updated.owner == "alice"
    assert updated.created_at == created.created_at
    assert updated.size == len(updated_payload)
    assert updated.sha256 == hashlib.sha256(updated_payload).hexdigest()
    assert updated.content_type == "text/markdown"
    assert bob_client.download_bytes(created.artifact_id) == updated_payload

    with pytest.raises(StoreHttpError) as exc_info:
        bob_client.replace_bytes(created.artifact_id, b"hijack")
    assert exc_info.value.status == 403
    assert alice_client.download_bytes(created.artifact_id) == updated_payload

    out_file = tmp_path / "nested" / "downloaded.md"
    written = bob_client.download_file(created.artifact_id, out_file)
    assert written == len(updated_payload)
    assert out_file.read_bytes() == updated_payload
    assert list((data_dir / "tmp").iterdir()) == []


def test_auth_and_revocation_enforced(running_server: dict[str, object]) -> None:
    url = str(running_server["url"])
    tokens_path = Path(str(running_server["tokens_path"]))
    alice_client = StoreClient(url, str(running_server["alice"]))
    bad_client = StoreClient(url, "not-a-valid-token")

    artifact = alice_client.upload_bytes(b"private data")

    with pytest.raises(StoreHttpError) as exc_info:
        bad_client.download_bytes(artifact.artifact_id)
    assert exc_info.value.status == 401

    with pytest.raises(StoreHttpError) as exc_info:
        bad_client.upload_bytes(b"denied")
    assert exc_info.value.status == 401

    assert revoke_token(tokens_path, "alice") is True
    with pytest.raises(StoreHttpError) as exc_info:
        alice_client.download_bytes(artifact.artifact_id)
    assert exc_info.value.status == 401


def test_validation_and_limits(running_server: dict[str, object]) -> None:
    url = str(running_server["url"])
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    host, port = server.server_address[:2]
    alice_token = str(running_server["alice"])
    alice_client = StoreClient(url, alice_token)
    data_dir = Path(str(running_server["data_dir"]))

    with pytest.raises(StoreHttpError) as exc_info:
        alice_client.upload_bytes(b"x" * 2048)
    assert exc_info.value.status == 413

    with pytest.raises(StoreHttpError) as exc_info:
        alice_client.replace_bytes("a" * 32, b"missing")
    assert exc_info.value.status == 404

    with pytest.raises(StoreHttpError) as exc_info:
        alice_client.download_bytes("../escape")
    assert exc_info.value.status == 400

    conn = http.client.HTTPConnection(str(host), port, timeout=5.0)
    try:
        conn.putrequest("POST", "/v1/artifacts")
        conn.putheader("Authorization", f"Bearer {alice_token}")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 411
    finally:
        conn.close()

    conn = http.client.HTTPConnection(str(host), port, timeout=5.0)
    try:
        conn.putrequest("POST", "/v1/artifacts")
        conn.putheader("Authorization", f"Bearer {alice_token}")
        conn.putheader("Content-Length", "-5")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 400
    finally:
        conn.close()

    conn = http.client.HTTPConnection(str(host), port, timeout=5.0)
    try:
        conn.putrequest("POST", "/v1/artifacts")
        conn.putheader("Authorization", f"Bearer {alice_token}")
        conn.putheader("Content-Length", "100")
        conn.endheaders()
        conn.send(b"short")
        assert conn.sock is not None
        conn.sock.shutdown(1)
        resp = conn.getresponse()
        assert resp.status == 400
    finally:
        conn.close()

    assert list((data_dir / "tmp").iterdir()) == []


def test_client_refuses_redirects(tmp_path: Path) -> None:
    seen_auth: list[str | None] = []

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_auth.append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/leak")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    httpd = HTTPServer(("127.0.0.1", 0), RedirectHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    try:
        client = StoreClient(f"http://{host}:{port}", "secret-token")
        with pytest.raises(StoreHttpError) as exc_info:
            client.download_bytes("a" * 32)
        assert exc_info.value.status == 302
        assert seen_auth == ["Bearer secret-token"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)


def test_cli_round_trip(running_server: dict[str, object], tmp_path: Path) -> None:
    url = str(running_server["url"])
    tokens_path = Path(str(running_server["tokens_path"]))
    cfg_path = tmp_path / "client.json"

    def run_cli(*args: str, code: int = 0) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [sys.executable, "-m", "agentkit", "store", *args],
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == code, proc.stdout + proc.stderr
        return proc

    issued = run_cli(
        "token",
        "issue",
        "sandbox-1",
        "--tokens",
        str(tokens_path),
        "--url",
        url,
        "--out",
        str(cfg_path),
    )
    assert str(cfg_path) in issued.stdout
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["token"] not in issued.stdout

    listed = run_cli("token", "list", "--tokens", str(tokens_path))
    assert "sandbox-1" in listed.stdout.splitlines()

    src = tmp_path / "sample.txt"
    src.write_bytes(b"first version")
    put1 = run_cli(
        "put",
        str(src),
        "--content-type",
        "text/plain",
        "--config",
        str(cfg_path),
    )
    artifact_id = put1.stdout.strip()
    assert len(artifact_id) == 32

    dst = tmp_path / "out.txt"
    run_cli("get", artifact_id, "--out", str(dst), "--config", str(cfg_path))
    assert dst.read_bytes() == b"first version"

    src.write_bytes(b"second version")
    put2 = run_cli(
        "put",
        str(src),
        "--id",
        artifact_id,
        "--json",
        "--config",
        str(cfg_path),
    )
    meta = json.loads(put2.stdout)
    assert meta["artifact_id"] == artifact_id
    assert meta["size"] == len(b"second version")

    get_stdout = run_cli("get", artifact_id, "--config", str(cfg_path))
    assert get_stdout.stdout == "second version"

    run_cli("token", "revoke", "sandbox-1", "--tokens", str(tokens_path))
    run_cli("get", artifact_id, "--config", str(cfg_path), code=1)
