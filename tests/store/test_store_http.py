from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import stat
import sys
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import BinaryIO, Self

import pytest
from store_helpers import (
    create_bytes,
    raw_request,
    run_store_cli,
    serve_in_thread,
    stage_bytes,
    upsert_bytes,
)

from agentkit._store_access import _core, _http
from agentkit.store import (
    ArtifactOwnershipError,
    LocalStore,
    StoreClient,
    StoreError,
    StoreHttpError,
    StoreServer,
    issue_token,
    revoke_token,
    serve,
)
from agentkit.store._server import StoreRequestHandler


def test_upload_download_and_cross_owner_read_write(
    running_server: dict[str, object],
    tmp_path: Path,
) -> None:
    url = str(running_server["url"])
    alice_client = StoreClient(url, str(running_server["alice"]))
    bob_client = StoreClient(url, str(running_server["bob"]))
    data_dir = Path(str(running_server["data_dir"]))

    payload = b"hello artifact world"
    created = alice_client.upload_file(payload, content_type="text/plain")
    assert len(created.artifact_id) == 32
    assert created.owner == "alice"
    assert created.size == len(payload)
    assert created.sha256 == hashlib.sha256(payload).hexdigest()
    assert created.content_type == "text/plain"

    assert alice_client.download_bytes(created.artifact_id) == payload
    assert bob_client.download_bytes(created.artifact_id) == payload

    updated_payload = b"updated by owner"
    updated = alice_client.replace_file(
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
        bob_client.replace_file(created.artifact_id, b"hijack")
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

    artifact = alice_client.upload_file(b"private data")

    with pytest.raises(StoreHttpError) as exc_info:
        bad_client.download_bytes(artifact.artifact_id)
    assert exc_info.value.status == 401

    with pytest.raises(StoreHttpError) as exc_info:
        bad_client.upload_file(b"denied")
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
        alice_client.upload_file(b"x" * 2048)
    assert exc_info.value.status == 413

    with pytest.raises(StoreHttpError) as exc_info:
        alice_client.replace_file("a" * 32, b"missing")
    assert exc_info.value.status == 404

    with pytest.raises(StoreHttpError) as exc_info:
        alice_client.download_bytes("../escape")
    assert exc_info.value.status == 400

    auth = ("Authorization", f"Bearer {alice_token}")
    assert raw_request(str(host), port, "POST", "/v1/artifacts", [auth]) == 411
    assert (
        raw_request(
            str(host), port, "POST", "/v1/artifacts", [auth, ("Content-Length", "-5")]
        )
        == 400
    )
    assert (
        raw_request(
            str(host),
            port,
            "POST",
            "/v1/artifacts",
            [auth, ("Content-Length", "100")],
            b"short",
            shutdown_write=True,
        )
        == 400
    )
    assert (
        raw_request(
            str(host),
            port,
            "POST",
            "/v1/artifacts",
            [auth, ("Content-Length", "9" * 4400)],
        )
        == 400
    )
    nested = b"[" * 100_000 + b"]" * 100_000
    server.max_bytes = 256 * 1024
    assert (
        raw_request(
            str(host),
            port,
            "POST",
            f"/v1/artifacts/{'a' * 32}/aliases",
            [auth, ("Content-Length", str(len(nested)))],
            nested,
        )
        == 400
    )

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

    with serve_in_thread(HTTPServer(("127.0.0.1", 0), RedirectHandler)) as url:
        client = StoreClient(url, "secret-token")
        with pytest.raises(StoreHttpError) as exc_info:
            client.download_bytes("a" * 32)
        assert exc_info.value.status == 302
        assert seen_auth == ["Bearer secret-token"]


def test_cli_round_trip(running_server: dict[str, object], tmp_path: Path) -> None:
    url = str(running_server["url"])
    tokens_path = Path(str(running_server["tokens_path"]))
    cfg_path = tmp_path / "client.json"

    env = {**os.environ, "HOME": str(tmp_path)}
    run_cli = partial(run_store_cli, env)

    issued = run_cli(
        "token",
        "issue",
        "sandbox-1",
        "--tokens",
        str(tokens_path),
    )
    token = issued.stdout.strip()
    assert token

    logged_in = run_cli(
        "login",
        "--url",
        url,
        "--config",
        str(cfg_path),
        stdin=f"{token}\n",
    )
    assert str(cfg_path) in logged_in.stdout
    assert token not in logged_in.stdout
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["token"] == token

    bad_dir = tmp_path / "is-a-dir"
    bad_dir.mkdir()
    run_cli(
        "login",
        "--url",
        url,
        "--config",
        str(bad_dir),
        stdin=f"{token}\n",
        code=1,
    )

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


def test_download_file_rejects_truncated_body(tmp_path: Path) -> None:
    class TruncatedHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"partial")

        def log_message(self, format: str, *args: object) -> None:
            return None

    with serve_in_thread(HTTPServer(("127.0.0.1", 0), TruncatedHandler)) as url:
        dest = tmp_path / "existing.bin"
        dest.write_bytes(b"original")
        client = StoreClient(url, "secret-token")
        with pytest.raises(StoreError, match="incomplete download"):
            client.download_file("a" * 32, dest)
        assert dest.read_bytes() == b"original"


def test_replace_rejects_foreign_owner_without_modifying_blob(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")

    created = create_bytes(store, "alice", b"original content")
    artifact_id = created.artifact_id

    with (
        pytest.raises(ArtifactOwnershipError),
        stage_bytes(store, b"hijack content") as staged,
    ):
        hijack_sha = staged.sha256
        store.replace_artifact(artifact_id, "bob", "text/plain", staged)
    assert not store.blob_path(hijack_sha).exists()
    assert store.blob_path(created.sha256).read_bytes() == b"original content"


@pytest.mark.parametrize("leftover", [None, b"pay"], ids=["new", "interrupted"])
def test_upload_is_on_disk_before_the_catalog_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leftover: bytes | None
) -> None:
    store = LocalStore(tmp_path / "data")
    blob = store.blob_path(hashlib.sha256(b"payload").hexdigest())
    if leftover is not None:
        blob.parent.mkdir()
        blob.write_bytes(leftover)
    synced: set[int] = set()
    real_fsync = os.fsync

    def record_fsync(fd: int) -> None:
        real_fsync(fd)
        assert store.get_artifact_by_alias("test:1") is None
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            assert blob.read_bytes() == b"payload"
        else:
            assert info.st_size == len(b"payload")
        synced.add(info.st_ino)

    monkeypatch.setattr(os, "fsync", record_fsync)
    upsert_bytes(store, "alice", b"payload", ["test:1"])

    assert blob.read_bytes() == b"payload"
    assert synced == {p.stat().st_ino for p in (blob, blob.parent, store.blobs_dir)}


def test_http_alias_upsert_resolve_bind_and_errors(
    running_server: dict[str, object],
    tmp_path: Path,
) -> None:
    url = str(running_server["url"])
    alice_token = str(running_server["alice"])
    bob_token = str(running_server["bob"])
    alice = StoreClient(url, alice_token)
    bob = StoreClient(url, bob_token)

    created = alice.upsert_bytes_by_aliases(
        ("t3:thread:1", "claude:s1"), b"turn 1", content_type="application/json"
    )
    assert created.aliases == ("claude:s1", "t3:thread:1")
    assert bob.resolve_alias("t3:thread:1") == created
    assert bob.download_bytes_by_alias("claude:s1") == b"turn 1"

    updated = alice.upsert_bytes_by_aliases(
        ("t3:thread:1", "codex:s2"), b"turn 2", content_type="application/json"
    )
    assert updated.artifact_id == created.artifact_id
    assert updated.aliases == ("claude:s1", "codex:s2", "t3:thread:1")
    out_path = tmp_path / "out.json"
    assert bob.download_file_by_alias("codex:s2", out_path) == len(b"turn 2")
    assert out_path.read_bytes() == b"turn 2"

    bound = alice.bind_aliases(created.artifact_id, ("chat:room/42", "claude:s1"))
    assert bound.aliases == ("chat:room/42", "claude:s1", "codex:s2", "t3:thread:1")

    second = alice.upsert_bytes_by_aliases(("claude:s9",), b"second")
    assert second.aliases == ("claude:s9",)

    for call, status in (
        (lambda: alice.upsert_bytes_by_aliases(("t3:thread:1", "claude:s9"), b""), 409),
        (lambda: alice.bind_aliases(created.artifact_id, ("claude:s9",)), 409),
        (lambda: bob.upsert_bytes_by_aliases(("t3:thread:1",), b"hijack"), 403),
        (lambda: bob.bind_aliases(created.artifact_id, ("chat:bob",)), 403),
        (lambda: bob.resolve_alias("missing-colon"), 400),
        (lambda: bob.download_bytes_by_alias("missing-colon"), 400),
        (lambda: bob.resolve_alias("t3:missing"), 404),
        (lambda: alice.upsert_bytes_by_aliases((), b"empty"), 400),
    ):
        with pytest.raises(StoreHttpError) as exc_info:
            call()
        assert exc_info.value.status == status

    server = running_server["server"]
    assert isinstance(server, StoreServer)
    host, port = server.server_address[:2]
    big = [("Content-Length", "999999")]
    for method, path, token, hdrs, expected in (
        ("GET", "/v1/aliases?alias=t3:%FF", alice_token, [], 400),
        ("PUT", f"/v1/artifacts/{created.artifact_id}", bob_token, big, 403),
        ("PUT", f"/v1/artifacts/{'f' * 32}", alice_token, big, 404),
    ):
        assert (
            raw_request(
                str(host),
                port,
                method,
                path,
                [("Authorization", f"Bearer {token}"), *hdrs],
            )
            == expected
        )


def test_cli_alias_round_trip(
    running_server: dict[str, object],
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "client.json"
    env = {**os.environ, "HOME": str(tmp_path), "AGENTKIT_STORE_CONFIG": str(cfg_path)}
    url = str(running_server["url"])
    run_cli = partial(run_store_cli, env)

    run_cli("login", "--url", url, stdin=f"{running_server['alice']}\n")
    src = tmp_path / "conv.json"
    src.write_bytes(b"first-snapshot")
    out1 = run_cli(
        "put", str(src), "--alias", "t3:c1", "--alias", "claude:s1", "--json"
    )
    meta1 = json.loads(out1.stdout)
    src.write_bytes(b"second-snapshot")
    out2 = run_cli("put", str(src), "--alias", "t3:c1", "--alias", "codex:s2", "--json")
    meta2 = json.loads(out2.stdout)
    assert meta2["artifact_id"] == meta1["artifact_id"]
    assert meta2["aliases"] == ["claude:s1", "codex:s2", "t3:c1"]

    bind = json.loads(
        run_cli("alias", "bind", meta1["artifact_id"], "chat:c3", "--json").stdout
    )
    assert bind["aliases"] == ["chat:c3", "claude:s1", "codex:s2", "t3:c1"]
    resolved = json.loads(run_cli("alias", "resolve", "chat:c3", "--json").stdout)
    assert resolved["artifact_id"] == meta1["artifact_id"]
    assert run_cli("get", "--alias", "codex:s2").stdout == "second-snapshot"
    run_cli("put", str(src), "--id", "", "--alias", "t3:c1", code=1)
    run_cli("get", code=1)
    run_cli("get", meta1["artifact_id"], "--alias", "codex:s2", code=1)

    run_cli("put", str(src), "--move-alias", "chat:c3", code=1)
    src.write_bytes(b"another session")
    out = run_cli(
        "put", str(src), "--alias", "t3:c2", "--move-alias", "chat:c3", "--json"
    )
    moved = json.loads(out.stdout)
    assert moved["artifact_id"] != meta1["artifact_id"]
    assert moved["aliases"] == ["chat:c3", "t3:c2"]
    assert run_cli("get", "--alias", "chat:c3").stdout == "another session"
    assert run_cli("get", "--alias", "t3:c1").stdout == "second-snapshot"


def test_http_closes_connection_and_rejects_transfer_encoding(
    running_server: dict[str, object],
) -> None:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    host, port = server.server_address[:2]
    alice_token = str(running_server["alice"])
    alice = StoreClient(str(running_server["url"]), alice_token)

    smuggled = (
        f"PUT /v1/aliases?alias=t3:smuggled HTTP/1.1\r\nHost: {host}:{port}\r\n"
        f"Authorization: Bearer {alice_token}\r\nContent-Length: 4\r\n\r\nevil"
    ).encode("ascii")
    raw_get = (
        f"GET /healthz HTTP/1.1\r\nHost: {host}:{port}\r\n"
        f"Connection: keep-alive\r\nContent-Length: {len(smuggled)}\r\n\r\n"
    ).encode("ascii") + smuggled
    with socket.create_connection((str(host), port), timeout=5.0) as sock:
        sock.sendall(raw_get)
        chunks: list[bytes] = []
        while chunk := sock.recv(4096):
            chunks.append(chunk)
    response = b"".join(chunks)
    assert response.startswith(b"HTTP/1.0 200 ")
    assert response.endswith(b'{"status": "ok"}')
    with pytest.raises(StoreHttpError) as exc_info:
        alice.resolve_alias("t3:smuggled")
    assert exc_info.value.status == 404

    for headers, expected in (
        ([("Transfer-Encoding", "chunked")], 501),
        ([("Transfer-Encoding", "chunked"), ("Content-Length", "0")], 501),
        ([("Content-Length", "0"), ("Content-Length", "0")], 400),
    ):
        assert (
            raw_request(
                str(host),
                port,
                "POST",
                "/v1/artifacts",
                [("Authorization", f"Bearer {alice_token}"), *headers],
            )
            == expected
        )


def test_idle_connection_times_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(StoreRequestHandler, "timeout", 0.1)
    server = StoreServer(
        ("127.0.0.1", 0),
        store=LocalStore(tmp_path / "data"),
        tokens_path=tmp_path / "tokens.json",
    )
    with serve_in_thread(server):
        host, port = server.server_address[:2]
        with socket.create_connection((str(host), port), timeout=2.0) as sock:
            assert sock.recv(1) == b""


def test_blob_read_error_after_headers_closes_without_writing_error_body(
    running_server: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = str(running_server["url"])
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    host, port = server.server_address[:2]
    alice_token = str(running_server["alice"])
    client = StoreClient(url, alice_token)
    created = client.upload_file(b"X" * 120)

    real_open = server.store.open_artifact

    class FailingReader:
        def __init__(self, handle: BinaryIO) -> None:
            self._handle = handle
            self._sent = False

        def fileno(self) -> int:
            return self._handle.fileno()

        def read(self, size: int = -1) -> bytes:
            if not self._sent:
                self._sent = True
                return self._handle.read(10)
            raise OSError("simulated disk read error")

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            self._handle.close()

    def failing_open(artifact_id: str):
        opened = real_open(artifact_id)
        if opened is None:
            return None
        artifact, handle = opened
        return artifact, FailingReader(handle)

    monkeypatch.setattr(server.store, "open_artifact", failing_open)

    with pytest.raises(StoreError):
        client.download_bytes(created.artifact_id)

    dest = tmp_path / "dest.bin"
    dest.write_bytes(b"original")
    with pytest.raises(StoreError, match="incomplete download"):
        client.download_file(created.artifact_id, dest)
    assert dest.read_bytes() == b"original"

    raw_req = (
        f"GET /v1/artifacts/{created.artifact_id} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Authorization: Bearer {alice_token}\r\n\r\n"
    ).encode("ascii")
    with socket.create_connection((str(host), port), timeout=5.0) as sock:
        sock.sendall(raw_req)
        chunks: list[bytes] = []
        while chunk := sock.recv(4096):
            chunks.append(chunk)
    headers, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    assert headers.startswith(b"HTTP/1.0 200 ")
    assert body == b"X" * 10


def test_large_upload_receives_early_413_instead_of_broken_pipe(
    running_server: dict[str, object],
) -> None:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    server.max_bytes = 200_000
    client = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    with pytest.raises(StoreHttpError) as exc_info:
        client.upload_file(os.urandom(15 * 1024 * 1024))
    assert exc_info.value.status == 413


def test_non_ascii_id_and_truncated_error_body_raise_store_errors(
    tmp_path: Path,
) -> None:
    class TruncatedErrorHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(502)
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(b"short")

        def log_message(self, format: str, *args: object) -> None:
            return None

    with serve_in_thread(HTTPServer(("127.0.0.1", 0), TruncatedErrorHandler)) as url:
        client = StoreClient(url, "token")
        with pytest.raises(StoreError):
            client.download_bytes("é")
        with pytest.raises(StoreError):
            client.download_file("é", tmp_path / "out.bin")
        with pytest.raises(StoreHttpError) as exc_info:
            client.download_bytes("a" * 32)
        assert exc_info.value.status == 502


def test_follow_reports_program_stderr_when_process_exits_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "die.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stdin.readline()\n"
        "sys.stdout.write('step\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stderr.write('out of memory\\n')\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    script.chmod(0o700)
    monkeypatch.setenv("AGENTKIT_STORE_CORE_BIN", str(script))

    def reply_big(_directive: list[str]) -> list[str]:
        return ["x" * 200_000]

    with pytest.raises(StoreError, match="failed with 3: out of memory"):
        _core.follow(["start"], reply_big)


def test_growing_file_fails_without_committing_partial_bytes(
    running_server: dict[str, object], tmp_path: Path
) -> None:
    client = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    data_dir = Path(str(running_server["data_dir"]))
    path = tmp_path / "growing.bin"
    initial = os.urandom(1024)
    path.write_bytes(initial)

    class _GrowingHandle(io.BufferedReader):
        _appended = False

        def read(self, size: int | None = -1) -> bytes:
            if not self._appended and self.tell() == 0:
                self._appended = True
                with path.open("ab") as writer:
                    writer.write(b"EXTRA")
            return super().read(size)

    with (
        path.open("rb", buffering=0) as raw,
        pytest.raises(StoreError, match="changed during transfer"),
    ):
        client.upsert_file_by_aliases(["doc:grow"], _GrowingHandle(raw))
    with pytest.raises(StoreHttpError) as exc_info:
        client.resolve_alias("doc:grow")
    assert exc_info.value.status == 404
    assert [p for p in data_dir.glob("blobs/*/*")] == []


def test_non_seekable_pipe_upload_works_with_gzip(
    running_server: dict[str, object],
) -> None:
    client = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    read_fd, write_fd = os.pipe()
    payload = b"streamed from pipe" * 10
    os.write(write_fd, payload)
    os.close(write_fd)
    with os.fdopen(read_fd, "rb") as pipe:
        created = client.upsert_file_by_aliases(["doc:pipe"], pipe)
    assert client.download_bytes(created.artifact_id) == payload


def test_client_percent_encodes_artifact_id_paths(
    running_server: dict[str, object], tmp_path: Path
) -> None:
    alice = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    created = alice.upsert_bytes_by_aliases(["doc:secret"], b"secret payload")

    for bad_id in (
        f"{created.artifact_id}/signature",
        "../aliases?alias=doc:secret",
        f"{created.artifact_id}?alias=doc:secret",
    ):
        with pytest.raises(StoreHttpError) as exc_info:
            alice.download_bytes(bad_id)
        assert exc_info.value.status == 400
    with pytest.raises(StoreError, match="invalid artifact id"):
        alice.download_bytes("\ud800")

    seen: list[tuple[str, str]] = []

    class RecordingHandler(BaseHTTPRequestHandler):
        def _record(self) -> None:
            seen.append((self.command, self.path))
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            body = json.dumps({"error": "invalid artifact id"}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _record
        do_POST = _record
        do_PUT = _record

        def log_message(self, format: str, *args: object) -> None:
            return None

    tricky_id = "../aliases?alias=doc:a#frag"
    encoded = "..%2Faliases%3Falias%3Ddoc%3Aa%23frag"
    with serve_in_thread(HTTPServer(("127.0.0.1", 0), RecordingHandler)) as url:
        client = StoreClient(url, "token")
        for call in (
            lambda: client.download_bytes(tricky_id),
            lambda: client.download_with_content_type(tricky_id),
            lambda: client.download_file(tricky_id, tmp_path / "out.bin"),
            lambda: client.bind_aliases(tricky_id, ["doc:a"]),
            lambda: client.replace_file(tricky_id, b"data"),
        ):
            with pytest.raises(StoreHttpError) as exc_info:
                call()
            assert exc_info.value.status == 400

    assert ("GET", f"/v1/artifacts/{encoded}") in seen
    assert ("POST", f"/v1/artifacts/{encoded}/aliases") in seen
    assert ("PUT", f"/v1/artifacts/{encoded}") in seen
    assert all("/v1/aliases" not in path and "?" not in path for _, path in seen)


def test_server_binds_and_serves_over_ipv6_loopback(tmp_path: Path) -> None:
    if not socket.has_ipv6:
        pytest.skip("IPv6 not supported")
    tokens_path = tmp_path / "tokens.json"
    token = issue_token(tokens_path, "alice")
    try:
        server = serve(
            data_dir=tmp_path / "data",
            tokens_path=tokens_path,
            host="::1",
            port=0,
        )
    except OSError as exc:
        pytest.skip(f"IPv6 loopback unavailable: {exc}")
    assert server.address_family == socket.AF_INET6
    with serve_in_thread(server) as url:
        assert url.startswith("http://[::1]:")
        client = StoreClient(url, token)
        created = client.upload_file(b"ipv6 payload", content_type="text/plain")
        assert client.download_bytes(created.artifact_id) == b"ipv6 payload"


def test_dual_stack_hostname_prefers_ipv4_and_ipv6_only_uses_ipv6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(
        host: bytes | str | None,
        port: bytes | str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ):
        if host == "localhost":
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
            ]
        if host == "ipv6-only.invalid":
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0))]
        return real_getaddrinfo(host, port, family, type, proto, flags)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    assert _http._address_family("ipv6-only.invalid", 0) == socket.AF_INET6

    tokens_path = tmp_path / "tokens.json"
    token = issue_token(tokens_path, "alice")
    server = serve(
        data_dir=tmp_path / "data",
        tokens_path=tokens_path,
        host="localhost",
        port=0,
    )
    assert server.address_family == socket.AF_INET
    with serve_in_thread(server):
        port = server.server_address[1]
        client = StoreClient(f"http://127.0.0.1:{port}", token)
        created = client.upload_file(b"ipv4 fallback", content_type="text/plain")
        assert client.download_bytes(created.artifact_id) == b"ipv4 fallback"
