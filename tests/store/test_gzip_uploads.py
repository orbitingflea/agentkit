from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from store_helpers import serve_in_thread

from agentkit.store import StoreClient, StoreServer

_TRANSCRIPT = b'{"role": "user", "text": "hello"}\n' * 200


@pytest.mark.parametrize("accepts_gzip", [True, False])
def test_client_compresses_only_for_a_server_that_accepts_gzip(
    tmp_path: Path, accepts_gzip: bool
) -> None:
    uploads: list[tuple[str | None, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if accepts_gzip:
                self.send_header("Accept-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if "/signature" in self.path:
                self._reply({"error": "not found"}, 404)
                return
            assert self.path == "/healthz"
            assert "Authorization" not in self.headers
            self._reply({"status": "ok"})

        def do_PUT(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            uploads.append((self.headers["Content-Encoding"], body))
            self._reply(
                {
                    "artifact_id": "a" * 32,
                    "owner": "alice",
                    "content_type": "text/plain",
                    "size": len(_TRANSCRIPT),
                    "sha256": hashlib.sha256(_TRANSCRIPT).hexdigest(),
                    "created_at": "2026-01-01T00:00:00Z",
                    "aliases": [],
                }
            )

        do_POST = do_PUT

        def log_message(self, format: str, *args: object) -> None:
            return None

    source = tmp_path / "session.jsonl"
    source.write_bytes(b"skipped" + _TRANSCRIPT)
    with serve_in_thread(HTTPServer(("127.0.0.1", 0), Handler)) as url:
        client = StoreClient(url, "token")
        client.upload_file(_TRANSCRIPT)
        client.replace_file("a" * 32, _TRANSCRIPT)
        client.upsert_bytes_by_aliases(["t3:one"], _TRANSCRIPT)
        with source.open("rb") as handle:
            handle.seek(len(b"skipped"))
            client.upsert_file_by_aliases(["t3:one"], handle)

    assert len(uploads) == 4
    for encoding, body in uploads:
        if accepts_gzip:
            assert encoding == "gzip"
            assert len(body) < len(_TRANSCRIPT) / 10
            assert gzip.decompress(body) == _TRANSCRIPT
        else:
            assert encoding is None
            assert body == _TRANSCRIPT


def _post(
    running_server: dict[str, object], body: bytes, encoding: str | None
) -> tuple[int, dict[str, object]]:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
    headers = {"Authorization": f"Bearer {running_server['alice']}"}
    if encoding is not None:
        headers["Content-Encoding"] = encoding
    try:
        conn.request("POST", "/v1/artifacts", body=body, headers=headers)
        response = conn.getresponse()
        assert response.headers["Accept-Encoding"] == "gzip"
        return response.status, json.loads(response.read())
    finally:
        conn.close()


@pytest.mark.parametrize("encoding", [None, "identity", "gzip", "GZIP"])
def test_server_stores_the_uncompressed_content(
    running_server: dict[str, object], encoding: str | None
) -> None:
    content = b"x" * 1024
    is_gzip = encoding is not None and encoding.lower() == "gzip"
    status, artifact = _post(
        running_server, gzip.compress(content) if is_gzip else content, encoding
    )

    assert status == 201
    assert artifact["size"] == len(content)
    assert artifact["sha256"] == hashlib.sha256(content).hexdigest()
    client = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    assert client.download_bytes(str(artifact["artifact_id"])) == content


@pytest.mark.parametrize(
    ("body", "encoding", "expected"),
    [
        (gzip.compress(b"x" * 1025, mtime=0), "gzip", 413),
        (
            gzip.compress(b"x" * 1000, mtime=0) + gzip.compress(b"x" * 1000, mtime=0),
            "gzip",
            413,
        ),
        (gzip.compress(b"hello", mtime=0)[:-4], "gzip", 400),
        (b"", "gzip", 400),
        (b"not gzip", "gzip", 400),
        (gzip.compress(b"hello", mtime=0)[:10] + b"\xff" * 20, "gzip", 400),
        (b"hello", "br", 415),
    ],
    ids=[
        "oversized-single-member",
        "oversized-concatenated-members",
        "truncated-gzip",
        "empty-gzip",
        "not-gzip",
        "corrupt-deflate",
        "unsupported-br",
    ],
)
def test_server_rejects_bad_or_oversized_content(
    running_server: dict[str, object], body: bytes, encoding: str, expected: int
) -> None:
    status, _ = _post(running_server, body, encoding)

    assert status == expected
    data_dir = Path(str(running_server["data_dir"]))
    assert list((data_dir / "tmp").iterdir()) == []
    assert [path for path in data_dir.glob("blobs/*/*")] == []


def test_incompressible_upload_sent_uncompressed_and_alias_bind_omits_gzip_header(
    running_server: dict[str, object],
) -> None:
    client = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    incompressible = os.urandom(1024)
    assert len(gzip.compress(incompressible)) > 1024
    created = client.upload_file(incompressible)
    assert client.download_bytes(created.artifact_id) == incompressible

    server = running_server["server"]
    assert isinstance(server, StoreServer)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
    try:
        body = json.dumps({"aliases": ["doc:one"]}).encode()
        conn.request(
            "POST",
            f"/v1/artifacts/{created.artifact_id}/aliases",
            body=body,
            headers={
                "Authorization": f"Bearer {running_server['alice']}",
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        assert response.status == 200
        assert "Accept-Encoding" not in response.headers
    finally:
        conn.close()


def test_uncompressed_upload_needs_no_temp_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[bytes] = []

    class OldServerHandler(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if "/signature" in self.path:
                self._reply({"error": "not found"}, 404)
                return
            self._reply({"status": "ok"})

        def do_POST(self) -> None:
            data = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(data)
            self._reply(
                {
                    "artifact_id": "a" * 32,
                    "owner": "alice",
                    "content_type": "application/octet-stream",
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "created_at": "2026-01-01T00:00:00Z",
                    "aliases": [],
                }
            )

        do_PUT = do_POST

        def log_message(self, format: str, *args: object) -> None:
            return None

    def fail_temp(*_args: object, **_kwargs: object) -> object:
        raise OSError("read-only tmp")

    monkeypatch.setattr(tempfile, "TemporaryFile", fail_temp)
    with serve_in_thread(HTTPServer(("127.0.0.1", 0), OldServerHandler)) as url:
        client = StoreClient(url, "token")
        client.upload_file(b"hello old server")
        client.replace_file("a" * 32, b"updated old server")
    assert seen == [b"hello old server", b"updated old server"]
