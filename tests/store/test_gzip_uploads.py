from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from store_helpers import run_store_cli, serve_in_thread

from agentkit._store_access._types import (
    ENCODED_UPLOAD_PREFIX,
    ENCODED_UPLOADS_HEADER,
)
from agentkit.store import StoreClient, StoreServer, write_client_config

_TRANSCRIPT = b'{"role": "user", "text": "hello"}\n' * 200


class _UnseekableBytes(io.BytesIO):
    def seekable(self) -> bool:
        return False

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        raise io.UnsupportedOperation("not seekable")

    def tell(self) -> int:
        raise io.UnsupportedOperation("not seekable")


@pytest.mark.parametrize("mode", ["encoded", "legacy_gzip", "plain"])
def test_client_compresses_only_for_a_server_that_accepts_encoded_uploads(
    tmp_path: Path, mode: str
) -> None:
    uploads: list[tuple[str, str | None, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if mode in ("encoded", "legacy_gzip"):
                self.send_header("Accept-Encoding", "gzip")
            if mode == "encoded":
                self.send_header(
                    ENCODED_UPLOADS_HEADER, ENCODED_UPLOAD_PREFIX.rstrip("/")
                )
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
            uploads.append((self.path, self.headers["Content-Encoding"], body))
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
        read_fd, write_fd = os.pipe()
        os.write(write_fd, _TRANSCRIPT)
        os.close(write_fd)
        with os.fdopen(read_fd, "rb") as pipe:
            client.upsert_file_by_aliases(["t3:pipe"], pipe)

        config = tmp_path / "client.json"
        write_client_config(config, url, "token")
        env = {**os.environ, "AGENTKIT_STORE_CONFIG": str(config)}
        run_store_cli(env, "put", "/dev/stdin", stdin=_TRANSCRIPT.decode("utf-8"))

    assert len(uploads) == 6
    for path, encoding, body in uploads:
        if mode == "encoded":
            assert path.startswith(ENCODED_UPLOAD_PREFIX)
            assert encoding == "gzip"
            assert len(body) < len(_TRANSCRIPT) / 10
            assert gzip.decompress(body) == _TRANSCRIPT
        else:
            assert not path.startswith(ENCODED_UPLOAD_PREFIX)
            assert encoding is None
            assert body == _TRANSCRIPT


def test_mixed_rollout_falls_back_uncompressed_without_storing_gzip_bytes() -> None:
    stored: list[tuple[str, str | None, bytes]] = []
    rejected_encoded: list[str] = []

    class MixedRolloutHandler(BaseHTTPRequestHandler):
        def _reply(
            self,
            payload: dict[str, object],
            status: int = 200,
            *,
            advertise: bool = False,
        ) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if advertise:
                self.send_header("Accept-Encoding", "gzip")
                self.send_header(
                    ENCODED_UPLOADS_HEADER, ENCODED_UPLOAD_PREFIX.rstrip("/")
                )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if "/signature" in self.path:
                self._reply({"error": "not found"}, 404)
                return
            assert self.path == "/healthz"
            self._reply({"status": "ok"}, advertise=True)

        def do_PUT(self) -> None:
            if self.path.startswith(ENCODED_UPLOAD_PREFIX):
                rejected_encoded.append(self.path)
                self._reply({"error": "not found"}, 404)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            stored.append((self.path, self.headers["Content-Encoding"], body))
            self._reply(
                {
                    "artifact_id": "a" * 32,
                    "owner": "alice",
                    "content_type": "text/plain",
                    "size": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "created_at": "2026-01-01T00:00:00Z",
                    "aliases": [],
                },
                status=201 if self.command == "POST" else 200,
            )

        do_POST = do_PUT

        def log_message(self, format: str, *args: object) -> None:
            return None

    with serve_in_thread(HTTPServer(("127.0.0.1", 0), MixedRolloutHandler)) as url:
        client = StoreClient(url, "token")
        client.upload_file(_TRANSCRIPT)
        client.replace_file("a" * 32, _TRANSCRIPT)
        client.upsert_bytes_by_aliases(["t3:one"], _TRANSCRIPT)
        client.upsert_file_by_aliases(["t3:stream"], _UnseekableBytes(_TRANSCRIPT))

    assert len(rejected_encoded) == 4
    assert len(stored) == 4
    for path, encoding, body in stored:
        assert not path.startswith(ENCODED_UPLOAD_PREFIX)
        assert encoding is None
        assert body == _TRANSCRIPT


def _post(
    running_server: dict[str, object],
    body: bytes,
    encoding: str | None,
    *,
    path: str = "/v1/encoded/artifacts",
) -> tuple[int, dict[str, object]]:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
    headers = {"Authorization": f"Bearer {running_server['alice']}"}
    if encoding is not None:
        headers["Content-Encoding"] = encoding
    try:
        conn.request("POST", path, body=body, headers=headers)
        response = conn.getresponse()
        assert response.headers["Accept-Encoding"] == "gzip"
        assert response.headers[ENCODED_UPLOADS_HEADER] == ENCODED_UPLOAD_PREFIX.rstrip(
            "/"
        )
        return response.status, json.loads(response.read())
    finally:
        conn.close()


@pytest.mark.parametrize("path", ["/v1/encoded/artifacts", "/v1/artifacts"])
@pytest.mark.parametrize("encoding", [None, "identity", "gzip", "GZIP"])
def test_server_stores_the_uncompressed_content(
    running_server: dict[str, object], path: str, encoding: str | None
) -> None:
    content = b"x" * 1024
    is_gzip = encoding is not None and encoding.lower() == "gzip"
    status, artifact = _post(
        running_server,
        gzip.compress(content) if is_gzip else content,
        encoding,
        path=path,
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


def test_incompressible_upload_sent_uncompressed_and_non_upload_routes_reject_or_omit_headers(
    running_server: dict[str, object],
) -> None:
    client = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    incompressible = os.urandom(1024)
    assert len(gzip.compress(incompressible)) > 1024
    created = client.upload_file(incompressible)
    assert client.download_bytes(created.artifact_id) == incompressible

    streamed = client.upsert_file_by_aliases(
        ["doc:unseekable-random"], _UnseekableBytes(incompressible)
    )
    assert client.download_bytes(streamed.artifact_id) == incompressible

    server = running_server["server"]
    assert isinstance(server, StoreServer)
    auth = {"Authorization": f"Bearer {running_server['alice']}"}
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
    try:
        body = json.dumps({"aliases": ["doc:one"]}).encode()
        conn.request(
            "POST",
            f"/v1/artifacts/{created.artifact_id}/aliases",
            body=body,
            headers={**auth, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        assert response.status == 200
        assert "Accept-Encoding" not in response.headers
        assert ENCODED_UPLOADS_HEADER not in response.headers
    finally:
        conn.close()

    for method, bad_path in (
        ("POST", f"/v1/encoded/artifacts/{created.artifact_id}/aliases"),
        ("GET", f"/v1/encoded/artifacts/{created.artifact_id}"),
        ("GET", "/v1/encoded/aliases?alias=doc:one"),
        ("GET", "/v1/encoded/aliases/content?alias=doc:one"),
    ):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
        try:
            conn.request(method, bad_path, headers=auth)
            response = conn.getresponse()
            response.read()
            assert response.status == 404
            assert "Accept-Encoding" not in response.headers
            assert ENCODED_UPLOADS_HEADER not in response.headers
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
