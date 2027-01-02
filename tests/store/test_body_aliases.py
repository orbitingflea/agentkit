from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from store_helpers import serve_in_thread

from agentkit._store_access._types import (
    ENCODED_UPLOAD_PREFIX,
    ENCODED_UPLOADS_HEADER,
)
from agentkit.store import StoreClient, StoreHttpError, StoreServer
from agentkit.store._server import StoreRequestHandler


def _many_aliases(count: int, prefix: str = "provider") -> list[str]:
    return [f"{prefix}:session-{i:04d}" for i in range(count)]


def test_atomic_upsert_with_over_1024_aliases_and_late_existing_match(
    running_server: dict[str, object], tmp_path: Path
) -> None:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    server.max_bytes = 200_000
    url = str(running_server["url"])
    alice = StoreClient(url, str(running_server["alice"]))
    bob = StoreClient(url, str(running_server["bob"]))

    aliases = ["t3:thread:big", *_many_aliases(1300)]
    late_alias = aliases[1200]
    existing = alice.upsert_bytes_by_aliases(
        [late_alias], b"initial", content_type="text/plain"
    )
    moved_src = alice.upsert_bytes_by_aliases(
        ["chat:old-doc", "chat:room-current"], b"other"
    )

    updated = alice.upsert_bytes_by_aliases(
        aliases,
        b"merged content",
        content_type="text/plain",
        move_aliases=["chat:room-current", "chat:new-tag"],
    )
    assert updated.artifact_id == existing.artifact_id
    assert len(updated.aliases) == len(aliases) + 2
    assert bob.download_bytes(existing.artifact_id) == b"merged content"
    assert bob.resolve_alias(aliases[0]).artifact_id == existing.artifact_id
    assert bob.resolve_alias(late_alias).artifact_id == existing.artifact_id
    assert bob.resolve_alias("chat:room-current").artifact_id == existing.artifact_id
    assert bob.resolve_alias("chat:old-doc").aliases == ("chat:old-doc",)
    assert bob.download_bytes(moved_src.artifact_id) == b"other"

    file_path = tmp_path / "payload.txt"
    file_path.write_bytes(b"from file")
    with pytest.raises(StoreHttpError) as mismatch:
        alice.upsert_file_by_aliases(
            aliases,
            file_path,
            content_type="text/plain",
            if_content_type="application/json",
            move_aliases=["chat:new-tag"],
        )
    assert mismatch.value.status == 412

    from_file = alice.upsert_file_by_aliases(
        aliases,
        file_path,
        content_type="text/plain",
        if_content_type="text/plain",
        move_aliases=["chat:new-tag"],
    )
    assert from_file.artifact_id == existing.artifact_id
    assert bob.download_bytes(existing.artifact_id) == b"from file"


def test_large_alias_upsert_skips_query_string_encoding(
    running_server: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit._store_access import _client as client_mod

    server = running_server["server"]
    assert isinstance(server, StoreServer)
    server.max_bytes = 200_000
    alice = StoreClient(str(running_server["url"]), str(running_server["alice"]))

    def fail_alias_query(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("_alias_query should not run above MAX_QUERY_ALIASES")

    monkeypatch.setattr(client_mod, "_alias_query", fail_alias_query)
    aliases = _many_aliases(1025)
    created = alice.upsert_bytes_by_aliases(aliases, b"skip-query")
    assert len(created.aliases) == 1025


def test_large_alias_conflicts_and_ownership_fail_atomically(
    running_server: dict[str, object],
) -> None:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    server.max_bytes = 200_000
    url = str(running_server["url"])
    alice = StoreClient(url, str(running_server["alice"]))
    bob = StoreClient(url, str(running_server["bob"]))

    first = alice.upsert_bytes_by_aliases(["t3:thread:1"], b"first")
    second = alice.upsert_bytes_by_aliases(["provider:session-1200"], b"second")
    foreign = bob.upsert_bytes_by_aliases(["provider:session-1250"], b"foreign")
    move_holder = alice.upsert_bytes_by_aliases(["chat:holder", "chat:latest"], b"hold")

    conflict_aliases = ["t3:thread:1", *_many_aliases(1205)]
    with pytest.raises(StoreHttpError) as conflict_err:
        alice.upsert_bytes_by_aliases(
            conflict_aliases, b"nope", move_aliases=["chat:latest"]
        )
    assert conflict_err.value.status == 409
    assert bob.download_bytes(first.artifact_id) == b"first"
    assert bob.download_bytes(second.artifact_id) == b"second"
    assert bob.resolve_alias("chat:latest").artifact_id == move_holder.artifact_id
    with pytest.raises(StoreHttpError) as missing:
        bob.resolve_alias("provider:session-0001")
    assert missing.value.status == 404

    foreign_aliases = ["t3:thread:new", *_many_aliases(1255)]
    with pytest.raises(StoreHttpError) as foreign_err:
        alice.upsert_bytes_by_aliases(
            foreign_aliases, b"steal", move_aliases=["chat:latest"]
        )
    assert foreign_err.value.status == 403
    assert bob.download_bytes(foreign.artifact_id) == b"foreign"
    assert bob.resolve_alias("chat:latest").artifact_id == move_holder.artifact_id


def test_large_alias_upsert_uses_gzip_and_delta_encoding(
    running_server: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    server.max_bytes = 200_000
    url = str(running_server["url"])
    alice = StoreClient(url, str(running_server["alice"]))

    recorded: list[tuple[str, str | None, int]] = []
    real_body = StoreRequestHandler.request_body

    def record(self: StoreRequestHandler, max_bytes: int | None):
        recorded.append(
            (
                self.path,
                self.headers["Content-Encoding"],
                int(self.headers["Content-Length"]),
            )
        )
        return real_body(self, max_bytes)

    monkeypatch.setattr(StoreRequestHandler, "request_body", record)

    aliases = ["t3:thread:delta", *_many_aliases(1100)]
    old = random.Random(7).randbytes(80_000)
    new = old[:30_000] + b"patched" + old[30_050:] + b"tail"

    created = alice.upsert_bytes_by_aliases(aliases, old)
    updated = alice.upsert_bytes_by_aliases(aliases, new)

    assert updated.artifact_id == created.artifact_id
    assert alice.download_bytes(created.artifact_id) == new
    post_uploads = [entry for entry in recorded if entry[0].endswith("/aliases")]
    assert len(post_uploads) == 2
    assert post_uploads[0][0] == "/v1/encoded/aliases"
    assert post_uploads[0][1] == "gzip"
    assert post_uploads[1][0] == "/v1/encoded/aliases"
    assert post_uploads[1][1] == "rdiff, gzip"
    assert post_uploads[1][2] < 20_000


def test_large_alias_upsert_falls_back_uncompressed_on_mixed_rollout() -> None:
    received: list[tuple[str, str | None, bytes]] = []
    rejected: list[str] = []

    class MixedHandler(BaseHTTPRequestHandler):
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
            assert self.path == "/healthz"
            self._reply({"status": "ok"}, advertise=True)

        def do_POST(self) -> None:
            if self.path.startswith(ENCODED_UPLOAD_PREFIX):
                rejected.append(self.path)
                self._reply({"error": "not found"}, 404)
                return
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers["Content-Encoding"], raw))
            _, content = raw.split(b"\n", 1)
            self._reply(
                {
                    "artifact_id": "a" * 32,
                    "owner": "alice",
                    "content_type": self.headers.get("Content-Type", "text/plain"),
                    "size": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "created_at": "2027-01-01T00:00:00Z",
                    "aliases": [],
                }
            )

        def log_message(self, format: str, *args: object) -> None:
            return None

    aliases = _many_aliases(1050)
    payload = b"hello" * 200
    with serve_in_thread(HTTPServer(("127.0.0.1", 0), MixedHandler)) as url:
        client = StoreClient(url, "token")
        artifact = client.upsert_bytes_by_aliases(aliases, payload)

    assert artifact.size == len(payload)
    assert "/v1/encoded/aliases" in rejected
    assert len(received) == 1
    path, encoding, raw = received[0]
    assert path == "/v1/aliases"
    assert encoding is None
    meta_line, content = raw.split(b"\n", 1)
    assert json.loads(meta_line) == {"aliases": aliases}
    assert content == payload


def test_long_query_falls_back_to_put_on_older_server_when_under_1024_aliases() -> None:
    put_paths: list[str] = []

    class LegacyServer(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._reply({"status": "ok"})
            else:
                self._reply({"error": "not found"}, 404)

        def do_POST(self) -> None:
            self._reply({"error": "not found"}, 404)

        def do_PUT(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            put_paths.append(self.path)
            self._reply(
                {
                    "artifact_id": "b" * 32,
                    "owner": "alice",
                    "content_type": "text/plain",
                    "size": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "created_at": "2027-01-01T00:00:00Z",
                    "aliases": [],
                }
            )

        def log_message(self, format: str, *args: object) -> None:
            return None

    medium_aliases = [f"provider:{'x' * 60}-{i:03d}" for i in range(80)]
    with serve_in_thread(HTTPServer(("127.0.0.1", 0), LegacyServer)) as url:
        client = StoreClient(url, "token")
        artifact = client.upsert_bytes_by_aliases(medium_aliases, b"legacy payload")
    assert artifact.size == len(b"legacy payload")
    assert len(put_paths) == 1
    assert put_paths[0].startswith("/v1/aliases?alias=")


def _post_aliases(
    running_server: dict[str, object],
    body: bytes,
    *,
    path: str = "/v1/aliases",
    encoding: str | None = None,
) -> tuple[int, dict[str, object]]:
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
    headers = {
        "Authorization": f"Bearer {running_server['alice']}",
        "Content-Type": "text/plain",
    }
    if encoding is not None:
        headers["Content-Encoding"] = encoding
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_post_aliases_validation_and_limits(
    running_server: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default running_server has max_bytes=1024; metadata line has its own budget,
    # while content still enforces max_bytes=1024.
    status, empty_art = _post_aliases(running_server, b'{"aliases":["doc:empty"]}\n')
    assert status == 200
    assert empty_art["size"] == 0

    for bad_body, encoding, expected in (
        (b'{"aliases":["doc:a"]}', None, 400),
        (b"not-json\nhello", None, 400),
        (b"[]\nhello", None, 400),
        (b'{"aliases":["doc:a"],"extra":1}\nhello', None, 400),
        (b'{"aliases":[]}\nhello', None, 400),
        (b'{"aliases":[123]}\nhello', None, 400),
        (b'{"aliases":["doc:a"],"move_aliases":"bad"}\nhello', None, 400),
        (b'{"aliases":["doc:a"],"if_content_type":123}\nhello', None, 400),
        (b'{"aliases":["doc:a"],"move_aliases":["doc:a"]}\nhello', None, 400),
        (b'{"aliases":["doc:big"]}\n' + b"x" * 1025, None, 413),
        (gzip.compress(b'{"aliases":["doc:big"]}\n' + b"x" * 1025), "gzip", 413),
        (b"not gzip", "gzip", 400),
        (b'{"aliases":["doc:a"]}\nhello', "br", 415),
    ):
        got, _ = _post_aliases(running_server, bad_body, encoding=encoding)
        assert got == expected, (bad_body[:40], encoding, got, expected)

    # Also verify metadata line limit returns 413.
    from agentkit.store import _server as server_mod

    monkeypatch.setattr(server_mod, "_MAX_ALIAS_BODY_BYTES", 64)
    got, _ = _post_aliases(
        running_server,
        json.dumps({"aliases": ["doc:" + "a" * 80]}).encode() + b"\nhi",
    )
    assert got == 413

    # POST /v1/aliases/signature enforces field validation and MAX_ALIASES_PER_CALL.
    got, _ = _post_aliases(
        running_server,
        b'{"aliases":["doc:a"],"extra":1}',
        path="/v1/aliases/signature",
    )
    assert got == 400
    monkeypatch.setattr(server_mod, "MAX_ALIASES_PER_CALL", 2)
    got, _ = _post_aliases(
        running_server,
        b'{"aliases":["doc:a","doc:b","doc:c"]}',
        path="/v1/aliases/signature",
    )
    assert got == 400
    got, _ = _post_aliases(
        running_server,
        b'{"aliases":["doc:a","doc:b","doc:c"]}\nhi',
    )
    assert got == 400

    # Query-string PUT /v1/aliases still enforces the 1024-alias query cap.
    server = running_server["server"]
    assert isinstance(server, StoreServer)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
    try:
        query = "&".join(["alias=doc:a"] * 1025)
        conn.request(
            "PUT",
            f"/v1/aliases?{query}",
            body=b"hi",
            headers={"Authorization": f"Bearer {running_server['alice']}"},
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
    finally:
        conn.close()
