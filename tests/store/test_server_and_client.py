"""End-to-end HTTP server and client tests for `agentkit store`."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from agentkit.store._client import StoreClient, StoreClientConfig, resolve_client_config
from agentkit.store._db import StoreDB
from agentkit.store._errors import (
    StoreAuthError,
    StoreConfigError,
    StoreForbiddenError,
    StoreLimitError,
)
from agentkit.store._server import StoreHTTPServer
from agentkit.store._storage import BlobStorage


@contextmanager
def running_store(
    tmp_path: Path,
    *,
    cache_max_bytes: int = 1024 * 1024,
    max_upload_bytes: int = 1024 * 1024,
) -> Generator[tuple[str, StoreDB, BlobStorage]]:
    db = StoreDB(tmp_path / "state" / "catalog.sqlite")
    storage = BlobStorage(
        db,
        tmp_path / "cache",
        tmp_path / "cold",
        cache_max_bytes=cache_max_bytes,
        max_upload_bytes=max_upload_bytes,
    )
    httpd = StoreHTTPServer(("127.0.0.1", 0), db, storage, rotate_interval=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", db, storage
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)


def test_auth_isolation_cross_sandbox_read_and_revocation(tmp_path: Path) -> None:
    with running_store(tmp_path, cache_max_bytes=64, max_upload_bytes=256) as (
        url,
        db,
        storage,
    ):
        tok_host, _ = db.tokens.mint_token("host", "trusted")
        tok_a, _ = db.tokens.mint_token("sandbox-a", "sandbox")
        tok_b, _ = db.tokens.mint_token("sandbox-b", "sandbox")

        c_host = StoreClient(StoreClientConfig(url=url, token=tok_host))
        c_a = StoreClient(StoreClientConfig(url=url, token=tok_a))
        c_b = StoreClient(StoreClientConfig(url=url, token=tok_b))

        assert c_host.health() == {"ok": True}

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{url}/v1/resolve?id=anything")
        assert exc_info.value.code == 401

        with pytest.raises(StoreForbiddenError):
            c_a.put_bytes(b"squat", aliases=[("t3", "host-thread")])

        created = c_a.put_bytes(
            b"sandbox-a-secret-report-" * 4,
            filename="报告.txt",
            content_type="text/html",
        )
        aid = created["id"]
        assert aid.startswith("art_")
        assert created["owner"] == "sandbox-a"
        assert created["filename"] == "报告.txt"
        assert created["version"] == 1

        data, headers = c_b.get_bytes(aid)
        assert data == b"sandbox-a-secret-report-" * 4
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Content-Type"] == "application/octet-stream"
        assert headers["Content-Disposition"] == "attachment"
        assert headers["X-Artifact-Content-Type"] == "text/html"

        with pytest.raises(StoreForbiddenError):
            c_b.put_bytes(b"tampered", artifact_id=aid)

        with pytest.raises(StoreForbiddenError):
            c_b.bind_aliases(aid, [("chat", "hijack")])

        host_art = c_host.put_bytes(
            b"host-thread-body",
            aliases=[("t3", "host-thread")],
        )
        assert [m["id"] for m in c_host.resolve("host-thread")] == [host_art["id"]]
        assert c_a.resolve("host-thread") == []
        assert c_b.resolve("host-thread") == []
        assert [m["id"] for m in c_b.resolve(aid)] == [aid]

        updated = c_a.put_bytes(b"v2-payload-" * 8, artifact_id=aid)
        assert updated["version"] == 2
        assert c_b.get_bytes(aid)[0] == b"v2-payload-" * 8

        report = storage.rotate()
        assert report.archived >= 1
        assert report.evicted >= 1
        assert c_b.get_bytes(aid)[0] == b"v2-payload-" * 8

        with pytest.raises(StoreLimitError):
            c_a.put_bytes(b"Z" * 300)

        assert db.tokens.revoke_token("sandbox-b") == 1
        with pytest.raises(StoreAuthError):
            c_b.get_bytes(aid)


def test_config_resolution_and_symlink_rejection(tmp_path: Path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text("a" * 64 + "\n", encoding="utf-8")
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "store": {
                    "url": "https://store.example.test/",
                    "tokenFile": str(token_file),
                }
            }
        ),
        encoding="utf-8",
    )

    resolved = resolve_client_config(env={}, config_path=cfg_path)
    assert resolved.url == "https://store.example.test"
    assert resolved.token == "a" * 64

    link = tmp_path / "link-token"
    link.symlink_to(token_file)
    with pytest.raises(StoreConfigError):
        resolve_client_config(
            url="https://store.example.test",
            token_file=link,
            env={},
            config_path=tmp_path / "missing.json",
        )

    with pytest.raises(StoreConfigError, match="https"):
        resolve_client_config(
            url="http://store.example.test",
            token_file=token_file,
            env={},
            config_path=tmp_path / "missing.json",
        )
