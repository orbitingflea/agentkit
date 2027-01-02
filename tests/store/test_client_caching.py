"""Regression tests for StoreClient lazy SSL context, /healthz caching, and session batch reuse."""

from __future__ import annotations

import hashlib
import json
import os
import ssl
import sys
import urllib.request
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from store_helpers import serve_in_thread

from agentkit._store_access import _client as client_mod
from agentkit._store_access import _sessions as sessions_mod
from agentkit._store_access._types import (
    ENCODED_UPLOAD_PREFIX,
    ENCODED_UPLOADS_HEADER,
)
from agentkit.store import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    StoreClient,
    write_client_config,
)

_PAYLOAD = b'{"role": "user", "text": "hello world"}\n' * 100


def test_store_client_init_and_http_requests_skip_ssl_context_creation(
    monkeypatch: pytest.MonkeyPatch, running_server: dict[str, Any]
) -> None:
    calls = 0

    def fail_if_called(*_args: object, **_kwargs: object) -> ssl.SSLContext:
        nonlocal calls
        calls += 1
        raise AssertionError("ssl.create_default_context should not be called")

    monkeypatch.setattr(ssl, "create_default_context", fail_if_called)

    http_client = StoreClient(str(running_server["url"]), str(running_server["alice"]))
    StoreClient("https://example.com", "token")
    created = http_client.upload_file(b"hello world", content_type="text/plain")
    assert http_client.download_bytes(created.artifact_id) == b"hello world"
    assert calls == 0


def test_default_ssl_context_caches_invalidates_and_respects_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(client_mod, "_SSL_CONTEXT_CACHE", None)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.delenv("SSLKEYLOGFILE", raising=False)
    ca_file = tmp_path / "ca.pem"
    ca_file.write_bytes(b"")
    ca_dir_a, ca_dir_b = tmp_path / "certs-a", tmp_path / "certs-b"
    ca_dir_a.mkdir()
    ca_dir_b.mkdir()
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))

    ctx1 = client_mod._default_ssl_context()
    assert client_mod._default_ssl_context() is ctx1

    ca_file.write_bytes(b"\n")
    ctx2 = client_mod._default_ssl_context()
    assert ctx2 is not ctx1 and client_mod._default_ssl_context() is ctx2

    monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir_a))
    ctx_dir_1 = client_mod._default_ssl_context()
    ctx_dir_2 = client_mod._default_ssl_context()
    assert ctx_dir_1 is not ctx2 and ctx_dir_2 is not ctx_dir_1

    monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir_b))
    ctx_dir_3 = client_mod._default_ssl_context()
    assert ctx_dir_3 is not ctx_dir_2
    monkeypatch.delenv("SSL_CERT_DIR")

    keylog_a = tmp_path / "keys-a.log"
    keylog_b = tmp_path / "keys-b.log"
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog_a))
    ctx_kl_1 = client_mod._default_ssl_context()
    assert ctx_kl_1.keylog_filename == str(keylog_a)
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog_b))
    ctx_kl_2 = client_mod._default_ssl_context()
    assert ctx_kl_2.keylog_filename == str(keylog_b)
    monkeypatch.delenv("SSLKEYLOGFILE")
    ctx_after_kl = client_mod._default_ssl_context()
    assert ctx_after_kl.keylog_filename is None

    monkeypatch.delenv("SSL_CERT_FILE")
    sys_ca = tmp_path / "system-ca.pem"
    sys_ca.write_bytes(b"")
    sys_dir = tmp_path / "system-certs"
    sys_dir.mkdir()
    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: ssl.DefaultVerifyPaths(
            str(sys_ca),
            str(sys_dir),
            "SSL_CERT_FILE",
            str(sys_ca),
            "SSL_CERT_DIR",
            str(sys_dir),
        ),
    )
    ctx4 = client_mod._default_ssl_context()
    assert ctx4 is not ctx2 and client_mod._default_ssl_context() is ctx4
    sys_ca.write_bytes(b"\n")
    ctx5 = client_mod._default_ssl_context()
    assert ctx5 is not ctx4 and client_mod._default_ssl_context() is ctx5

    seen_contexts: list[object] = []
    handler = client_mod._EarlyHTTPSHandler()
    monkeypatch.setattr(
        handler,
        "do_open",
        lambda _cls, _req, *, context: seen_contexts.append(context) or object(),
    )
    handler.https_open(urllib.request.Request("https://example.com/healthz"))
    assert seen_contexts == [ctx5]

    explicit = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    explicit_handler = client_mod._EarlyHTTPSHandler(context=explicit)
    monkeypatch.setattr(
        explicit_handler,
        "do_open",
        lambda _cls, _req, *, context: seen_contexts.append(context) or object(),
    )
    explicit_handler.https_open(urllib.request.Request("https://example.com/healthz"))
    assert seen_contexts[-1] is explicit

    created: list[object] = []
    monkeypatch.setattr(
        ssl,
        "create_default_context",
        lambda: created.append(object()) or created[-1],
    )
    m1, m2 = client_mod._default_ssl_context(), client_mod._default_ssl_context()
    assert m1 is not m2 and created == [m1, m2]


def test_default_ssl_context_windows_and_empty_cert_dir_bypass_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(client_mod, "_SSL_CONTEXT_CACHE", None)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.delenv("SSLKEYLOGFILE", raising=False)
    ca_file = tmp_path / "ca.pem"
    ca_file.write_bytes(b"")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))

    ctx_unset = client_mod._default_ssl_context()
    assert client_mod._default_ssl_context() is ctx_unset

    monkeypatch.setenv("SSL_CERT_DIR", "")
    ctx_empty_1 = client_mod._default_ssl_context()
    ctx_empty_2 = client_mod._default_ssl_context()
    assert ctx_empty_1 is not ctx_unset
    assert ctx_empty_2 is not ctx_empty_1
    monkeypatch.delenv("SSL_CERT_DIR")
    assert client_mod._default_ssl_context() is ctx_unset

    monkeypatch.setattr(sys, "platform", "win32")
    if not hasattr(ssl, "enum_certificates"):
        monkeypatch.setattr(ssl, "enum_certificates", lambda _store: [], raising=False)
    ctx_win_1 = client_mod._default_ssl_context()
    ctx_win_2 = client_mod._default_ssl_context()
    assert ctx_win_1 is not ctx_unset
    assert ctx_win_2 is not ctx_win_1


def test_default_ssl_context_invalidates_on_capath_in_place_and_symlink_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(client_mod, "_SSL_CONTEXT_CACHE", None)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.delenv("SSLKEYLOGFILE", raising=False)

    sys_ca = tmp_path / "system-ca.pem"
    sys_ca.write_bytes(b"")
    sys_dir = tmp_path / "system-certs"
    sys_dir.mkdir()
    direct_cert = sys_dir / "11111111.0"
    direct_cert.write_bytes(b"cert-v1")

    target_a = tmp_path / "target-a.pem"
    target_a.write_bytes(b"target-a")
    target_b = tmp_path / "target-b.pem"
    target_b.write_bytes(b"target-b-updated")
    mid_link = tmp_path / "mid.pem"
    mid_link.symlink_to(target_a)
    (sys_dir / "22222222.0").symlink_to(mid_link)

    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: ssl.DefaultVerifyPaths(
            str(sys_ca),
            str(sys_dir),
            "SSL_CERT_FILE",
            str(sys_ca),
            "SSL_CERT_DIR",
            str(sys_dir),
        ),
    )

    def dir_meta() -> tuple[int, int, int, int, int]:
        st = os.stat(sys_dir)
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    ctx1 = client_mod._default_ssl_context()
    assert client_mod._default_ssl_context() is ctx1
    dir_meta_before = dir_meta()

    direct_cert.write_bytes(b"cert-v2-longer")
    assert dir_meta() == dir_meta_before
    ctx2 = client_mod._default_ssl_context()
    assert ctx2 is not ctx1 and client_mod._default_ssl_context() is ctx2

    mid_link.unlink()
    mid_link.symlink_to(target_b)
    assert dir_meta() == dir_meta_before
    ctx3 = client_mod._default_ssl_context()
    assert ctx3 is not ctx2 and client_mod._default_ssl_context() is ctx3

    target_b.write_bytes(b"target-b-v2-even-longer")
    assert dir_meta() == dir_meta_before
    ctx4 = client_mod._default_ssl_context()
    assert ctx4 is not ctx3 and client_mod._default_ssl_context() is ctx4

    real_scandir = os.scandir

    def fail_sys_dir(path: Any = ".") -> Any:
        if str(path) == str(sys_dir):
            raise PermissionError("unreadable capath")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", fail_sys_dir)
    ctx_unreadable_1 = client_mod._default_ssl_context()
    ctx_unreadable_2 = client_mod._default_ssl_context()
    assert ctx_unreadable_1 is not ctx4
    assert ctx_unreadable_2 is not ctx_unreadable_1


@pytest.mark.parametrize("healthz_mode", ["encoded", "plain", "not_found"])
def test_encoded_uploads_capability_is_cached_per_client(healthz_mode: str) -> None:
    healthz_calls = 0
    upload_paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if healthz_mode == "encoded" and status == 200:
                self.send_header(
                    ENCODED_UPLOADS_HEADER, ENCODED_UPLOAD_PREFIX.rstrip("/")
                )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            nonlocal healthz_calls
            if self.path == "/healthz":
                healthz_calls += 1
                if healthz_mode == "not_found":
                    self._reply({"error": "not found"}, 404)
                else:
                    self._reply({"status": "ok"})
                return
            self._reply({"error": "not found"}, 404)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            upload_paths.append(self.path)
            self._reply(
                {
                    "artifact_id": "a" * 32,
                    "owner": "alice",
                    "content_type": "application/octet-stream",
                    "size": len(_PAYLOAD),
                    "sha256": hashlib.sha256(_PAYLOAD).hexdigest(),
                    "created_at": "2026-01-01T00:00:00Z",
                    "aliases": [],
                },
                status=201,
            )

        def log_message(self, format: str, *args: object) -> None:
            return None

    with serve_in_thread(HTTPServer(("127.0.0.1", 0), Handler)) as url:
        client = StoreClient(url, "token")
        for _ in range(4):
            client.upload_file(_PAYLOAD)

    assert healthz_calls == 1
    assert len(upload_paths) == 4
    if healthz_mode == "encoded":
        assert all(p.startswith(ENCODED_UPLOAD_PREFIX) for p in upload_paths)
    else:
        assert all(not p.startswith(ENCODED_UPLOAD_PREFIX) for p in upload_paths)


def test_transient_5xx_healthz_is_not_cached_as_false() -> None:
    healthz_calls = 0
    upload_encodings: list[str | None] = []

    class FlakyHealthzHandler(BaseHTTPRequestHandler):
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
                self.send_header(
                    ENCODED_UPLOADS_HEADER, ENCODED_UPLOAD_PREFIX.rstrip("/")
                )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            nonlocal healthz_calls
            assert self.path == "/healthz"
            healthz_calls += 1
            if healthz_calls == 1:
                self._reply({"error": "temporary outage"}, 503)
            else:
                self._reply({"status": "ok"}, 200, advertise=True)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            upload_encodings.append(self.headers.get("Content-Encoding"))
            self._reply(
                {
                    "artifact_id": "a" * 32,
                    "owner": "alice",
                    "content_type": "application/octet-stream",
                    "size": len(_PAYLOAD),
                    "sha256": hashlib.sha256(_PAYLOAD).hexdigest(),
                    "created_at": "2026-01-01T00:00:00Z",
                    "aliases": [],
                },
                status=201,
            )

        def log_message(self, format: str, *args: object) -> None:
            return None

    with serve_in_thread(HTTPServer(("127.0.0.1", 0), FlakyHealthzHandler)) as url:
        client = StoreClient(url, "token")
        client.upload_file(_PAYLOAD)
        client.upload_file(_PAYLOAD)
        client.upload_file(_PAYLOAD)

    assert healthz_calls == 2
    assert upload_encodings == [None, "gzip", "gzip"]


def test_read_stored_native_sessions_reuses_client_and_deduplicates_healthz(
    running_server: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "store.json"
    write_client_config(config, running_server["url"], running_server["alice"])
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(config))
    running_server["server"].max_bytes = 1 << 20

    seeder = StoreClient.from_config()
    hit_ids = [f"00000000-0000-0000-0000-00000000000{i}" for i in range(2)]
    miss_ids = [f"00000000-0000-0000-0000-00000000001{i}" for i in range(4)]
    for i, uid in enumerate(hit_ids):
        row = {
            "type": "user",
            "uuid": f"u-{i}",
            "message": {"role": "user", "content": f"msg {i}"},
        }
        seeder.upsert_bytes_by_aliases(
            [f"native-trace:{uid}"],
            (json.dumps(row) + "\n").encode(),
            content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
        )

    healthz_hits = 0
    orig_get = running_server["server"].RequestHandlerClass.do_GET

    def counting_get(handler: Any) -> None:
        nonlocal healthz_hits
        if handler.path.split("?", 1)[0] == "/healthz":
            healthz_hits += 1
        orig_get(handler)

    monkeypatch.setattr(
        running_server["server"].RequestHandlerClass, "do_GET", counting_get
    )

    from_config_calls = 0
    real_from_config = StoreClient.from_config

    def counting_from_config(config_path: Path | None = None) -> StoreClient:
        nonlocal from_config_calls
        from_config_calls += 1
        return real_from_config(config_path)

    monkeypatch.setattr(StoreClient, "from_config", staticmethod(counting_from_config))

    located, missing, unresolved = sessions_mod.read_stored_native_sessions(
        [("claude", uid) for uid in hit_ids],
        view="messages",
        limit=10,
    )
    assert [uid for _, uid, _ in located] == hit_ids
    assert missing == []
    assert unresolved == []
    assert from_config_calls == 1
    assert healthz_hits == 0

    from_config_calls = 0
    healthz_hits = 0
    located, missing, unresolved = sessions_mod.read_stored_native_sessions(
        [("claude", uid) for uid in (*hit_ids, *miss_ids)],
        view="messages",
        limit=10,
    )
    assert [uid for _, uid, _ in located] == hit_ids
    assert [uid for _, uid in missing] == miss_ids
    assert unresolved == []
    assert from_config_calls == 1
    assert healthz_hits == 1

    from_config_calls = 0
    healthz_hits = 0
    located, missing, unresolved = sessions_mod.read_stored_native_sessions(
        [("claude", uid) for uid in miss_ids],
        view="messages",
        limit=10,
    )
    assert located == []
    assert [uid for _, uid in missing] == miss_ids
    assert unresolved == []
    assert from_config_calls == 1
    assert healthz_hits == 1

    from_config_calls = 0
    assert sessions_mod.read_stored_native_sessions([], view="messages", limit=10) == (
        [],
        [],
        [],
    )
    assert from_config_calls == 0


def test_read_stored_native_sessions_classifies_mid_batch_proxy_404_as_unresolved(
    running_server: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "store.json"
    write_client_config(config, running_server["url"], running_server["alice"])
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(config))
    running_server["server"].max_bytes = 1 << 20

    hit_id = "00000000-0000-0000-0000-000000000030"
    miss_ids = [
        "00000000-0000-0000-0000-000000000031",
        "00000000-0000-0000-0000-000000000032",
    ]
    row = {
        "type": "user",
        "uuid": "u-hit",
        "message": {"role": "user", "content": "present"},
    }
    StoreClient.from_config().upsert_bytes_by_aliases(
        [f"native-trace:{hit_id}"],
        (json.dumps(row) + "\n").encode(),
        content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
    )

    proxy_down = False
    orig_get = running_server["server"].RequestHandlerClass.do_GET

    def proxy_outage_get(handler: Any) -> None:
        nonlocal proxy_down
        if proxy_down:
            body = b'{"error":"proxy not found"}'
            handler.send_response(404)
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return
        orig_get(handler)
        if hit_id in handler.path:
            proxy_down = True

    monkeypatch.setattr(
        running_server["server"].RequestHandlerClass, "do_GET", proxy_outage_get
    )

    located, missing, unresolved = sessions_mod.read_stored_native_sessions(
        [("claude", hit_id), *(("claude", uid) for uid in miss_ids)],
        view="messages",
        limit=10,
    )
    assert [uid for _, uid, _ in located] == [hit_id]
    assert missing == []
    assert unresolved == [("claude", uid) for uid in miss_ids]


def test_read_stored_native_sessions_preserves_wrong_url_bad_config_and_forwards_iter_args(
    running_server: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong_config = tmp_path / "wrong.json"
    write_client_config(
        wrong_config, f"{running_server['url']}/wrong", running_server["alice"]
    )
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(wrong_config))

    sessions = [
        ("claude", "00000000-0000-0000-0000-000000000021"),
        ("claude", "00000000-0000-0000-0000-000000000022"),
    ]
    located, missing, unresolved = sessions_mod.read_stored_native_sessions(
        sessions, view="messages", limit=10
    )
    assert located == []
    assert missing == []
    assert unresolved == sessions

    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(tmp_path / "missing.json"))
    located, missing, unresolved = sessions_mod.read_stored_native_sessions(
        sessions, view="messages", limit=10
    )
    assert located == []
    assert missing == []
    assert unresolved == sessions

    assert not hasattr(sessions_mod, "_iter_stored")

    seen_calls: list[tuple[tuple[str, ...], StoreClient | None, bool]] = []

    def fake_iter_stored(
        aliases: Sequence[str],
        *,
        client: StoreClient | None = None,
        check_health: bool = True,
    ) -> Iterator[tuple[str, bytes, str]]:
        seen_calls.append((tuple(aliases), client, check_health))
        row = {
            "type": "user",
            "uuid": "u-mock",
            "message": {"role": "user", "content": "from mock"},
        }
        yield (
            aliases[0],
            (json.dumps(row) + "\n").encode(),
            JSONL_TRANSCRIPT_CONTENT_TYPE,
        )

    explicit_client = StoreClient(running_server["url"], running_server["alice"])
    monkeypatch.setattr(sessions_mod, "iter_stored_aliases", fake_iter_stored)
    found = sessions_mod.read_stored_session(
        ["native-trace:00000000-0000-0000-0000-000000000021"],
        view="messages",
        limit=10,
        client=explicit_client,
        check_health=False,
    )
    assert found is not None
    assert [ev.text for ev in found.events] == ["from mock"]
    assert seen_calls == [
        (
            ("native-trace:00000000-0000-0000-0000-000000000021",),
            explicit_client,
            False,
        )
    ]
