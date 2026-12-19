"""Invariant regression tests for I10 (origin port, key immutability) and I11 (bounded notices)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat

from agentkit.chat import MockRuntime
from agentkit.chat._web_http import LOOPBACK_HOSTS, origin_allowed
from agentkit.chat.web import WebAdapter, WebServer

P = "proj"


def _call(
    server: WebServer,
    method: str,
    path: str,
    body: object = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    host, port = server.address
    conn = http.client.HTTPConnection(host, port, timeout=5)
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    is_json = resp.getheader("Content-Type", "").startswith("application/json")
    return resp.status, json.loads(raw) if is_json else raw


@pytest.mark.parametrize(
    ("origin", "port", "expected"),
    [
        # Explicit matching port on non-default server port.
        ("http://localhost:17920", 17920, True),
        ("https://localhost:17920", 17920, True),
        ("http://127.0.0.1:17920", 17920, True),
        ("http://[::1]:17920", 17920, True),
        ("HTTP://LOCALHOST:17920", 17920, True),
        # Portless origins carry default ports (80/443) and must not match 17920.
        ("http://localhost", 17920, False),
        ("https://localhost", 17920, False),
        ("http://127.0.0.1", 17920, False),
        ("http://[::1]", 17920, False),
        ("http://localhost:80", 17920, False),
        ("https://localhost:443", 17920, False),
        ("http://localhost:17921", 17920, False),
        # Portless http matches only port 80; portless https matches only port 443.
        ("http://localhost", 80, True),
        ("http://127.0.0.1", 80, True),
        ("http://[::1]", 80, True),
        ("http://localhost:80", 80, True),
        ("https://localhost:80", 80, True),
        ("https://localhost", 80, False),
        ("http://localhost:443", 80, False),
        ("https://localhost", 443, True),
        ("https://127.0.0.1", 443, True),
        ("https://[::1]", 443, True),
        ("https://localhost:443", 443, True),
        ("http://localhost:443", 443, True),
        ("http://localhost", 443, False),
        ("https://localhost:80", 443, False),
        # Malformed, extra components, userinfo, foreign hosts, non-http schemes.
        ("http://localhost:", 80, False),
        ("http://[::1]:", 80, False),
        ("https://localhost:", 443, False),
        ("http://localhost:17920/", 17920, False),
        ("http://localhost:17920?a=1", 17920, False),
        ("http://localhost:17920?", 17920, False),
        ("http://localhost:17920#frag", 17920, False),
        ("http://localhost:17920#", 17920, False),
        ("http://user@localhost:17920", 17920, False),
        ("ftp://localhost:17920", 17920, False),
        ("http://evil.example:17920", 17920, False),
        ("null", 17920, False),
    ],
)
def test_origin_allowed_requires_exact_effective_port(
    origin: str, port: int, expected: bool
) -> None:
    assert origin_allowed(origin, LOOPBACK_HOSTS, port) is expected


def test_web_server_rejects_portless_localhost_origin(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path)
    with (
        chat(tmp_path, adapter, MockRuntime()) as (_, router),
        WebServer(router, adapter) as server,
    ):
        port = server.address[1]
        assert port not in (80, 443)
        path = f"/v1/projects/{P}/threads"
        for bad_origin in (
            "http://localhost",
            "https://localhost",
            "http://127.0.0.1",
            "http://[::1]",
            "http://localhost:80",
            "https://localhost:443",
        ):
            status, body = _call(server, "GET", path, headers={"Origin": bad_origin})
            assert (status, body) == (403, {"error": "forbidden host or origin"})

        ok_headers = {"Origin": f"http://localhost:{port}"}
        assert _call(server, "GET", path, headers=ok_headers) == (200, {"threads": []})


def test_rename_keeps_key_immutable_and_preserves_attachments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = WebAdapter(tmp_path)
    with (
        chat(tmp_path, adapter, MockRuntime()) as (core, router),
        WebServer(router, adapter) as server,
    ):
        router.bind_thread(P, "k1", "s1", title="Original")
        src = tmp_path / "pic.png"
        src.write_bytes(b"\x89PNG-keep")
        core.post(P, "k1", "see attached", files=[str(src)])

        page = _call(server, "GET", f"/v1/projects/{P}/threads/k1/messages")[1]
        stored = page["messages"][-1]["files"][0]

        rename_calls: list[tuple[str, str, str, str | None]] = []
        real_on_rename = core.on_rename

        def spy_on_rename(
            project: str,
            old_key: str,
            new_key: str,
            new_title: str | None = None,
        ) -> bool:
            rename_calls.append((project, old_key, new_key, new_title))
            return real_on_rename(project, old_key, new_key, new_title=new_title)

        monkeypatch.setattr(core, "on_rename", spy_on_rename)

        status, patched = _call(
            server, "PATCH", f"/v1/projects/{P}/threads/k1", {"title": "Renamed Once"}
        )
        assert status == 200
        assert patched["key"] == "k1"
        assert patched["title"] == "Renamed Once"
        assert _call(server, "GET", f"/v1/projects/{P}/threads/k1/files/{stored}") == (
            200,
            b"\x89PNG-keep",
        )

        status, updated = _call(
            server,
            "POST",
            f"/v1/projects/{P}/threads",
            {"key": "k1", "title": "Renamed Twice"},
        )
        assert status == 200
        assert updated["key"] == "k1"
        assert updated["title"] == "Renamed Twice"
        assert rename_calls == [
            (P, "k1", "k1", "Renamed Once"),
            (P, "k1", "k1", "Renamed Twice"),
        ]
        after = _call(server, "GET", f"/v1/projects/{P}/threads/k1/messages")[1]
        assert after["messages"][-1]["files"] == [stored]
        assert _call(server, "GET", f"/v1/projects/{P}/threads/k1/files/{stored}") == (
            200,
            b"\x89PNG-keep",
        )


def test_web_adapter_notices_bounded_at_1024_threads(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path)
    for i in range(1024):
        adapter.notify(P, f"k{i}", f"notice-{i}")

    # Refresh k0 so k1..k10 become the oldest entries when 10 new keys arrive.
    adapter.notify(P, "k0", "notice-0-fresh")
    for i in range(1024, 1034):
        adapter.notify(P, f"k{i}", f"notice-{i}")

    assert [n["text"] for n in adapter.list_notices(P, "k0")] == [
        "notice-0",
        "notice-0-fresh",
    ]
    for i in range(1, 11):
        assert adapter.list_notices(P, f"k{i}") == []

    retained = [i for i in range(1034) if adapter.list_notices(P, f"k{i}")]
    assert len(retained) == 1024
    assert retained == [0, *range(11, 1034)]
