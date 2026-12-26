"""HTTP, SSE, and attachment behavior tests for `WebAdapter` and `WebServer`."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import Any

import pytest
from support.chat import last_prompt_id, wait_until

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat._web_adapter import Subscriber
from agentkit.chat.web import WebAdapter, WebServer

P = "proj"


class Env:
    def __init__(self, tmp_path: Path, **server_kw: Any) -> None:
        self.adapter = WebAdapter(tmp_path, max_file_bytes=16)
        self.runtime = MockRuntime(on_turn=self._on_turn)
        self.core = Core(data_dir=tmp_path, adapter=self.adapter)
        self.router = Router(self.core, runtime=self.runtime, data_dir=tmp_path)
        self.server = WebServer(self.router, self.adapter, **server_kw)
        self.replies: list[str] = []
        self.turn_error: BaseException | None = None

    def _on_turn(self, session_id: str, text: str, env: Mapping[str, str]) -> None:
        if self.turn_error is not None:
            raise self.turn_error
        session = self.router.session(session_id)
        assert session is not None
        for reply in self.replies:
            session.post(reply, after=last_prompt_id(text))

    def conn(self) -> http.client.HTTPConnection:
        host, port = self.server.address
        return http.client.HTTPConnection(host, port, timeout=5)

    def call(
        self,
        method: str,
        path: str,
        body: object = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, Any, http.client.HTTPResponse]:
        conn = self.conn()
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        is_json = resp.getheader("Content-Type", "").startswith("application/json")
        return resp.status, json.loads(raw) if is_json else raw, resp

    def close(self) -> None:
        self.server.close()
        self.router.close()
        self.core.close()


@pytest.fixture
def env(tmp_path: Path) -> Generator[Env]:
    e = Env(tmp_path)
    yield e
    e.close()


def _events(resp: http.client.HTTPResponse) -> Generator[tuple[str, Any]]:
    event = ""
    while line := resp.readline():
        text = line.decode().rstrip("\n")
        if text.startswith(":"):
            yield "comment", text
        elif text.startswith("event: "):
            event = text[7:]
        elif text.startswith("data: "):
            yield event, json.loads(text[6:])


def _open_stream(e: Env, key: str) -> tuple[http.client.HTTPResponse, Any]:
    conn = e.conn()
    conn.request("GET", f"/v1/projects/{P}/threads/{key}/events")
    resp = conn.getresponse()
    assert resp.status == 200
    assert resp.getheader("Content-Type") == "text/event-stream; charset=utf-8"
    assert resp.getheader("Cache-Control") == "no-cache"
    assert resp.getheader("X-Accel-Buffering") == "no"
    return resp, _events(resp)


def test_health_and_bearer_auth(tmp_path: Path) -> None:
    e = Env(tmp_path, token="s3cret")
    try:
        assert e.call("GET", "/v1/health")[:2] == (200, {"ok": True})
        status, body, resp = e.call("GET", f"/v1/projects/{P}/threads")
        assert (status, body) == (401, {"error": "unauthorized"})
        assert resp.getheader("WWW-Authenticate") == "Bearer"
        for bad in ("Bearer nope", "Basic s3cret", "s3cret"):
            hdr = {"Authorization": bad}
            assert e.call("GET", f"/v1/projects/{P}/threads", headers=hdr)[0] == 401
        ok = {"Authorization": "Bearer s3cret"}
        assert e.call("GET", f"/v1/projects/{P}/threads", headers=ok)[:2] == (
            200,
            {"threads": []},
        )
        assert e.call("GET", "/nope")[0] == 404
    finally:
        e.close()


def test_untokened_server_rejects_foreign_host_and_origin(env: Env) -> None:
    path = f"/v1/projects/{P}/threads"
    port = env.server.address[1]
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", "LOCALHOST", "[::1]"):
        assert env.call("GET", path, headers={"Host": host})[0] == 200
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1:1", "a@localhost"):
        status, body, _ = env.call("GET", path, headers={"Host": host})
        assert (status, body) == (403, {"error": "forbidden host or origin"})
    assert env.call("GET", "/v1/health", headers={"Host": "evil.example"})[0] == 403
    for origin in ("http://evil.example", f"http://evil.example:{port}", "null"):
        hdr = {"Origin": origin}
        assert env.call("POST", path, {"key": "k"}, headers=hdr)[0] == 403
    ok = {"Origin": f"http://localhost:{port}"}
    assert env.call("POST", path, {"key": "k"}, headers=ok)[0] == 200
    assert env.core.list_threads(P) == []


def test_notice_reaches_sse_and_messages_but_not_log(env: Env) -> None:
    env.router.bind_thread(P, "k1", "s1")
    env.core.post(P, "k1", "before")
    resp, events = _open_stream(env, "k1")
    assert next(events) == ("ready", {"busy": False})
    session = env.router.session("s1")
    assert session is not None
    session.notify("This turn failed")
    assert next(events) == ("sync", {"project": P, "key": "k1"})
    resp.close()
    path = f"/v1/projects/{P}/threads/k1/messages"
    messages = env.call("GET", path)[1]["messages"]
    assert [(m["role"], m["text"]) for m in messages] == [
        ("agent", "before"),
        ("system", "This turn failed"),
    ]
    notice = messages[1]
    assert notice["id"].startswith("notice-")
    assert (notice["reply_to"], notice["files"]) == ("", [])
    assert [m["text"] for m in env.call("GET", f"{path}?limit=1")[1]["messages"]] == [
        "This turn failed"
    ]
    assert [m.text for m in env.core.list_messages(P, "k1")] == ["before"]
    for i in range(25):
        env.adapter.notify(P, "k1", f"n{i}")
    notices = env.adapter.list_notices(P, "k1")
    assert [n["text"] for n in notices] == [f"n{i}" for i in range(5, 25)]


def test_create_bind_list_and_conflicts(env: Env) -> None:
    path = f"/v1/projects/{P}/threads"
    status, body, _ = env.call("POST", path, {"key": "k1", "session_id": "s1"})
    assert (status, body) == (
        200,
        {"key": "k1", "title": "k1", "status": "open", "busy": False},
    )
    body = env.call("POST", path, {"key": "k1", "session_id": "s1", "title": "T"})[1]
    assert body["title"] == "T"
    assert env.call("POST", path, {"key": "k2", "session_id": "s1"})[0] == 409
    assert env.call("POST", path, {"key": "k1", "session_id": "s2"})[0] == 409
    virtual = env.call("POST", path, {"key": "k3", "title": "Later"})[1]
    assert virtual == {"key": "k3", "title": "Later", "status": "open", "busy": False}
    assert env.call("POST", path, {"key": "k1", "title": "Renamed"})[1]["title"] == (
        "Renamed"
    )
    env.adapter.set_busy(P, "k1", True)
    assert env.call("GET", path)[1] == {
        "threads": [{"key": "k1", "title": "Renamed", "status": "open", "busy": True}]
    }
    for bad in ({"key": ""}, {"key": "../x"}, {}, {"key": "k", "session_id": 5}):
        assert env.call("POST", path, bad)[0] == 400


def test_messages_get_post_and_limit(env: Env) -> None:
    path = f"/v1/projects/{P}/threads/k1/messages"
    assert env.call("GET", path)[:2] == (
        200,
        {
            "thread": {"key": "k1", "title": "k1", "status": "open", "busy": False},
            "messages": [],
        },
    )
    env.replies = ["hi back"]
    status, body, _ = env.call(
        "POST", path, {"text": "hello", "title": " My  chat ", "session_id": "t3-1"}
    )
    assert status == 200
    assert body["thread"] == {
        "key": "k1",
        "title": "My chat",
        "status": "open",
        "busy": False,
    }
    assert [(m["role"], m["text"]) for m in body["messages"]] == [
        ("user", "hello"),
        ("agent", "hi back"),
    ]
    assert set(body["messages"][0]) == {"id", "role", "text", "ts", "reply_to", "files"}
    assert env.runtime.started == []
    assert env.runtime.calls[0][:2] == ("t3-1", f"[{body['messages'][0]['id']}] hello")
    last = env.call("GET", path + "?limit=1")[1]["messages"]
    assert [m["text"] for m in last] == ["hi back"]
    for query in ("0", "-1", "x", "1&limit=2"):
        assert env.call("GET", f"{path}?limit={query}")[0] == 400
    assert env.call("POST", path, {"text": "  "})[0] == 400
    assert env.call("POST", path, {"text": 3})[0] == 400
    assert env.call("POST", path, b"[1]")[0] == 400
    assert env.call("POST", path, b"{bad")[0] == 400
    plain = {"Content-Type": "text/plain"}
    assert env.call("POST", path, {"text": "x"}, headers=plain)[0] == 415
    conn = env.conn()
    conn.putrequest("POST", path)
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(1024 * 1024 + 1))
    conn.endheaders()
    assert conn.getresponse().status == 413
    conn.close()
    conflict = {"text": "x", "session_id": "other"}
    assert env.call("POST", path, conflict)[0] == 409
    assert env.call("DELETE", path)[0] == 501
    assert env.call("PATCH", path, {})[0] == 405


def test_runtime_failure_maps_to_502(env: Env) -> None:
    env.turn_error = RuntimeError("T3 down")
    status, body, _ = env.call(
        "POST", f"/v1/projects/{P}/threads/k1/messages", {"text": "hi"}
    )
    assert status == 502 and "T3 down" in body["error"]
    assert env.core.list_messages(P, "k1")[0].text == "hi"


def test_patch_title_and_status(env: Env) -> None:
    path = f"/v1/projects/{P}/threads/k1"
    assert env.call("PATCH", path, {"status": "done"})[0] == 404
    env.router.bind_thread(P, "k1", "s1")
    body = env.call("PATCH", path, {"title": "New", "status": "done"})[1]
    assert body == {"key": "k1", "title": "New", "status": "done", "busy": False}
    assert env.call("PATCH", path, {"status": "open"})[1]["status"] == "open"
    assert env.call("PATCH", path, {})[1]["title"] == "New"
    assert env.call("PATCH", path, {"status": "closed"})[0] == 400
    assert env.call("PATCH", path, {"title": ""})[0] == 400


def _next_non_keepalive(events: Generator[tuple[str, Any]]) -> tuple[str, Any]:
    for item in events:
        if item != ("comment", ": keepalive"):
            return item
    raise AssertionError("SSE stream closed before expected event")


def test_sse_ready_busy_sync_keepalive_and_close(tmp_path: Path) -> None:
    e = Env(tmp_path, keepalive_seconds=0.2)
    try:
        e.router.bind_thread(P, "k1", "s1")
        e.adapter.set_busy(P, "k1", True)
        resp, events = _open_stream(e, "k1")
        assert next(events) == ("ready", {"busy": True})
        e.adapter.set_busy(P, "k1", False)
        assert _next_non_keepalive(events) == ("busy", {"busy": False})
        assert next(events) == ("comment", ": keepalive")
        e.replies = ["ok"]
        e.call("POST", f"/v1/projects/{P}/threads/k1/messages", {"text": "go"})
        assert _next_non_keepalive(events) == ("sync", {"project": P, "key": "k1"})
        other, other_events = _open_stream(e, "k2")
        assert next(other_events) == ("ready", {"busy": False})
        done = threading.Event()

        def drain() -> None:
            for _ in events:
                pass
            done.set()

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        e.server.close()
        assert done.wait(10)
        assert [ev for ev in other_events if ev != ("comment", ": keepalive")] == []
        resp.close()
        other.close()
    finally:
        e.close()


def test_sse_client_disconnect_unsubscribes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_sub = env.adapter.subscribe
    real_unsub = env.adapter.unsubscribe
    subscribed: list[Subscriber] = []
    unsubscribed: list[Subscriber] = []
    unsub_lock = threading.Lock()
    push_calls = 0

    def track_sub(project: str, key: str) -> Subscriber:
        sub = real_sub(project, key)
        real_push = sub.push

        def track_push(event: Any) -> bool:
            nonlocal push_calls
            push_calls += 1
            return real_push(event)

        monkeypatch.setattr(sub, "push", track_push)
        subscribed.append(sub)
        return sub

    def track_unsub(sub: Subscriber) -> None:
        real_unsub(sub)
        with unsub_lock:
            unsubscribed.append(sub)

    monkeypatch.setattr(env.adapter, "subscribe", track_sub)
    monkeypatch.setattr(env.adapter, "unsubscribe", track_unsub)
    resp, events = _open_stream(env, "k1")
    assert next(events)[0] == "ready"
    assert len(subscribed) == 1
    resp.close()

    def detached() -> bool:
        with unsub_lock:
            if subscribed[0] in unsubscribed:
                return True
        env.adapter.on_change(P, "k1")
        with unsub_lock:
            return subscribed[0] in unsubscribed

    wait_until(detached, timeout=2.5, interval=0.05)
    with unsub_lock:
        assert set(unsubscribed) == set(subscribed)
    assert subscribed[0].closed
    before = push_calls
    env.adapter.on_change(P, "k1")
    assert push_calls == before


def test_files_stored_and_served_safely(env: Env, tmp_path: Path) -> None:
    env.router.bind_thread(P, "k1", "s1")
    src = tmp_path / "src"
    src.mkdir()
    (src / "pic.png").write_bytes(b"\x89PNG")
    (src / "page.html").write_bytes(b"<script>")
    msg_id = env.core.post(
        P, "k1", "see", files=[str(src / "pic.png"), str(src / "page.html")]
    )
    assert env.core.list_messages(P, "k1")[-1].files == ("pic.png", "page.html")
    assert msg_id
    page = env.call("GET", f"/v1/projects/{P}/threads/k1/messages")[1]
    pic, html = page["messages"][-1]["files"]
    assert pic.endswith("-0-pic.png") and html.endswith("-1-page.html")
    base = f"/v1/projects/{P}/threads/k1/files"
    status, raw, resp = env.call("GET", f"{base}/{pic}")
    assert (status, raw) == (200, b"\x89PNG")
    assert resp.getheader("Content-Type") == "image/png"
    assert resp.getheader("Content-Disposition") == f"inline; filename*=UTF-8''{pic}"
    assert resp.getheader("X-Content-Type-Options") == "nosniff"
    status, raw, resp = env.call("GET", f"{base}/{html}")
    assert (status, raw) == (200, b"<script>")
    assert resp.getheader("Content-Disposition", "").startswith("attachment;")
    assert resp.getheader("X-Content-Type-Options") == "nosniff"
    assert env.call("GET", f"{base}/missing.png")[0] == 404
    assert env.call("GET", f"{base}/pic.png")[0] == 404
    assert env.call("GET", f"/v1/projects/{P}/threads/k2/files/{pic}")[0] == 404
    for bad in ("..%2Fthreads", "%2e%2e", "a%00b", "%ff"):
        assert env.call("GET", f"{base}/{bad}")[0] == 400
    assert env.call("GET", "/v1/projects/%2e%2e/threads/k1/files/pic.png")[0] == 400
    stored = env.adapter.attachment_dir(P, "k1")
    assert stored.parent == tmp_path / P / "attachments"
    assert sorted(p.name for p in stored.iterdir()) == sorted([pic, html])
    assert env.adapter.resolve_file(P, "k1", "../k1") is None
    (stored / "link.png").symlink_to(src / "pic.png")
    assert env.call("GET", f"{base}/link.png")[0] == 404


def test_same_name_attachments_stay_immutable(tmp_path: Path) -> None:
    src = tmp_path / "plot.png"
    e = Env(tmp_path)
    try:
        e.router.bind_thread(P, "k1", "s1")
        src.write_bytes(b"one")
        e.core.post(P, "k1", "first", files=[str(src)])
        src.write_bytes(b"two")
        other = tmp_path / "other.png"
        other.write_bytes(b"three")
        with src.open("rb") as a, other.open("rb") as b:
            e.core.post(P, "k1", "both", files=[("plot.png", a), ("plot.png", b)])
        assert [m.files for m in e.core.list_messages(P, "k1")] == [
            ("plot.png",),
            ("plot.png", "plot.png"),
        ]
    finally:
        e.close()
    e = Env(tmp_path)  # Stored names come from the JSONL ext_id after a restart.
    try:
        page = e.call("GET", f"/v1/projects/{P}/threads/k1/messages")[1]
        names = [name for msg in page["messages"] for name in msg["files"]]
        assert len(set(names)) == 3
        assert all(name.endswith("-plot.png") for name in names)
        base = f"/v1/projects/{P}/threads/k1/files"
        for name, data in zip(names, (b"one", b"two", b"three"), strict=True):
            assert e.call("GET", f"{base}/{name}")[:2] == (200, data)
    finally:
        e.close()


def test_rename_keeps_the_key_and_the_attachments(env: Env, tmp_path: Path) -> None:
    env.router.bind_thread(P, "k1", "s1", title="Original")
    src = tmp_path / "pic.png"
    src.write_bytes(b"\x89PNG-keep")
    env.core.post(P, "k1", "see attached", files=[str(src)])
    threads = f"/v1/projects/{P}/threads"
    for method, path, body in (
        ("PATCH", f"{threads}/k1", {"title": "Renamed"}),
        ("POST", threads, {"key": "k1", "title": "Renamed"}),
    ):
        env.core.on_rename(P, "k1", "k1", new_title="Before")
        status, thread, _ = env.call(method, path, body)
        assert (status, thread["key"], thread["title"]) == (200, "k1", "Renamed")
        page = env.call("GET", f"{threads}/k1/messages")[1]
        [stored] = page["messages"][-1]["files"]
        got = env.call("GET", f"{threads}/k1/files/{stored}")
        assert got[:2] == (200, b"\x89PNG-keep")


def test_single_thread_views_avoid_list_threads_scan(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.router.bind_thread(P, "k1", "s1", title="First")
    env.router.bind_thread(P, "k2", "s2", title="Second")

    def forbid_list_threads(*_: object, **__: object) -> list[Any]:
        raise AssertionError("single-thread endpoint must not scan list_threads")

    monkeypatch.setattr(env.core, "list_threads", forbid_list_threads)
    threads = f"/v1/projects/{P}/threads"

    status, page, _ = env.call("GET", f"{threads}/k1/messages")
    assert (status, page["thread"]) == (
        200,
        {"key": "k1", "title": "First", "status": "open", "busy": False},
    )
    status, virtual_page, _ = env.call("GET", f"{threads}/missing/messages")
    assert (status, virtual_page["thread"]) == (
        200,
        {"key": "missing", "title": "missing", "status": "open", "busy": False},
    )
    status, renamed, _ = env.call("POST", threads, {"key": "k1", "title": "Updated"})
    assert (status, renamed) == (
        200,
        {"key": "k1", "title": "Updated", "status": "open", "busy": False},
    )
    status, patched, _ = env.call("PATCH", f"{threads}/k1", {"status": "done"})
    assert (status, patched) == (
        200,
        {"key": "k1", "title": "Updated", "status": "done", "busy": False},
    )
    assert env.call("PATCH", f"{threads}/missing", {"status": "done"})[0] == 404
    env.replies = ["pong"]
    status, posted, _ = env.call("POST", f"{threads}/k2/messages", {"text": "ping"})
    assert (status, posted["thread"]) == (
        200,
        {"key": "k2", "title": "Second", "status": "open", "busy": False},
    )
