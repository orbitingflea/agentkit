from __future__ import annotations

import json
import stat
import threading
import time
import urllib.parse
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

from agentkit._source_hash import parse_source_locator
from agentkit.agent import (
    SessionViewError,
    T3SessionCursor,
    T3SessionTarget,
    read_session_view,
    resolve_session_source_excerpt,
)
from agentkit.agent._proc import ProcOutcome


def _make_item(position: int, text: str) -> dict[str, Any]:
    return {
        "position": position,
        "itemId": f"item-{position}",
        "kind": "user",
        "text": text,
        "ts": "2026-12-20T04:00:00Z",
        "status": "completed",
        "finalized": True,
    }


@contextmanager
def _serve_session_view(
    *,
    items: list[dict[str, Any]],
    valid_tokens: set[str],
    redirect_to: str | None = None,
    final_error: str | None = None,
    delay: float = 0,
) -> Generator[tuple[str, list[dict[str, Any]]]]:
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            time.sleep(delay)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            auth = self.headers.get("Authorization")
            seen.append({"path": parsed.path, "query": qs, "auth": auth})
            if redirect_to is not None:
                self.send_response(302)
                self.send_header("Location", redirect_to)
                self.end_headers()
                return
            if not (auth and auth.startswith("Bearer ") and auth[7:] in valid_tokens):
                self._send_json(401, {"message": "Unauthorized"})
                return
            tid = qs.get("threadId", [""])[0]
            if tid == "missing-thr":
                self._send_json(
                    404, {"code": "thread_not_found", "message": "Thread not found"}
                )
                return
            if tid == "truncated-thr":
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"{")
                return
            if "afterPosition" in qs:
                after, lim = int(qs["afterPosition"][0]), int(qs["limit"][0])
                tail = [it for it in items if it["position"] > after]
                page, has_more = tail[:lim], len(tail) > lim
            elif "messages" in qs:
                m = int(qs["messages"][0])
                page, has_more = ([] if m == 0 else items[-m:]), False
            else:
                page, has_more = list(items), False
            self._send_json(
                200,
                {
                    "thread": {"threadId": tid},
                    "items": page,
                    "hasMore": has_more,
                    "error": None if has_more else final_error,
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _write_runtime(base_dir: Path, origin: str) -> None:
    ud = base_dir / "userdata"
    ud.mkdir(parents=True, exist_ok=True)
    (ud / "server-runtime.json").write_text(
        json.dumps({"origin": origin}), encoding="utf-8"
    )


def test_t3_http_caches_token_refreshes_on_401_and_handles_bounded_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    items = [_make_item(i, f"msg-{i}") for i in range(5)]
    valid_tokens = {"tok-1"}
    mint_calls: list[list[str]] = []
    next_tokens = iter(["tok-1", "tok-2"])

    def _fake_proc(cmd: list[str], **_kw: Any) -> ProcOutcome:
        mint_calls.append(list(cmd))
        tok = next(next_tokens)
        body = json.dumps(
            {"sessionId": f"s-{tok}", "token": tok, "expiresAt": "2099-01-01T00:00:00Z"}
        ).encode("utf-8")
        return ProcOutcome(0, body, b"", False, False)

    serve_t3(monkeypatch, _fake_proc)

    with _serve_session_view(items=items, valid_tokens=valid_tokens) as (origin, seen):
        base_dir = tmp_path / "t3-base"
        _write_runtime(base_dir, origin)
        target = T3SessionTarget(thread_id="thr-http", base_dir=str(base_dir))

        assert target.check() == "live"
        assert target.is_quiet((4,)) is True
        assert target.is_quiet((3,)) is False
        assert len(mint_calls) == 1
        assert "--scope" in mint_calls[0] and "orchestration:read" in mint_calls[0]

        cache_dir = tmp_path / "state" / "agentkit" / "t3-session-view"
        cache_files = list(cache_dir.glob("*.json"))
        assert len(cache_files) == 1
        assert stat.S_IMODE(cache_files[0].stat().st_mode) == 0o600

        view = read_session_view(
            thread_id="thr-http", base_dir=base_dir, view="activity", limit=2
        )
        assert [ev.text for ev in view.events] == ["msg-3", "msg-4"]
        assert len(mint_calls) == 1

        valid_tokens.clear()
        valid_tokens.add("tok-2")
        assert target.check() == "live"
        assert len(mint_calls) == 2

        missing = T3SessionTarget(thread_id="missing-thr", base_dir=str(base_dir))
        assert missing.check() == "unreadable"
        truncated = T3SessionTarget(thread_id="truncated-thr", base_dir=str(base_dir))
        assert truncated.check() == "unreadable"

        assert any(r["query"].get("limit") == ["1"] for r in seen)
        assert any(r["query"].get("messages") == ["2"] for r in seen)

        seen.clear()
        run_target = T3SessionTarget(
            thread_id="thr-http", base_dir=str(base_dir), run_id="run:thr/1"
        )
        assert run_target.check() == "live"
        assert run_target.is_quiet((4,)) is True
        tail = run_target.read_tail()
        assert [ev.text for ev in tail.events] == [f"msg-{i}" for i in range(5)]
        assert seen and all(r["query"].get("runId") == ["run:thr/1"] for r in seen)

        seen.clear()
        batch = run_target.read()
        assert batch is not None
        excerpt = batch.source_excerpt(1, 2)
        assert excerpt is not None
        loc = batch.source_locator(1, 2, excerpt)
        assert loc.startswith("t3:thr-http@run:thr/1#pos:0-1#sha:")
        ref = parse_source_locator(loc)
        assert ref.run_id == "run:thr/1"
        resolved = resolve_session_source_excerpt(ref, base_dir=base_dir)
        assert resolved.found and resolved.excerpt == excerpt
        assert seen and all(r["query"].get("runId") == ["run:thr/1"] for r in seen)


def test_t3_http_rejects_redirects_and_falls_back_on_non_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    cli_calls: list[list[str]] = []

    def _fake_cli(cmd: list[str], **_kw: Any) -> ProcOutcome:
        cli_calls.append(list(cmd))
        body = json.dumps(
            {"thread": {"threadId": "thr-fb"}, "items": [_make_item(0, "cli")]}
        ).encode("utf-8")
        return ProcOutcome(0, body, b"", False, False)

    serve_t3(monkeypatch, _fake_cli)
    for bad_origin in ("https://example.com:6070", "http://127.0.0.1:notaport"):
        bad_base = tmp_path / f"bad-{len(cli_calls)}"
        _write_runtime(bad_base, bad_origin)
        res = read_session_view(
            thread_id="thr-fb", base_dir=bad_base, view="trace", limit=2
        )
        assert [ev.text for ev in res.events] == ["cli"]
    assert len(cli_calls) == 2

    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(
            1, b'{"token":"secret-tok-xyz"}', b"", False, False
        ),
    )
    err_base = tmp_path / "err-base"
    _write_runtime(err_base, "http://127.0.0.1:9")
    with pytest.raises(SessionViewError, match="t3 auth exited 1") as exc_info:
        read_session_view(thread_id="thr-err", base_dir=err_base, view="trace", limit=2)
    assert "secret-tok-xyz" not in str(exc_info.value)

    tok_body = json.dumps(
        {"token": "tok-r", "expiresAt": "2099-01-01T00:00:00Z"}
    ).encode("utf-8")
    serve_t3(
        monkeypatch,
        lambda cmd, **_kw: (
            ProcOutcome(0, tok_body, b"", False, False)
            if cmd[1] == "auth"
            else _fake_cli(cmd)
        ),
    )
    with _serve_session_view(
        items=[], valid_tokens={"tok-r"}, redirect_to="http://127.0.0.1:1/leak"
    ) as (origin, _):
        redir_base = tmp_path / "redir-base"
        _write_runtime(redir_base, origin)
        with pytest.raises(SessionViewError, match="t3 HTTP 302"):
            read_session_view(
                thread_id="thr-redir", base_dir=redir_base, view="trace", limit=2
            )
        with pytest.raises(SessionViewError, match="t3 HTTP 302"):
            read_session_view(
                thread_id="thr-fb", base_dir=redir_base, view="trace", all_items=True
            )
        assert len(cli_calls) == 2


def test_long_t3_reads_use_bounded_http_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    token = json.dumps({"token": "test", "expiresAt": "2099-01-01T00:00:00Z"})
    serve_t3(
        monkeypatch,
        lambda cmd, **_kw: (
            ProcOutcome(0, token.encode(), b"", False, False)
            if cmd[1] == "auth"
            else pytest.fail("unexpected t3 thread show")
        ),
    )
    items = [_make_item(i * 2, str(i)) for i in range(205)]
    target = T3SessionTarget(thread_id="long", base_dir=str(tmp_path))
    with _serve_session_view(
        items=items, valid_tokens={"test"}, final_error="run failed"
    ) as (origin, seen):
        _write_runtime(tmp_path, origin)

        def pages() -> list[tuple[int, int]]:
            queries = [entry["query"] for entry in seen]
            seen.clear()
            return [(int(q["afterPosition"][0]), int(q["limit"][0])) for q in queries]

        full = target.read()
        assert full is not None
        assert [e.seq for e in full.events] == list(range(1, 410, 2))
        assert pages() == [(-1, 100), (198, 100), (398, 100)]
        excerpt = resolve_session_source_excerpt(
            parse_source_locator("t3:long#pos:0-104#sha:000000000000"),
            base_dir=tmp_path,
        )
        assert excerpt.found
        assert pages() == [(-1, 100)]
        cursor = T3SessionCursor(position=200)
        assert target.read(cursor=cursor, min_work=10**6) is None
        assert pages() == [(200, 100), (400, 100)]
        resumed = target.read(cursor=cursor)
        assert resumed is not None
        assert (resumed.events, resumed.end_cursor) == (full.events, full.end_cursor)
        assert resumed.through_seq == 201
        assert pages() == [(200, 100), (400, 100), (-1, 100), (198, 2)]
        tail = target.read_tail(max_items=120)
        assert [e.text for e in tail.events] == [str(i) for i in range(85, 205)]
        assert pages() == [(-1, 100), (198, 100), (398, 100)]
        partial = target.read_tail(max_items=120, work_limit=1)
        assert partial.has_more and partial.end_seq == 1
        assert pages() == [(-1, 100)]
        start, end = T3SessionCursor(position=0), T3SessionCursor(position=200)
        whole_batch = target.read(cursor=start)
        rest_batch = target.read(cursor=end)
        assert whole_batch is not None and rest_batch is not None
        whole = whole_batch.unread_work_tokens
        rest = rest_batch.unread_work_tokens
        seen.clear()
        partial = target.read_tail(cursor=start, work_limit=whole - rest)
        assert partial.has_more and partial.end_cursor == end
        assert pages() == [(0, 100)]
        view = read_session_view(
            thread_id="long", base_dir=tmp_path, view="trace", limit=101
        )
        assert view.error == "run failed"
        assert [e.text for e in view.events] == [str(i) for i in range(104, 205)]
        assert pages() == [(-1, 100), (198, 100), (398, 100)]
        for limit in (1, 2):
            view = read_session_view(
                thread_id="long", base_dir=tmp_path, view="trace", limit=limit
            )
            assert [e.text for e in view.events] == [
                str(i) for i in range(205 - limit, 205)
            ]
        seen.clear()

        items[-1]["parentItemId"] = "parent"
        messages = read_session_view(
            thread_id="long", base_dir=tmp_path, view="messages", limit=2
        )
        assert [e.text for e in messages.events] == ["202", "203"]
        assert pages() == [(-1, 100), (198, 100), (398, 100)]

        items[100]["finalized"] = False
        pending = target.read_tail(max_items=120)
        assert pending.has_pending and pending.end_seq == 199
        assert pages() == [(-1, 100), (198, 100)]
        cursor = T3SessionCursor(position=198)
        pending_read = target.read(cursor=cursor)
        assert pending_read is not None and pending_read.has_pending
        assert pages() == [(198, 100)]
        items[100]["finalized"] = True
        items[101]["position"] = items[100]["position"]
        with pytest.raises(SessionViewError, match="non-advancing"):
            read_session_view(thread_id="long", base_dir=tmp_path)
        assert pages() == [(-1, 100), (198, 100)]


def test_time_limit_is_for_one_request_and_not_for_the_whole_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    token = json.dumps({"token": "test", "expiresAt": "2099-01-01T00:00:00Z"})
    serve_t3(
        monkeypatch,
        lambda _cmd: ProcOutcome(0, token.encode(), b"", False, False),
    )
    items = [_make_item(i, str(i)) for i in range(205)]
    with _serve_session_view(items=items, valid_tokens={"test"}, delay=0.15) as (
        origin,
        seen,
    ):
        _write_runtime(tmp_path, origin)
        view = read_session_view(
            thread_id="slow",
            base_dir=tmp_path,
            view="trace",
            all_items=True,
            timeout_seconds=0.6,
        )
        assert len(view.events) == 205
        assert len(seen) == 3
        with pytest.raises(SessionViewError, match="timed out"):
            read_session_view(thread_id="slow", base_dir=tmp_path, timeout_seconds=0.05)
