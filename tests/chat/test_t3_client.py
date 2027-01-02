"""Tests for T3 HTTP ticket, WebSocket RPC transport, retries, and WS 1009 handling."""

from __future__ import annotations

import json
import logging
import time
import traceback
from typing import Any

import pytest
from support.cli import run_python
from support.t3_server import (
    DISPATCH_TAG,
    PROJECTION_TAG,
    TICKET_PATH,
    FakeT3,
    make_t3_runtime,
)

import agentkit.chat._t3_client as t3_client_mod
from agentkit.chat import SessionInvalidError


def _inject(fake: FakeT3, failures: tuple[str, ...]) -> None:
    for failure in failures:
        if failure == "ticket-503":
            fake.ticket_statuses.append(503)
        elif failure == "ws-drop":
            fake.ws_rejects.append(0)
        elif failure == "ws-503":
            fake.ws_rejects.append(503)
        else:
            tag = {"drop-projection": PROJECTION_TAG, "drop-dispatch": DISPATCH_TAG}[
                failure
            ]
            fake.actions.setdefault(tag, []).append("drop")


@pytest.mark.parametrize(
    "error",
    [
        {"_tag": "EnvironmentAuthorizationError", "message": "Not allowed"},
        {
            "_tag": "OrchestrationV2GetThreadProjectionError",
            "threadId": "t-1",
            "message": "Failed to load orchestration V2 thread t-1",
            "cause": {"name": "SqlError", "message": "database is locked"},
        },
    ],
    ids=["auth", "io"],
)
def test_rpc_failures_without_not_found_cause_are_not_session_invalid(
    fake: FakeT3, error: dict[str, Any]
) -> None:
    runtime = make_t3_runtime(fake)
    thread_id = runtime.start("SYS")
    fake.failures[PROJECTION_TAG] = [error]

    with pytest.raises(RuntimeError) as excinfo:
        runtime.turn(thread_id, "hi", {})
    assert type(excinfo.value) is RuntimeError
    runtime.turn(thread_id, "hi", {})

    assert [item["text"] for item in fake.commands("message.dispatch")] == ["SYS\n\nhi"]


@pytest.mark.parametrize("token", ["wrong", ""])
def test_ticket_auth_failure_is_runtime_error(fake: FakeT3, token: str) -> None:
    with pytest.raises(RuntimeError, match="HTTP 401") as excinfo:
        make_t3_runtime(fake, token=token).start("SYS")

    assert type(excinfo.value) is RuntimeError
    expected_auth = f"Bearer {token}" if token else None
    assert fake.http_requests == [(TICKET_PATH, expected_auth)]
    assert fake.ws_paths == []


def test_oversized_ticket_response_is_runtime_error(fake: FakeT3) -> None:
    fake.ticket = "x" * (64 * 1024)

    with pytest.raises(RuntimeError, match="too large") as excinfo:
        make_t3_runtime(fake).start("SYS")

    assert type(excinfo.value) is RuntimeError
    assert fake.ws_paths == []


def test_ticket_redirect_is_refused_without_forwarding_token(fake: FakeT3) -> None:
    target = FakeT3()
    try:
        fake.redirect_to = target.base_url
        with pytest.raises(RuntimeError, match="HTTP 302") as excinfo:
            make_t3_runtime(fake).start("SYS")
        assert type(excinfo.value) is RuntimeError
        assert fake.http_requests == [(TICKET_PATH, "Bearer secret")]
        assert target.http_requests == []
    finally:
        target.close()


def test_unanswered_rpc_times_out_as_runtime_error(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake, timeout=0.5)
    thread_id = runtime.start("")
    fake.hang = True

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out") as excinfo:
        runtime.turn(thread_id, "hi", {})

    assert not isinstance(excinfo.value, SessionInvalidError)
    assert time.monotonic() - started < 4.0
    assert [tag for tag, _ in fake.requests] == [DISPATCH_TAG, PROJECTION_TAG]


@pytest.mark.parametrize(
    "failures",
    [
        ("ticket-503",),
        ("ws-drop",),
        ("ws-503",),
        ("drop-projection",),
        ("drop-dispatch",),
        ("ticket-503", "drop-dispatch"),
        ("ws-drop", "drop-projection"),
    ],
)
def test_turn_retries_transient_failures_with_same_ids(
    fake: FakeT3, failures: tuple[str, ...]
) -> None:
    runtime = make_t3_runtime(fake)
    thread_id = runtime.start("SYS")
    _inject(fake, failures)

    runtime.turn(thread_id, "hi", {})

    dispatches = fake.commands("message.dispatch")
    expected = 1 + sum(failure == "drop-dispatch" for failure in failures)
    assert len(dispatches) == expected
    assert len({item["commandId"] for item in dispatches}) == 1
    assert len({item["messageId"] for item in dispatches}) == 1
    assert fake.messages[thread_id] == [
        {"id": dispatches[0]["messageId"], "text": "SYS\n\nhi"}
    ]
    assert len(fake.http_requests) == 2 + len(failures)
    runtime.turn(thread_id, "next", {})
    assert fake.messages[thread_id][-1]["text"] == "next"


def test_start_retries_transient_failures_with_same_ids(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake)
    _inject(fake, ("ticket-503", "ws-drop", "drop-dispatch"))

    thread_id = runtime.start("SYS")

    creates = fake.commands("thread.create")
    assert len(creates) == 2
    assert creates[0] == creates[1]
    assert creates[0]["threadId"] == thread_id
    assert list(fake.threads) == [thread_id]
    assert len(fake.http_requests) == 4
    runtime.turn(thread_id, "hi", {})
    assert fake.messages[thread_id][0]["text"] == "SYS\n\nhi"


@pytest.mark.parametrize(
    "failure", ["deleted", "http-401", "http-403", "ws-401", "ws-403", "failure"]
)
def test_turn_does_not_retry_permanent_failures(fake: FakeT3, failure: str) -> None:
    runtime = make_t3_runtime(fake)
    thread_id = runtime.start("SYS")
    if failure == "deleted":
        fake.threads[thread_id]["deletedAt"] = "2026-11-29T00:00:00.000Z"
    elif failure == "failure":
        fake.failures[PROJECTION_TAG] = [{"_tag": "SqlError", "message": "locked"}]
    elif failure.startswith("ws-"):
        fake.ws_rejects.append(int(failure.removeprefix("ws-")))
    else:
        fake.ticket_statuses.append(int(failure.removeprefix("http-")))

    expected = SessionInvalidError if failure == "deleted" else RuntimeError
    with pytest.raises(expected) as excinfo:
        runtime.turn(thread_id, "hi", {})

    assert len(fake.http_requests) == 2
    assert fake.commands("message.dispatch") == []
    if failure.startswith("ws-"):
        assert type(excinfo.value) is RuntimeError
        assert str(excinfo.value) == (
            f"T3 websocket connection failed: HTTP {failure.removeprefix('ws-')}"
        )
        assert fake.ws_rejects == []


def test_ws_503_is_retried_without_logging_response(
    fake: FakeT3, caplog: pytest.LogCaptureFixture
) -> None:
    runtime = make_t3_runtime(fake, retry_delays=(0.0,))
    thread_id = runtime.start("SYS")
    _inject(fake, ("ws-503",))

    with caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"):
        runtime.turn(thread_id, "hi", {})

    assert fake.messages[thread_id][0]["text"] == "SYS\n\nhi"
    assert "T3 websocket connection failed: HTTP 503" in caplog.text
    _inject(fake, ("ws-503", "ws-503"))
    with pytest.raises(RuntimeError) as excinfo:
        runtime.turn(thread_id, "next", {})

    assert str(excinfo.value) == "T3 websocket connection failed: HTTP 503"
    for text in (caplog.text, str(excinfo.value)):
        assert "SECRET" not in text


@pytest.mark.parametrize("method", ["start", "turn"])
def test_retries_stop_when_timeout_cannot_cover_next_delay(
    fake: FakeT3, method: str
) -> None:
    runtime = make_t3_runtime(fake, timeout=1.0, retry_delays=(5.0, 5.0))
    thread_id = runtime.start("SYS") if method == "turn" else ""
    _inject(fake, ("ticket-503",))
    requests_before = len(fake.http_requests)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="HTTP 503"):
        if method == "turn":
            runtime.turn(thread_id, "hi", {})
        else:
            runtime.start("SYS")

    assert time.monotonic() - started < 1.0
    assert len(fake.http_requests) == requests_before + 1


def test_turn_does_not_retry_defect(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake)
    thread_id = runtime.start("SYS")
    fake.actions[PROJECTION_TAG] = ["defect"]

    with pytest.raises(RuntimeError, match="boom"):
        runtime.turn(thread_id, "hi", {})

    assert [tag for tag, _ in fake.requests] == [DISPATCH_TAG, PROJECTION_TAG]


def test_exhausted_retries_raise_and_keep_pending_prompt(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake, retry_delays=(0.0, 0.0))
    thread_id = runtime.start("SYS")
    fake.actions[PROJECTION_TAG] = ["drop"] * 3

    with pytest.raises(RuntimeError) as excinfo:
        runtime.turn(thread_id, "hi", {})

    assert not isinstance(excinfo.value, SessionInvalidError)
    assert [tag for tag, _ in fake.requests] == [DISPATCH_TAG] + [PROJECTION_TAG] * 3
    runtime.turn(thread_id, "hi", {})
    assert [item["text"] for item in fake.commands("message.dispatch")] == ["SYS\n\nhi"]


@pytest.mark.parametrize("mode", ["rpc-peer-1009", "rpc-client-1009", "connect-1009"])
def test_runtime_ws_1009_fails_fast_without_retry_or_reason_leak(
    fake: FakeT3,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    import websockets.sync.client as ws_client
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    runtime = make_t3_runtime(fake, retry_delays=(0.0, 0.0, 0.0))
    thread_id = runtime.start("SYS")
    if mode == "rpc-peer-1009":
        fake.actions[PROJECTION_TAG] = ["close-1009"]
    elif mode == "rpc-client-1009":
        monkeypatch.setattr(t3_client_mod, "_WS_MAX_BYTES", 1024)
        fake.messages[thread_id] = [{"id": "m-1", "text": "x" * 2048}]
    else:

        def fail_connect(*_args: object, **_kwargs: object) -> Any:
            raise ConnectionClosedError(Close(1009, "REASON-SECRET"), None)

        monkeypatch.setattr(ws_client, "connect", fail_connect)

    with (
        caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"),
        pytest.raises(RuntimeError, match="1009") as excinfo,
    ):
        runtime.turn(thread_id, "hi", {})

    assert not isinstance(excinfo.value, SessionInvalidError)
    assert excinfo.value.__cause__ is None
    assert len(fake.http_requests) == 2
    assert "REASON-SECRET" not in "".join(traceback.format_exception(excinfo.value))
    own_logs = "\n".join(
        r.message for r in caplog.records if r.name == "agentkit.chat.t3code"
    )
    assert "REASON-SECRET" not in own_logs


def test_core_import_stays_free_of_t3_and_websockets() -> None:
    code = (
        "import sys, agentkit.chat\n"
        "print(sorted(m for m in ('websockets', 'agentkit.chat.t3code') if m in sys.modules))\n"
        "import agentkit.chat.t3code\n"
        "print('websockets' in sys.modules)\n"
    )
    assert run_python(code) == "[]\nFalse\n"


@pytest.mark.parametrize(
    "bad_token", ["secret-val\nnext", "secret-val\r\nX-Inject: 1", "secret-val\x00"]
)
def test_t3_client_rejects_control_chars_in_token_without_leaking(
    bad_token: str,
) -> None:
    with pytest.raises(ValueError, match="control characters") as excinfo:
        t3_client_mod.T3Client(base_url="http://127.0.0.1:8787", token=bad_token)
    assert "secret-val" not in str(excinfo.value)


@pytest.mark.parametrize("stage", ["rpc", "upload", "retry"])
def test_t3_client_close_aborts_in_flight_calls_and_rejects_new_ones(
    fake: FakeT3, tmp_path: Any, stage: str
) -> None:
    import threading

    runtime = make_t3_runtime(
        fake,
        timeout=10.0,
        retry_delays=(5.0,) if stage == "retry" else (0.0,),
    )
    thread_id = runtime.start("")
    if stage == "rpc":
        fake.hang = True
    elif stage == "upload":
        fake.upload_delay = 5.0
    else:
        fake.ticket_statuses.append(503)

    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFFdata")
    with fake.cond:
        reqs_before = len(fake.requests)
        http_before = len(fake.http_requests)
        uploads_before = fake.upload_requests

    reached = threading.Event()

    def close_once_in_flight() -> None:
        with fake.cond:
            if stage == "rpc":
                ok = fake.cond.wait_for(
                    lambda: len(fake.requests) > reqs_before, timeout=5.0
                )
            elif stage == "upload":
                ok = fake.cond.wait_for(
                    lambda: fake.upload_requests > uploads_before, timeout=5.0
                )
            else:
                ok = fake.cond.wait_for(
                    lambda: len(fake.http_requests) > http_before, timeout=5.0
                )
        if ok:
            reached.set()
            if stage != "upload":
                time.sleep(0.05)
            runtime.close()

    closer = threading.Thread(target=close_once_in_flight, daemon=True)
    closer.start()
    started = time.monotonic()
    try:
        with clip.open("rb") as fp, pytest.raises(RuntimeError, match="closed"):
            if stage == "upload":
                runtime.client.upload(("clip.wav", fp))
            else:
                runtime.turn(thread_id, "hi", {})
    finally:
        closer.join(timeout=2.0)
        runtime.close()
    assert reached.is_set()
    assert time.monotonic() - started < 2.0
    assert runtime.client.closed
    with pytest.raises(RuntimeError, match="closed"):
        runtime.turn(thread_id, "after close", {})


@pytest.mark.parametrize("kind", ["Defect", "ClientProtocolError"])
def test_stream_omits_sensitive_defect_payload(kind: str) -> None:
    class FakeWs:
        def __init__(self) -> None:
            self.sent: list[str] = []

        def send(self, data: str) -> None:
            self.sent.append(data)

        def recv(self, timeout: float | None = None) -> str:
            return json.dumps({"_tag": kind, "defect": "SENSITIVE-DIAGNOSTIC-PAYLOAD"})

    ws: Any = FakeWs()
    with pytest.raises(RuntimeError, match=f"T3 sample.stream failed: {kind}") as info:
        next(t3_client_mod.stream(ws, "sample.stream", {}, lambda: 1.0))
    assert "SENSITIVE-DIAGNOSTIC-PAYLOAD" not in str(info.value)


@pytest.mark.parametrize("mode", ["https_tls", "ws_upgrade", "wss_tls"])
def test_close_aborts_stalled_tls_and_websocket_handshakes(mode: str) -> None:
    import socket
    import threading

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    accepted = threading.Event()
    release = threading.Event()
    held: list[socket.socket] = []

    def accept_and_stall() -> None:
        try:
            conn, _ = listener.accept()
            held.append(conn)
            accepted.set()
            release.wait(10.0)
        except OSError:
            pass

    server_thread = threading.Thread(target=accept_and_stall, daemon=True)
    server_thread.start()
    scheme = "https" if mode == "https_tls" else "http"
    client = t3_client_mod.T3Client(
        base_url=f"{scheme}://127.0.0.1:{port}",
        timeout=10.0,
        retry_delays=(0.0,),
    )

    def close_when_accepted() -> None:
        if accepted.wait(5.0):
            time.sleep(0.05)
            client.close()

    closer = threading.Thread(target=close_when_accepted, daemon=True)
    closer.start()
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="closed"):
            if mode == "https_tls":
                client.fetch_ws_ticket(time.monotonic() + 10.0)
            else:
                ws_scheme = "wss" if mode == "wss_tls" else "ws"
                client._tracker.connect_ws(
                    f"{ws_scheme}://127.0.0.1:{port}/ws",
                    open_timeout=10.0,
                    close_timeout=1.0,
                    max_size=1024,
                    proxy=None,
                )
    finally:
        release.set()
        closer.join(timeout=2.0)
        for conn in held:
            conn.close()
        listener.close()
        server_thread.join(timeout=2.0)
        client.close()
    assert accepted.is_set()
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize("stage", ["proxy_connect", "proxy_wss_tls"])
def test_close_aborts_stalled_proxied_websocket_handshakes(stage: str) -> None:
    import socket
    import threading

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    accepted = threading.Event()
    release = threading.Event()
    held: list[socket.socket] = []

    def accept_and_stall() -> None:
        try:
            conn, _ = listener.accept()
            held.append(conn)
            if stage == "proxy_wss_tls":
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            accepted.set()
            release.wait(10.0)
        except OSError:
            pass

    server_thread = threading.Thread(target=accept_and_stall, daemon=True)
    server_thread.start()
    client = t3_client_mod.T3Client(
        base_url=f"http://127.0.0.1:{port}",
        timeout=10.0,
        retry_delays=(0.0,),
    )

    def close_when_accepted() -> None:
        if accepted.wait(5.0):
            time.sleep(0.05)
            client.close()

    closer = threading.Thread(target=close_when_accepted, daemon=True)
    closer.start()
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="closed"):
            client._tracker.connect_ws(
                "wss://example.invalid/ws",
                open_timeout=10.0,
                close_timeout=1.0,
                max_size=1024,
                proxy=f"http://127.0.0.1:{port}",
            )
    finally:
        release.set()
        closer.join(timeout=2.0)
        for conn in held:
            conn.close()
        listener.close()
        server_thread.join(timeout=2.0)
        client.close()
    assert accepted.is_set()
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize("trigger", ["close", "timeout"])
def test_stalled_dns_resolution_respects_close_and_deadline(
    monkeypatch: pytest.MonkeyPatch, trigger: str
) -> None:
    import socket
    import threading

    entered = threading.Event()
    release = threading.Event()
    real_getaddrinfo = socket.getaddrinfo

    def blocking_getaddrinfo(
        host: Any, port: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if host == "stalled.invalid":
            entered.set()
            release.wait(10.0)
            raise socket.gaierror("stalled lookup released")
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", blocking_getaddrinfo)
    client = t3_client_mod.T3Client(
        base_url="http://stalled.invalid:8787",
        timeout=0.2 if trigger == "timeout" else 10.0,
        retry_delays=(0.0,),
    )

    def close_once_resolving() -> None:
        if entered.wait(5.0):
            time.sleep(0.05)
            client.close()

    closer = (
        threading.Thread(target=close_once_resolving, daemon=True)
        if trigger == "close"
        else None
    )
    if closer is not None:
        closer.start()
    started = time.monotonic()
    try:
        if trigger == "close":
            with pytest.raises(RuntimeError, match="closed"):
                client._tracker.create_connection(("stalled.invalid", 8787), 10.0)
        else:
            with pytest.raises(TimeoutError):
                client._tracker.create_connection(("stalled.invalid", 8787), 0.2)
    finally:
        release.set()
        if closer is not None:
            closer.join(timeout=2.0)
        client.close()
    assert entered.is_set()
    assert time.monotonic() - started < 2.0
