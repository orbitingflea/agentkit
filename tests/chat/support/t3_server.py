"""In-process fake T3 Code WebSocket/HTTP server and shell stream helpers."""

from __future__ import annotations

import http.server
import json
import socket
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from websockets.sync.server import ServerConnection, serve

from agentkit.chat import Core, MockRuntime
from agentkit.chat.t3code import T3FailureWatcher, T3Runtime
from support.chat import RecordingAdapter, chat

TICKET_PATH = "/api/auth/websocket-ticket/rpc"
TURN_ENDPOINT_PATH = "/api/fork/voice/turn-endpoint"
TURN_ENDPOINT_PREPARE_PATH = "/api/fork/voice/turn-endpoint/prepare"
DISPATCH_TAG = "orchestration.dispatchCommand"
PROJECTION_TAG = "orchestration.getThreadProjection"
UPLOAD_URL_TAG = "attachments.createUploadUrl"
UPLOAD_PATH = "/api/attachments/upload/"
SHELL_TAG = "orchestration.subscribeShell"
CALL_TAG = "fork.spokenCall.subscribe"
CALL_REPORT_TAG = "fork.spokenCall.reportPlayback"
SHELL_BASE_PAYLOAD: dict[str, Any] = {
    "requestCompletionMarker": True,
    "omitIdleSubagents": True,
    "omitOlderSettled": True,
    "omitIdleSubagentParents": True,
}
SYNCED = {"kind": "synchronized"}
USAGE_NOTICE = (
    "This turn hit a usage limit. Send a message to retry once the limit resets."
)
AUTH_NOTICE = (
    "This turn failed due to an authentication or permission error. "
    "Check T3 Code and send a message to retry."
)
FAILED_NOTICE = "This turn failed. Send a message to retry."


def rpc_success(value: object) -> dict[str, Any]:
    return {"_tag": "Success", "value": value}


def rpc_failure(error: dict[str, Any]) -> dict[str, Any]:
    return {"_tag": "Failure", "cause": [{"_tag": "Fail", "error": error}]}


def rpc_not_found(thread_id: str) -> dict[str, Any]:
    return {
        "_tag": "OrchestrationV2GetThreadProjectionError",
        "threadId": thread_id,
        "message": f"Failed to load orchestration V2 thread {thread_id}",
        "cause": {
            "name": "ProjectionStoreThreadNotFoundError",
            "message": f"No orchestration projection exists for thread {thread_id}.",
        },
    }


class FakeT3:
    """One-port fake T3 server: POST goes to the ticket route, GET upgrades to RPC."""

    def __init__(self, *, token: str = "secret", ticket: str = "tkt/1+=") -> None:
        self.token = token
        self.ticket = ticket
        self.redirect_to: str | None = None
        self.hang = False
        self.ticket_statuses: list[int] = []
        self.upload_statuses: list[int] = []
        self.uploads: dict[str, bytes] = {}
        self.upload_requests = 0
        self.upload_delay = 0.0
        self.turn_endpoint_prepares = 0
        self.turn_endpoint_audios: list[bytes] = []
        self.turn_endpoint_results: list[bool] = []
        self.ws_rejects: list[int] = []
        self.actions: dict[str, list[str]] = {}
        self.receipts: dict[str, dict[str, Any]] = {}
        self.threads: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.failures: dict[str, list[dict[str, Any]]] = {}
        self.http_requests: list[tuple[str, str | None]] = []
        self.ws_paths: list[str] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.pongs: list[object] = []
        self.shell: tuple[ServerConnection, str] | None = None
        self.shell_payloads: list[dict[str, Any]] = []
        self.has_calls = False
        self.send_call_ready = True
        self.calls: dict[str, tuple[ServerConnection, str]] = {}
        self.on_dispatch: Callable[[dict[str, Any]], None] | None = None
        self.acks = 0
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self._stop = threading.Event()
        self._conns: set[ServerConnection] = set()
        self._sequence = 0
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(0.1)
        self.base_url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        self._ws = serve(self._ws_handler, sock=self._listener)
        self._http = http.server.HTTPServer(
            ("127.0.0.1", 0), self._http_handler_class(), bind_and_activate=False
        )
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._listener.close()
        self._accept_thread.join(timeout=2.0)
        assert not self._accept_thread.is_alive()
        with self.lock:
            conns = list(self._conns)
        for ws in conns:
            ws.close()
        self._http.server_close()

    def commands(self, command_type: str) -> list[dict[str, Any]]:
        with self.lock:
            return [
                payload
                for tag, payload in self.requests
                if tag == DISPATCH_TAG and payload["type"] == command_type
            ]

    def wait_for(self, predicate: Callable[[], bool]) -> None:
        with self.cond:
            assert self.cond.wait_for(predicate, timeout=5.0)

    def shell_send(self, *values: object, ping: bool = False, ack: bool = True) -> None:
        """Send one Chunk to the live shell subscriber and wait for its Ack."""
        with self.cond:
            assert self.shell is not None
            ws, request_id = self.shell
            acks = self.acks
        frames: list[dict[str, Any]] = [{"_tag": "Ping"}] if ping else []
        frames.append({"_tag": "Chunk", "requestId": request_id, "values": values})
        ws.send(json.dumps(frames, ensure_ascii=False))
        if ack:
            self.wait_for(lambda: self.acks > acks)

    def shell_drop(self, code: int = 1000, reason: str = "") -> None:
        with self.cond:
            assert self.shell is not None
            ws, _ = self.shell
            self.shell = None
        ws.close(code, reason)

    def call_send(self, thread_id: str, *events: dict[str, Any]) -> None:
        """Send events to the listener of a thread's voice call."""
        self.wait_for(lambda: thread_id in self.calls)
        ws, request_id = self.calls[thread_id]
        chunk = {"_tag": "Chunk", "requestId": request_id, "values": events}
        ws.send(json.dumps(chunk, ensure_ascii=False))

    def call_end(self, thread_id: str, *, drop: bool = False, reason: str = "") -> None:
        """End a thread's voice call, or lose its connection with `drop`."""
        with self.cond:
            ws, request_id = self.calls.pop(thread_id)
        if drop:
            ws.close(reason=reason)
            return
        exit_ = rpc_success(None)
        ws.send(json.dumps({"_tag": "Exit", "requestId": request_id, "exit": exit_}))

    def call_reports(self) -> list[dict[str, Any]]:
        with self.lock:
            return [body for tag, body in self.requests if tag == CALL_REPORT_TAG]

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, addr = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            conn.settimeout(None)
            threading.Thread(target=self._route, args=(conn, addr), daemon=True).start()

    def _route(self, conn: socket.socket, addr: Any) -> None:
        if conn.recv(4, socket.MSG_PEEK) == b"POST":
            try:
                self._http.finish_request(conn, addr)
            finally:
                self._http.shutdown_request(conn)
            return
        with self.lock:
            reject = self.ws_rejects.pop(0) if self.ws_rejects else None
        if reject is None:
            self._ws.handler(conn, addr)
            return
        if reject:
            request = b""
            while b"\r\n\r\n" not in request:
                request += conn.recv(4096)
            body = b"BODY-SECRET"
            conn.sendall(
                f"HTTP/1.1 {reject} Rejected\r\n"
                "Set-Cookie: session=COOKIE-SECRET\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n".encode()
                + body
            )
        conn.close()

    def _http_handler_class(self) -> type[http.server.BaseHTTPRequestHandler]:
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if UPLOAD_PATH in self.path:
                    self._store_upload()
                    return
                auth = self.headers.get("Authorization")
                if self.path.endswith(TURN_ENDPOINT_PREPARE_PATH):
                    with fake.cond:
                        fake.http_requests.append((self.path, auth))
                        fake.turn_endpoint_prepares += 1
                        fake.cond.notify_all()
                    if fake.token and auth != f"Bearer {fake.token}":
                        self._json(401, {"_tag": "EnvironmentAuthorizationError"})
                    else:
                        self._json(200, {"ready": True, "earlyChunkSupported": True})
                    return
                if self.path.endswith(TURN_ENDPOINT_PATH):
                    raw_len = int(self.headers.get("Content-Length") or "0")
                    audio = self.rfile.read(raw_len) if raw_len else b""
                    with fake.cond:
                        fake.http_requests.append((self.path, auth))
                        fake.turn_endpoint_audios.append(audio)
                        complete = (
                            fake.turn_endpoint_results.pop(0)
                            if fake.turn_endpoint_results
                            else True
                        )
                        fake.cond.notify_all()
                    if fake.token and auth != f"Bearer {fake.token}":
                        self._json(401, {"_tag": "EnvironmentAuthorizationError"})
                    else:
                        self._json(
                            200,
                            {
                                "complete": complete,
                                "probability": 0.9 if complete else 0.1,
                                "threshold": 0.5,
                                "inferenceMs": 5,
                            },
                        )
                    return
                with fake.cond:
                    fake.http_requests.append((self.path, auth))
                    status = fake.ticket_statuses.pop(0) if fake.ticket_statuses else 0
                    fake.cond.notify_all()
                if status:
                    self._json(status, {"_tag": "Scripted"})
                elif fake.redirect_to is not None:
                    self.send_response(302)
                    self.send_header("Location", fake.redirect_to + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif not self.path.endswith(TICKET_PATH):
                    self._json(404, {"_tag": "NotFound"})
                elif fake.token and auth != f"Bearer {fake.token}":
                    self._json(401, {"_tag": "EnvironmentAuthorizationError"})
                else:
                    self._json(200, {"ticket": fake.ticket, "expiresAt": "2030-01-01"})

            def _store_upload(self) -> None:
                data = self.rfile.read(int(self.headers["Content-Length"]))
                with fake.cond:
                    fake.upload_requests += 1
                    fake.cond.notify_all()
                time.sleep(fake.upload_delay)
                with fake.lock:
                    status = (
                        fake.upload_statuses.pop(0) if fake.upload_statuses else 204
                    )
                    if status == 204:
                        fake.uploads[self.path.rpartition("/")[2]] = data
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _json(self, status: int, body: object) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        return Handler

    def _ws_handler(self, ws: ServerConnection) -> None:
        assert ws.request is not None
        with self.lock:
            self._conns.add(ws)
            self.ws_paths.append(ws.request.path)
        try:
            for raw in ws:
                msg = json.loads(raw)
                if msg.get("_tag") in ("Ack", "Pong"):
                    with self.cond:
                        if msg["_tag"] == "Ack":
                            self.acks += 1
                        else:
                            self.pongs.append(msg)
                        self.cond.notify_all()
                    continue
                if msg.get("_tag") != "Request":
                    continue
                with self.cond:
                    self.requests.append((msg["tag"], msg["payload"]))
                    self.cond.notify_all()
                if msg["tag"] == SHELL_TAG:
                    with self.cond:
                        self.shell = (ws, msg["id"])
                        self.shell_payloads.append(msg["payload"])
                        self.cond.notify_all()
                    continue
                if msg["tag"] == CALL_TAG and self.has_calls:
                    with self.cond:
                        self.calls[msg["payload"]["threadId"]] = (ws, msg["id"])
                        self.cond.notify_all()
                    if self.send_call_ready:
                        self.call_send(msg["payload"]["threadId"], {"type": "ready"})
                    continue
                if self.hang:
                    continue
                ws.send(json.dumps({"_tag": "Ping"}))
                pong = json.loads(ws.recv())
                exit_ = self._exit_for(msg["tag"], msg["payload"])
                if (
                    msg["tag"] == DISPATCH_TAG
                    and msg["payload"].get("type") == "message.dispatch"
                    and (on_dispatch := self.on_dispatch) is not None
                ):
                    on_dispatch(msg["payload"])
                with self.lock:
                    self.pongs.append(pong)
                    queued = self.actions.get(msg["tag"])
                    action = queued.pop(0) if queued else None
                if action == "drop":
                    ws.close()
                    return
                if action == "close-1009":
                    ws.close(1009, "REASON-SECRET")
                    return
                if action == "defect":
                    ws.send(json.dumps({"_tag": "Defect", "defect": "boom"}))
                    continue
                unrelated = {"_tag": "Chunk", "requestId": "other", "values": [1]}
                reply = {"_tag": "Exit", "requestId": msg["id"], "exit": exit_}
                ws.send(json.dumps([unrelated, reply]))
        finally:
            with self.lock:
                self._conns.discard(ws)

    def _exit_for(self, tag: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            queued = self.failures.get(tag)
            if queued:
                return rpc_failure(queued.pop(0))
            if tag == UPLOAD_URL_TAG:
                self._sequence += 1
                upload_id = f"up-{self._sequence}"
                return rpc_success(
                    {"attachmentId": upload_id, "relativeUrl": UPLOAD_PATH + upload_id}
                )
            if tag == DISPATCH_TAG:
                receipt = self.receipts.get(payload["commandId"])
                if receipt is not None:
                    return receipt
                if payload["type"] == "thread.create":
                    self.threads[payload["threadId"]] = {
                        "id": payload["threadId"],
                        "deletedAt": None,
                        "archivedAt": None,
                    }
                elif payload["type"] == "message.dispatch":
                    if len(payload.get("attachments", ())) > 100:
                        return rpc_failure(
                            {
                                "_tag": "ValidationError",
                                "message": (
                                    "You can attach up to 100 files per message "
                                    "or question response."
                                ),
                            }
                        )
                    stored_msg: dict[str, Any] = {
                        "id": payload["messageId"],
                        "text": payload["text"],
                    }
                    if "context" in payload:
                        stored_msg["context"] = payload["context"]
                    self.messages.setdefault(payload["threadId"], []).append(stored_msg)
                self._sequence += 1
                receipt = rpc_success({"sequence": self._sequence})
                self.receipts[payload["commandId"]] = receipt
                return receipt
            if tag == CALL_REPORT_TAG:
                return rpc_success({"ok": True})
            if tag == PROJECTION_TAG:
                thread = self.threads.get(payload["threadId"])
                if thread is None:
                    return rpc_failure(rpc_not_found(payload["threadId"]))
                messages = list(self.messages.get(payload["threadId"], []))
                return rpc_success({"thread": dict(thread), "messages": messages})
        return rpc_failure({"_tag": "UnknownRpc", "message": tag})


def make_t3_runtime(
    fake: FakeT3,
    *,
    token: str = "secret",
    timeout: float = 5.0,
    base_path: str = "",
    system_prompt: str = "",
    reply_hint: str = "",
    retry_delays: tuple[float, ...] = (0.0, 0.0, 0.0),
    tags: tuple[str, ...] = (),
    hidden: bool | None = None,
    prompt_cache_cap: int = 4096,
) -> T3Runtime:
    """Create a `T3Runtime` pointed at `fake`."""
    extra: dict[str, Any] = {} if hidden is None else {"hidden": hidden}
    return T3Runtime(
        base_url=f"{fake.base_url}{base_path}/",
        project_id="proj-1",
        provider="codex",
        model="gpt-5-codex",
        token=token,
        model_options={"reasoningEffort": "high", "fastMode": False},
        timeout=timeout,
        system_prompt=system_prompt,
        reply_hint=reply_hint,
        retry_delays=retry_delays,
        tags=tags,
        prompt_cache_cap=prompt_cache_cap,
        **extra,
    )


def shell_thread(
    thread_id: str,
    *,
    status: str = "failed",
    run: str = "run-1",
    project: str = "proj-1",
    **extra: object,
) -> dict[str, Any]:
    return {
        "id": thread_id,
        "projectId": project,
        "status": status,
        "latestRunId": run,
        **extra,
    }


def shell_updated(thread: dict[str, Any], sequence: int) -> dict[str, Any]:
    return {
        "kind": "thread.updated",
        "sequence": sequence,
        "location": "active",
        "thread": thread,
    }


def shell_snapshot(sequence: int, *threads: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "snapshot",
        "snapshot": {
            "schemaVersion": 1,
            "snapshotSequence": sequence,
            "threads": list(threads),
            "archivedThreads": [],
            "projects": [],
        },
    }


@contextmanager
def watching(
    fake: FakeT3,
    tmp_path: Path,
    *,
    settle_delay: float,
    adapter: RecordingAdapter | None = None,
) -> Generator[tuple[Core, RecordingAdapter, T3FailureWatcher]]:
    """Core threads k1..k3 run in T3 threads sess-1..sess-3."""
    active = adapter or RecordingAdapter()
    with chat(tmp_path, active, MockRuntime()) as (core, router):
        for key in ("k1", "k2", "k3"):
            router.on_message("p1", key, "hi")
        with T3FailureWatcher(
            router,
            make_t3_runtime(fake),
            settle_delay=settle_delay,
            reconnect_delays=(0.0,),
        ) as watcher:
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            yield core, active, watcher


def notices_of(adapter: RecordingAdapter, count: int) -> list[tuple[str, str]]:
    return [(key, text) for _, key, text in adapter.wait_notices(count)]


def busy_of(adapter: RecordingAdapter, count: int) -> list[tuple[str, bool]]:
    return [(key, state) for _, key, state in adapter.wait_busy(count)]
