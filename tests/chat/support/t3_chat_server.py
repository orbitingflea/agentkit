"""Stdlib HTTP test server implementing T3's published `/api/chat/*` contract."""

from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class FakeT3ChatServer:
    """In-process `ThreadingHTTPServer` implementing `/api/chat/*` for tests."""

    def __init__(self, *, token: str = "secret-t3-token") -> None:
        self.token = token
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.redirect_next = False
        self.redirect_target_hits = 0
        self.fail_next_status: int | None = None
        self.threads: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.launch_by_req: dict[str, dict[str, Any]] = {}
        self.send_by_req: dict[tuple[str, str], dict[str, Any]] = {}
        self.next_thread = 1
        self.next_msg = 1
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.base_url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)

    def seed_thread(
        self,
        thread_id: str,
        *,
        project_id: str = "proj-1",
        project_name: str = "Alpha",
        title: str = "Chat thread",
        status: str = "open",
        busy: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        with self.lock:
            self.threads[thread_id] = {
                "id": thread_id,
                "projectId": project_id,
                "projectName": project_name,
                "title": title,
                "status": status,
                "busy": busy,
                "createdAt": "2026-01-01T00:00:00.000Z",
                "updatedAt": "2026-01-01T00:00:00.000Z",
            }
            self.messages[thread_id] = list(messages or [])

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_common(self, method: str, body: dict[str, Any] | None) -> bool:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/redirect-target":
                    with srv.lock:
                        srv.redirect_target_hits += 1
                    self._send(200, {"threads": []})
                    return False
                auth = self.headers.get("Authorization")
                with srv.lock:
                    srv.requests.append(
                        {
                            "method": method,
                            "path": parsed.path,
                            "query": urllib.parse.parse_qs(parsed.query),
                            "auth": auth,
                            "body": body,
                        }
                    )
                    if srv.redirect_next:
                        srv.redirect_next = False
                        self.send_response(302)
                        self.send_header("Location", f"{srv.base_url}/redirect-target")
                        self.end_headers()
                        return False
                    if srv.fail_next_status is not None:
                        code = srv.fail_next_status
                        srv.fail_next_status = None
                        self._send(code, {"code": "err", "message": f"boom-{code}"})
                        return False
                if auth != f"Bearer {srv.token}":
                    self._send(401, {"code": "unauthorized", "message": "bad token"})
                    return False
                return True

            def do_GET(self) -> None:
                if not self._check_common("GET", None):
                    return
                parsed = urllib.parse.urlsplit(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/api/chat/threads":
                    status = query.get("status", ["open"])[0]
                    project_id = query.get("projectId", [None])[0]
                    limit_raw = query.get("limit", [None])[0]
                    limit = int(limit_raw) if limit_raw is not None else None
                    with srv.lock:
                        rows = [
                            dict(t)
                            for t in srv.threads.values()
                            if (status == "all" or t["status"] == status)
                            and (project_id is None or t["projectId"] == project_id)
                        ]
                    if limit is not None:
                        rows = rows[:limit]
                    self._send(200, {"threads": rows})
                    return
                if parsed.path.startswith(
                    "/api/chat/threads/"
                ) and parsed.path.endswith("/messages"):
                    encoded_id = parsed.path[
                        len("/api/chat/threads/") : -len("/messages")
                    ]
                    tid = urllib.parse.unquote(encoded_id)
                    limit_raw = query.get("limit", [None])[0]
                    limit = int(limit_raw) if limit_raw is not None else None
                    with srv.lock:
                        thread = srv.threads.get(tid)
                        msgs = list(srv.messages.get(tid, ()))
                    if thread is None:
                        self._send(404, {"code": "thread_not_found"})
                        return
                    if limit is not None:
                        msgs = msgs[-limit:]
                    self._send(200, {"thread": dict(thread), "messages": msgs})
                    return
                self._send(404, {"code": "not_found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                if not self._check_common("POST", body):
                    return
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/api/chat/threads":
                    self._handle_create(body)
                    return
                if parsed.path.startswith(
                    "/api/chat/threads/"
                ) and parsed.path.endswith("/messages"):
                    encoded_id = parsed.path[
                        len("/api/chat/threads/") : -len("/messages")
                    ]
                    self._handle_send(urllib.parse.unquote(encoded_id), body)
                    return
                self._send(404, {"code": "not_found"})

            def _handle_create(self, body: dict[str, Any]) -> None:
                title = body.get("title", "")
                if not isinstance(title, str) or not title.strip():
                    self._send(400, {"code": "invalid_request", "message": "title"})
                    return
                req_id = body.get("requestId")
                project_id = body.get("projectId") or "proj-default"
                text = body.get("text", "")
                with srv.lock:
                    if req_id and req_id in srv.launch_by_req:
                        self._send(200, srv.launch_by_req[req_id])
                        return
                    tid = f"t3-thr-{srv.next_thread}"
                    srv.next_thread += 1
                    srv.threads[tid] = {
                        "id": tid,
                        "projectId": project_id,
                        "projectName": f"Proj {project_id}",
                        "title": title,
                        "status": "open",
                        "busy": False,
                        "createdAt": "2026-01-01T00:00:00.000Z",
                        "updatedAt": "2026-01-01T00:00:00.000Z",
                    }
                    msgs: list[dict[str, Any]] = []
                    resp: dict[str, Any] = {"threadId": tid}
                    if text:
                        mid = f"t3-msg-{srv.next_msg}"
                        srv.next_msg += 1
                        msgs.append(
                            {
                                "id": mid,
                                "role": "user",
                                "text": text,
                                "attachments": [],
                            }
                        )
                        resp["messageId"] = mid
                        resp["runId"] = f"run-{srv.next_msg}"
                    srv.messages[tid] = msgs
                    if req_id:
                        srv.launch_by_req[req_id] = resp
                self._send(200, resp)

            def _handle_send(self, tid: str, body: dict[str, Any]) -> None:
                req_id = body.get("requestId")
                project_id = body.get("projectId")
                text = body.get("text", "")
                author = body.get("author")
                with srv.lock:
                    thread = srv.threads.get(tid)
                    if thread is None or (
                        project_id is not None and thread["projectId"] != project_id
                    ):
                        self._send(404, {"code": "thread_not_found"})
                        return
                    if req_id and (tid, req_id) in srv.send_by_req:
                        self._send(200, srv.send_by_req[(tid, req_id)])
                        return
                    mid = f"t3-msg-{srv.next_msg}"
                    srv.next_msg += 1
                    entry: dict[str, Any] = {
                        "id": mid,
                        "role": "user",
                        "text": text,
                        "attachments": [],
                    }
                    if author is not None:
                        entry["author"] = author
                    srv.messages[tid].append(entry)
                    resp = {
                        "threadId": tid,
                        "messageId": mid,
                        "runId": f"run-{srv.next_msg}",
                    }
                    if req_id:
                        srv.send_by_req[(tid, req_id)] = resp
                self._send(200, resp)

        return Handler
