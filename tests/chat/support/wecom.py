"""Shared local test fakes for WeCom WebSocket gateway, MCP server, and crypto."""

from __future__ import annotations

import asyncio
import base64
import http.server
import json
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentkit.chat import Core, Router
from agentkit.chat._wecom_ws import (
    CMD_MSG_CALLBACK,
    CMD_PING,
    CMD_SEND_MSG,
    CMD_SUBSCRIBE,
    CMD_UPLOAD_CHUNK,
    CMD_UPLOAD_FINISH,
    CMD_UPLOAD_INIT,
)
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter


def encrypt_wecom(plaintext: bytes, key_bytes: bytes) -> tuple[bytes, str]:
    pad_len = 32 - (len(plaintext) % 32)
    padded = plaintext + bytes([pad_len]) * pad_len
    proc = subprocess.run(
        [
            "openssl",
            "enc",
            "-e",
            "-aes-256-cbc",
            "-nopad",
            "-K",
            key_bytes.hex(),
            "-iv",
            key_bytes[:16].hex(),
        ],
        input=padded,
        capture_output=True,
        check=True,
        timeout=15,
    )
    return proc.stdout, base64.b64encode(key_bytes).decode("ascii").rstrip("=")


def msg_frame(req_id: str, body: dict[str, Any]) -> dict[str, Any]:
    return {"cmd": CMD_MSG_CALLBACK, "headers": {"req_id": req_id}, "body": body}


def text_frame(
    msgid: str, text: str, *, user: str, group: str = "", ts: int | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "msgid": msgid,
        "chattype": "group" if group else "single",
        "chatid": group,
        "from": {"userid": user},
        "msgtype": "text",
        "text": {"content": text},
    }
    if ts is not None:
        body["create_time"] = ts
    return msg_frame(f"req-{msgid}", body)


@contextmanager
def running_bridge(
    adapter: WeComAdapter,
    data_dir: Path,
    on_turn: Callable[[str, str, Mapping[str, str]], None],
) -> Iterator[tuple[Core, Router]]:
    runner = threading.Thread(target=adapter.run, daemon=True)
    with (
        Core(data_dir=data_dir, adapter=adapter) as core,
        Router(core, runtime=MockRuntime(on_turn=on_turn), data_dir=data_dir) as router,
    ):
        adapter.bind(router)
        runner.start()
        try:
            assert adapter.client.wait_ready(15.0)
            yield core, router
        finally:
            adapter.stop()
            runner.join(timeout=5.0)


class FakeWeComGateway:
    """In-process WebSocket gateway emulating WeCom AI Bot long-connection frames."""

    def __init__(
        self,
        *,
        expected_bot_id: str = "aib-test",
        expected_secret: str = "sec-test",
        fail_send_after: int | None = None,
        drop_ack_for_send: bool = False,
    ) -> None:
        self.expected_bot_id = expected_bot_id
        self.expected_secret = expected_secret
        self.fail_send_after = fail_send_after
        self.drop_ack_for_send = drop_ack_for_send
        self.received: list[dict[str, Any]] = []
        self.uploads: dict[str, dict[str, Any]] = {}
        self.pings = 0
        self.connections = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._server: Any = None
        self._ready = threading.Event()
        self._active_ws: Any = None
        self._stop_fut: asyncio.Future[None] | None = None
        self.url = ""

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        assert self._ready.wait(10.0), "fake WeCom gateway did not start"

    def stop(self) -> None:
        if self._loop is not None and self._stop_fut is not None:
            stop_fut = self._stop_fut
            self._loop.call_soon_threadsafe(
                lambda: not stop_fut.done() and stop_fut.set_result(None)
            )
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def push_frame(self, frame: dict[str, Any]) -> None:
        assert self._loop is not None
        deadline = time.monotonic() + 15.0
        while self._active_ws is None and time.monotonic() < deadline:
            time.sleep(0.02)
        ws = self._active_ws
        assert ws is not None, "no connected WeCom client"
        fut = asyncio.run_coroutine_threadsafe(ws.send(json.dumps(frame)), self._loop)
        fut.result(timeout=15.0)

    def close_active(self) -> None:
        assert self._loop is not None
        ws = self._active_ws
        assert ws is not None, "no connected WeCom client"
        fut = asyncio.run_coroutine_threadsafe(ws.close(), self._loop)
        fut.result(timeout=5.0)

    def _run(self) -> None:
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        self._loop = asyncio.get_running_loop()
        self._stop_fut = self._loop.create_future()
        async with serve(self._handle, "127.0.0.1", 0) as server:
            self._server = server
            sock = next(iter(server.sockets))
            port = sock.getsockname()[1]
            self.url = f"ws://127.0.0.1:{port}"
            self._ready.set()
            await self._stop_fut

    async def _handle(self, ws: Any) -> None:
        self.connections += 1
        self._active_ws = ws
        send_count = 0
        try:
            async for raw in ws:
                frame = json.loads(raw)
                self.received.append(frame)
                cmd = frame.get("cmd")
                req_id = frame.get("headers", {}).get("req_id", "")
                body = frame.get("body") or {}
                if cmd == CMD_SUBSCRIBE:
                    ok = (
                        body.get("bot_id") == self.expected_bot_id
                        and body.get("secret") == self.expected_secret
                    )
                    reply = (
                        {"headers": {"req_id": req_id}, "errcode": 0, "errmsg": "ok"}
                        if ok
                        else {
                            "headers": {"req_id": req_id},
                            "errcode": 853000,
                            "errmsg": "invalid bot_id or secret",
                        }
                    )
                    await ws.send(json.dumps(reply))
                elif cmd == CMD_PING:
                    self.pings += 1
                    await ws.send(
                        json.dumps(
                            {
                                "headers": {"req_id": req_id},
                                "errcode": 0,
                                "errmsg": "ok",
                            }
                        )
                    )
                elif cmd == CMD_UPLOAD_INIT:
                    uid = f"up-{len(self.uploads) + 1}"
                    self.uploads[uid] = {"meta": body, "chunks": {}}
                    await ws.send(
                        json.dumps(
                            {
                                "headers": {"req_id": req_id},
                                "errcode": 0,
                                "errmsg": "ok",
                                "body": {"upload_id": uid},
                            }
                        )
                    )
                elif cmd == CMD_UPLOAD_CHUNK:
                    uid = body["upload_id"]
                    self.uploads[uid]["chunks"][body["chunk_index"]] = base64.b64decode(
                        body["base64_data"]
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "headers": {"req_id": req_id},
                                "errcode": 0,
                                "errmsg": "ok",
                            }
                        )
                    )
                elif cmd == CMD_UPLOAD_FINISH:
                    uid = body["upload_id"]
                    rec = self.uploads[uid]
                    ordered = b"".join(
                        rec["chunks"][i] for i in sorted(rec["chunks"].keys())
                    )
                    rec["assembled"] = ordered
                    await ws.send(
                        json.dumps(
                            {
                                "headers": {"req_id": req_id},
                                "errcode": 0,
                                "errmsg": "ok",
                                "body": {
                                    "type": rec["meta"]["type"],
                                    "media_id": f"media-{uid}",
                                },
                            }
                        )
                    )
                elif cmd == CMD_SEND_MSG:
                    send_count += 1
                    if self.drop_ack_for_send:
                        continue
                    fail = (
                        self.fail_send_after is not None
                        and send_count > self.fail_send_after
                    )
                    reply = (
                        {
                            "headers": {"req_id": req_id},
                            "errcode": 40001,
                            "errmsg": "send rejected",
                        }
                        if fail
                        else {
                            "headers": {"req_id": req_id},
                            "errcode": 0,
                            "errmsg": "ok",
                        }
                    )
                    await ws.send(json.dumps(reply))
        finally:
            if self._active_ws is ws:
                self._active_ws = None


class FakeMcpServer:
    """In-process Streamable HTTP MCP server emulating WeCom Message MCP."""

    def __init__(self) -> None:
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.files: dict[str, tuple[str, bytes]] = {}
        self.initialized_sessions: set[str] = set()
        self.fail_next_list = False
        self.expire_session_once = False
        self.sse_mode = False
        self.sse_emit_notification = False
        self.sse_emit_server_request = False
        self.sse_keep_open = False
        self.always_has_more = False
        self.has_more_cursor: Any = "next"
        self.assign_session_id = True
        self.redirect_to = ""
        self.rotate_media_ids = False
        self.raw_file_content: dict[str, tuple[str, str]] = {}
        self.tool_call_count = 0
        self.list_call_count = 0
        self.initialize_count = 0
        self.session_counter = 0
        self.valid_session = ""
        self.rotated_media: dict[str, str] = {}
        self.keep_open_release = threading.Event()
        self._media_seq = 0
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url = ""

    def start(self) -> None:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                method = req.get("method")
                req_id = req.get("id")
                sid = self.headers.get("Mcp-Session-Id")
                if parent.redirect_to and method == "tools/call":
                    self.send_response(302)
                    self.send_header("Location", parent.redirect_to)
                    self.end_headers()
                    return
                if method == "initialize":
                    parent.initialize_count += 1
                    new_sid: str | None = None
                    if parent.assign_session_id:
                        parent.session_counter += 1
                        parent.valid_session = f"sess-{parent.session_counter}"
                        new_sid = parent.valid_session
                    self._reply(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {"protocolVersion": "2025-03-26"},
                        },
                        session_id=new_sid,
                    )
                    return
                if method == "notifications/initialized":
                    if sid:
                        parent.initialized_sessions.add(sid)
                    self.send_response(202)
                    self.end_headers()
                    return
                if (
                    parent.assign_session_id
                    and parent.expire_session_once
                    and sid == parent.valid_session
                ):
                    parent.expire_session_once = False
                    self.send_response(404)
                    self.end_headers()
                    return
                if parent.assign_session_id and sid not in parent.initialized_sessions:
                    self.send_response(400)
                    self.end_headers()
                    return
                params = req.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                parent.tool_call_count += 1
                if name == "chat_messages_list":
                    parent.list_call_count += 1
                    if parent.fail_next_list:
                        parent.fail_next_list = False
                        payload: dict[str, Any] = {
                            "errcode": 40014,
                            "errmsg": "expired for apikey=secret-placeholder",
                        }
                    else:
                        chat_id = args.get("chat_id", "")
                        begin = args.get("begin_time", "")
                        end = args.get("end_time", "")
                        matched = [
                            parent.format_message(m)
                            for m in parent.messages.get(chat_id, [])
                            if begin <= m["send_time"] <= end
                        ]
                        payload = {
                            "errcode": 0,
                            "errmsg": "ok",
                            "has_more": parent.always_has_more,
                            "next_cursor": (
                                parent.has_more_cursor if parent.always_has_more else ""
                            ),
                            "messages": matched,
                        }
                elif name == "message_files_get":
                    mid = args.get("media_id", "")
                    resolved_mid = parent.rotated_media.get(mid, mid)
                    if resolved_mid in parent.raw_file_content:
                        fname, encoded = parent.raw_file_content[resolved_mid]
                        payload = {
                            "errcode": 0,
                            "errmsg": "ok",
                            "media_item": {
                                "media_id": mid,
                                "file_name": fname,
                                "file_path": {"file_name": fname, "content": encoded},
                            },
                        }
                    elif resolved_mid not in parent.files:
                        payload = {"errcode": 40007, "errmsg": "invalid media_id"}
                    else:
                        fname, raw = parent.files[resolved_mid]
                        payload = {
                            "errcode": 0,
                            "errmsg": "ok",
                            "media_item": {
                                "media_id": mid,
                                "file_name": fname,
                                "file_path": {
                                    "file_name": fname,
                                    "content": base64.b64encode(raw).decode("ascii"),
                                },
                            },
                        }
                else:
                    payload = {"errcode": 404, "errmsg": "unknown tool"}
                self._reply(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(payload)}]
                        },
                    }
                )

            def _reply(
                self, obj: dict[str, Any], *, session_id: str | None = None
            ) -> None:
                self.send_response(200)
                if session_id:
                    self.send_header("Mcp-Session-Id", session_id)
                if parent.sse_mode:
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    if parent.sse_emit_notification:
                        notif = {
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": {"progress": 1},
                        }
                        self.wfile.write(
                            f"event: message\ndata: {json.dumps(notif)}\n\n".encode()
                        )
                        self.wfile.flush()
                    if parent.sse_emit_server_request:
                        srv_req = {
                            "jsonrpc": "2.0",
                            "id": obj.get("id"),
                            "method": "ping",
                            "params": {},
                        }
                        self.wfile.write(
                            f"event: message\ndata: {json.dumps(srv_req)}\n\n".encode()
                        )
                        self.wfile.flush()
                    self.wfile.write(
                        f"event: message\ndata: {json.dumps(obj)}\n\n".encode()
                    )
                    self.wfile.flush()
                    if parent.sse_keep_open:
                        parent.keep_open_release.wait(timeout=5.0)
                    return
                self.send_header("Content-Type", "application/json")
                body = json.dumps(obj).encode()
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}/mcp/v2/bot/msg?apikey=secret-placeholder"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _rotate_id(self, media_id: str) -> str:
        self._media_seq += 1
        rotated = f"{media_id}-r{self._media_seq}"
        self.rotated_media[rotated] = media_id
        return rotated

    def format_message(self, msg: dict[str, Any]) -> dict[str, Any]:
        if not self.rotate_media_ids:
            return msg
        cloned = json.loads(json.dumps(msg))
        mtype = cloned.get("msg_type") or cloned.get("msgtype")
        if mtype in ("voice", "image", "file", "video") and isinstance(
            cloned.get(mtype), dict
        ):
            mid = cloned[mtype].get("media_id")
            if isinstance(mid, str) and mid:
                cloned[mtype]["media_id"] = self._rotate_id(mid)
        elif mtype == "mixed" and isinstance(cloned.get("mixed"), dict):
            for entry in cloned["mixed"].get("msg_item") or []:
                if isinstance(entry, dict) and isinstance(entry.get("image"), dict):
                    mid = entry["image"].get("media_id")
                    if isinstance(mid, str) and mid:
                        entry["image"]["media_id"] = self._rotate_id(mid)
        return cloned

    def stop(self) -> None:
        self.keep_open_release.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
