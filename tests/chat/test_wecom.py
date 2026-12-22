"""End-to-end tests for the WeCom AI Bot long-connection bridge."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from test_wecom_wire import encrypt_wecom

from agentkit.chat import Core, DeliveryUnknown, PartialDelivery, Router
from agentkit.chat._prompts import wecom_system_prompt
from agentkit.chat._wecom_wire import (
    ENV_WECOM_BOT_ID,
    ENV_WECOM_CONFIG,
    ENV_WECOM_SECRET,
)
from agentkit.chat._wecom_ws import (
    CMD_EVENT_CALLBACK,
    CMD_MSG_CALLBACK,
    CMD_PING,
    CMD_SEND_MSG,
    CMD_SUBSCRIBE,
    CMD_UPLOAD_CHUNK,
    CMD_UPLOAD_FINISH,
    CMD_UPLOAD_INIT,
    WeComApiError,
    WeComWSClient,
)
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter, cli_entrypoint


class _FakeWeComGateway:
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
        deadline = time.monotonic() + 5.0
        while self._active_ws is None and time.monotonic() < deadline:
            time.sleep(0.02)
        ws = self._active_ws
        assert ws is not None, "no connected WeCom client"
        fut = asyncio.run_coroutine_threadsafe(ws.send(json.dumps(frame)), self._loop)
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


def test_wecom_e2e_single_group_media_and_attachments(tmp_path: Path) -> None:
    gateway = _FakeWeComGateway()
    gateway.start()
    key = os.urandom(32)
    img_bytes = b"\x89PNG\r\n\x1a\nfake-image-payload"
    encrypted_img, aeskey = encrypt_wecom(img_bytes, key)

    class _MediaHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Disposition", 'attachment; filename="cat.png"')
            self.end_headers()
            self.wfile.write(encrypted_img)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    media_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MediaHandler)
    media_port = media_srv.server_address[1]
    media_thread = threading.Thread(target=media_srv.serve_forever, daemon=True)
    media_thread.start()

    data_dir = tmp_path / "data"
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        allowed_user_ids=("alice", "bob"),
        heartbeat_interval=0.15,
        send_timeout=5.0,
    )
    seen_turns: list[tuple[str, str]] = []
    turn_event = threading.Event()

    def on_turn(session_id: str, input_text: str, env: Any) -> None:
        seen_turns.append((session_id, input_text))
        if len(seen_turns) >= 2:
            turn_event.set()

    runtime = MockRuntime(on_turn=on_turn)
    run_thread = threading.Thread(target=adapter.run, daemon=True)
    try:
        with (
            Core(data_dir=data_dir, adapter=adapter) as core,
            Router(
                core,
                runtime=runtime,
                data_dir=data_dir,
                system_prompt=wecom_system_prompt(tmp_path / "t3.sock"),
            ) as router,
        ):
            adapter.bind(router)
            run_thread.start()
            assert adapter.client.wait_ready(5.0)

            gateway.push_frame(
                {
                    "cmd": CMD_MSG_CALLBACK,
                    "headers": {"req_id": "cb-0"},
                    "body": {
                        "msgid": "ignored-1",
                        "chattype": "single",
                        "from": {"userid": "stranger"},
                        "msgtype": "text",
                        "text": {"content": "should be ignored"},
                    },
                }
            )
            gateway.push_frame(
                {
                    "cmd": CMD_MSG_CALLBACK,
                    "headers": {"req_id": "cb-1"},
                    "body": {
                        "msgid": "msg-group-1",
                        "chattype": "group",
                        "chatid": "wr-team-1",
                        "from": {"userid": "bob"},
                        "msgtype": "text",
                        "text": {"content": "@bot hello team"},
                    },
                }
            )
            gateway.push_frame(
                {
                    "cmd": CMD_MSG_CALLBACK,
                    "headers": {"req_id": "cb-1-dup"},
                    "body": {
                        "msgid": "msg-group-1",
                        "chattype": "group",
                        "chatid": "wr-team-1",
                        "from": {"userid": "bob"},
                        "msgtype": "text",
                        "text": {"content": "@bot hello team"},
                    },
                }
            )
            gateway.push_frame(
                {
                    "cmd": CMD_MSG_CALLBACK,
                    "headers": {"req_id": "cb-2"},
                    "body": {
                        "msgid": "msg-dm-1",
                        "chattype": "single",
                        "from": {"userid": "alice"},
                        "msgtype": "image",
                        "image": {
                            "url": f"http://127.0.0.1:{media_port}/cat.png",
                            "aeskey": aeskey,
                        },
                    },
                }
            )

            assert turn_event.wait(5.0)
            time.sleep(0.25)
            assert len(seen_turns) == 2
            assert "[bob] @bot hello team" in seen_turns[0][1]
            assert "cat.png" in seen_turns[1][1]
            saved_files = list((data_dir / "wecom_media").glob("*cat.png"))
            assert len(saved_files) == 1
            assert saved_files[0].read_bytes() == img_bytes
            assert gateway.pings >= 1

            attach = tmp_path / "reply.png"
            attach.write_bytes(b"png-bytes-123")
            msg_id = core.post(
                "wecom",
                "wr-team-1",
                "reply text",
                files=[str(attach)],
            )
            assert msg_id

            sent_cmds = [f for f in gateway.received if f.get("cmd") == CMD_SEND_MSG]
            assert len(sent_cmds) == 2
            assert sent_cmds[0]["body"] == {
                "chatid": "wr-team-1",
                "msgtype": "markdown",
                "markdown": {"content": "reply text"},
            }
            assert sent_cmds[1]["body"]["chatid"] == "wr-team-1"
            assert sent_cmds[1]["body"]["msgtype"] == "image"
            up = next(iter(gateway.uploads.values()))
            assert up["assembled"] == b"png-bytes-123"
            assert up["meta"]["md5"] == hashlib.md5(b"png-bytes-123").hexdigest()

            assert not adapter.can_edit("any", "anything")
            with pytest.raises(ValueError, match="does not support editing"):
                core.edit("wecom", "wr-team-1", msg_id, "updated")

            long_reply = "repeated outbound text long enough for repost guard " * 6
            core.post("wecom", "wr-team-1", long_reply)
            core.post("wecom", "wr-team-1", long_reply)

            gateway.push_frame(
                {
                    "cmd": CMD_EVENT_CALLBACK,
                    "headers": {"req_id": "ev-1"},
                    "body": {
                        "msgtype": "event",
                        "event": {"eventtype": "disconnected_event"},
                    },
                }
            )
            deadline = time.monotonic() + 5.0
            while gateway.connections < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            assert gateway.connections >= 2
    finally:
        adapter.stop()
        run_thread.join(timeout=5.0)
        media_srv.shutdown()
        media_thread.join(timeout=5.0)
        gateway.stop()


def test_wecom_auth_fail_fast_and_delivery_errors(tmp_path: Path) -> None:
    bad_gw = _FakeWeComGateway(expected_bot_id="right", expected_secret="right")
    bad_gw.start()
    try:
        client = WeComWSClient(
            bot_id="wrong",
            secret="wrong",
            ws_url=bad_gw.url,
            send_timeout=5.0,
        )
        with pytest.raises(WeComApiError) as exc_info:
            client.run_forever()
        assert exc_info.value.errcode == 853000
    finally:
        bad_gw.stop()

    partial_gw = _FakeWeComGateway(fail_send_after=1)
    partial_gw.start()
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path / "p",
        ws_url=partial_gw.url,
        send_timeout=5.0,
    )
    t = threading.Thread(target=adapter.run, daemon=True)
    t.start()
    try:
        assert adapter.client.wait_ready(5.0)
        with pytest.raises(PartialDelivery) as p_err:
            adapter.send(
                "wecom",
                "alice",
                "first",
                files=[("a.txt", io.BytesIO(b"hello"))],
            )
        assert p_err.value.ext_id
    finally:
        adapter.stop()
        t.join(timeout=5.0)
        partial_gw.stop()

    timeout_gw = _FakeWeComGateway(drop_ack_for_send=True)
    timeout_gw.start()
    t_adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path / "t",
        ws_url=timeout_gw.url,
        send_timeout=0.3,
    )
    t2 = threading.Thread(target=t_adapter.run, daemon=True)
    t2.start()
    try:
        assert t_adapter.client.wait_ready(5.0)
        with pytest.raises(DeliveryUnknown):
            t_adapter.send("wecom", "alice", "hello")
    finally:
        t_adapter.stop()
        t2.join(timeout=5.0)
        timeout_gw.stop()


def test_wecom_cli_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(ENV_WECOM_CONFIG, raising=False)
    monkeypatch.delenv(ENV_WECOM_BOT_ID, raising=False)
    monkeypatch.delenv(ENV_WECOM_SECRET, raising=False)
    assert cli_entrypoint([]) == 2
    assert "pass --config" in capsys.readouterr().err

    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    assert cli_entrypoint(["--config", str(cfg)]) == 2
    assert ENV_WECOM_BOT_ID in capsys.readouterr().err
