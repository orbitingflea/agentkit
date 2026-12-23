"""Tests for WeCom Message MCP history backfill, voice conversion, and active-window polling."""

from __future__ import annotations

import base64
import http.server
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from test_wecom import _FakeWeComGateway, _msg_frame

from agentkit.chat import Core, Router
from agentkit.chat._prompts import wecom_system_prompt
from agentkit.chat._wecom_history import WeComHistoryTracker
from agentkit.chat._wecom_mcp import (
    HistoryMessage,
    WeComMsgMcpClient,
    _fmt_beijing,
    format_history_text,
    save_history_media,
)
from agentkit.chat._wecom_wire import (
    ENV_WECOM_MSG_MCP_URL,
    WeComHistoryPollConfig,
    load_config,
)
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter


class _FakeMcpServer:
    """In-process Streamable HTTP MCP server emulating WeCom Message MCP."""

    def __init__(self) -> None:
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.files: dict[str, tuple[str, bytes]] = {}
        self.calls: list[dict[str, Any]] = []
        self.fail_next_list = False
        self.expire_session_once = False
        self.sse_mode = False
        self._session_counter = 0
        self._valid_session = ""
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
                if method == "initialize":
                    parent._session_counter += 1
                    parent._valid_session = f"sess-{parent._session_counter}"
                    self._reply(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "serverInfo": {"name": "fake-mcp", "version": "1.0"},
                            },
                        },
                        session_id=parent._valid_session,
                    )
                    return
                if parent.expire_session_once and sid == parent._valid_session:
                    parent.expire_session_once = False
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"session expired")
                    return
                params = req.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                parent.calls.append({"name": name, "arguments": args})
                if name == "chat_messages_list":
                    if parent.fail_next_list:
                        parent.fail_next_list = False
                        self._reply(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": json.dumps(
                                                {"errcode": 40014, "errmsg": "expired"}
                                            ),
                                        }
                                    ]
                                },
                            }
                        )
                        return
                    chat_id = args.get("chat_id", "")
                    begin = args.get("begin_time", "")
                    end = args.get("end_time", "")
                    matched = [
                        m
                        for m in parent.messages.get(chat_id, [])
                        if begin <= m["send_time"] <= end
                    ]
                    payload = {
                        "errcode": 0,
                        "errmsg": "ok",
                        "has_more": False,
                        "messages": matched,
                    }
                    self._reply(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {"type": "text", "text": json.dumps(payload)}
                                ]
                            },
                        }
                    )
                elif name == "message_files_get":
                    mid = args.get("media_id", "")
                    if mid not in parent.files:
                        payload = {"errcode": 40007, "errmsg": "invalid media_id"}
                    else:
                        fname, raw = parent.files[mid]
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
                    self._reply(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {"type": "text", "text": json.dumps(payload)}
                                ]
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
                    body = f"event: message\ndata: {json.dumps(obj)}\n\n".encode()
                else:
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

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def test_config_history_poll_validation_and_secret_rejection(tmp_path: Path) -> None:
    cfg_path = tmp_path / "wecom.json"
    base = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "t3.sock"),
        "t3code": {
            "base_url": "http://127.0.0.1:1",
            "project_id": "proj-1",
            "provider": "antigravity",
            "model": "gemini-4-neon",
        },
    }
    cfg_path.write_text(
        json.dumps(
            {
                **base,
                "history_poll": {
                    "fast_interval": 10,
                    "fast_window": 900,
                    "slow_interval": 30,
                    "slow_window": 900,
                    "lookback_days": 5,
                    "timeout": 12,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.history_poll == WeComHistoryPollConfig(
        fast_interval=10.0,
        fast_window=900.0,
        slow_interval=30.0,
        slow_window=900.0,
        lookback_days=5,
        timeout=12.0,
    )

    cfg_path.write_text(
        json.dumps({**base, "history_poll": {"mcp_url": "https://example.invalid"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=ENV_WECOM_MSG_MCP_URL):
        load_config(cfg_path)

    cfg_path.write_text(
        json.dumps({**base, "history_poll": {"lookback_days": 8}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lookback_days"):
        load_config(cfg_path)


def test_mcp_client_sse_session_retry_and_secret_redaction(tmp_path: Path) -> None:
    mcp = _FakeMcpServer()
    mcp.sse_mode = True
    mcp.expire_session_once = True
    mcp.messages["wr-1"] = [
        {
            "send_time": "2026-12-23 08:00:00",
            "userid": "u-alice",
            "user_name": "Alice",
            "msg_type": "text",
            "text": {"content": "hello team"},
        }
    ]
    mcp.start()
    try:
        client = WeComMsgMcpClient(mcp.url)
        msgs = client.list_messages("wr-1", 1797980000, 1798020000)
        assert len(msgs) == 1
        assert msgs[0].user_name == "Alice"
        assert msgs[0].text == "hello team"
        assert format_history_text(msgs[0]) == "[Alice] hello team"

        mcp.fail_next_list = True
        with pytest.raises(RuntimeError) as exc_info:
            client.list_messages("wr-1", 1797980000, 1798020000)
        assert "secret-placeholder" not in str(exc_info.value)
    finally:
        mcp.stop()


def test_save_history_media_converts_amr_voice_to_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp = _FakeMcpServer()
    mcp.files["mid-voice-1"] = ("clip.amr", b"#!AMR\nfake-amr-frames")
    mcp.start()
    try:
        client = WeComMsgMcpClient(mcp.url)
        msg = HistoryMessage(
            send_time="2026-12-23 08:01:00",
            ts=1797984060,
            userid="u-alice",
            user_name="Alice",
            msg_type="voice",
            media_id="mid-voice-1",
        )

        def _fake_ffmpeg(
            cmd: list[str], **kwargs: Any
        ) -> subprocess.CompletedProcess[bytes]:
            out_path = Path(cmd[-1])
            out_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)
        kind, detail = save_history_media(client, msg, media_dir=tmp_path / "media")
        assert kind == "voice"
        assert detail.startswith("saved: ")
        saved_path = Path(detail.removeprefix("saved: "))
        assert saved_path.suffix == ".wav"
        assert saved_path.exists()
        assert not saved_path.with_suffix(".amr").exists()
    finally:
        mcp.stop()


def test_tracker_two_stage_window_and_cursor_persistence(tmp_path: Path) -> None:
    mcp = _FakeMcpServer()
    mcp.start()
    mono_now = [100.0]
    wall_now = [1797984060.0]
    try:
        client = WeComMsgMcpClient(mcp.url)
        cfg = WeComHistoryPollConfig(
            fast_interval=10.0,
            fast_window=900.0,
            slow_interval=30.0,
            slow_window=900.0,
        )
        state_file = tmp_path / "state.json"
        tracker = WeComHistoryTracker(
            client=client,
            state_path=state_file,
            config=cfg,
            wall_clock=lambda: wall_now[0],
            mono_clock=lambda: mono_now[0],
        )
        stopped = threading.Event()
        tracker.touch_active("wr-1")

        mono_now[0] = 110.0
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        assert tracker._groups["wr-1"].next_poll_at == 120.0

        mono_now[0] = 1000.0
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        assert tracker._groups["wr-1"].next_poll_at == 1030.0

        mono_now[0] = 1870.0
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        assert tracker._groups["wr-1"].active_since is None

        mcp.messages["wr-1"] = [
            {
                "send_time": "2026-12-23 08:00:00",
                "userid": "u-bob",
                "user_name": "Bob",
                "msg_type": "text",
                "text": {"content": "morning check"},
            }
        ]
        first = tracker.fetch_new("wr-1")
        assert len(first) == 1
        assert state_file.exists()

        reloaded = WeComHistoryTracker(
            client=client,
            state_path=state_file,
            config=cfg,
            wall_clock=lambda: wall_now[0],
            mono_clock=lambda: mono_now[0],
        )
        assert reloaded.fetch_new("wr-1") == []
    finally:
        mcp.stop()


def test_wecom_adapter_backfill_on_mention_and_active_window_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = _FakeWeComGateway()
    mcp = _FakeMcpServer()
    gateway.start()
    mcp.start()

    def _fake_ffmpeg(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        Path(cmd[-1]).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)

    now_bj = time.time()
    t_prev = _fmt_beijing(now_bj - 20)
    t_at = _fmt_beijing(now_bj - 5)
    t_follow = _fmt_beijing(now_bj + 1)

    mcp.messages["wr-team"] = [
        {
            "send_time": t_prev,
            "userid": "u-alice",
            "user_name": "小李",
            "msg_type": "text",
            "text": {"content": "周末想去公园散步"},
        },
        {
            "send_time": t_at,
            "userid": "u-bob",
            "user_name": "小王",
            "msg_type": "text",
            "text": {"content": "@bot刚才聊了啥"},
        },
    ]
    mcp.files["mid-follow-voice"] = ("follow.amr", b"#!AMR\nvoice-payload")

    data_dir = tmp_path / "data"
    seen_turns: list[tuple[str, str]] = []

    def on_turn(session_id: str, input_text: str, env: Any) -> None:
        seen_turns.append((session_id, input_text))

    runtime = MockRuntime(on_turn=on_turn)
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
        history_poll=WeComHistoryPollConfig(
            fast_interval=0.15,
            fast_window=2.0,
            slow_interval=0.5,
            slow_window=1.0,
        ),
    )
    runner = threading.Thread(target=adapter.run, daemon=True)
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
            runner.start()
            assert adapter.client.wait_ready(5.0)
            gateway.push_frame(
                _msg_frame(
                    "req-at-1",
                    {
                        "msgid": "m-at-1",
                        "chattype": "group",
                        "chatid": "wr-team",
                        "from": {"userid": "u-bob"},
                        "msgtype": "text",
                        "create_time": int(now_bj - 5),
                        "text": {"content": "@bot 刚才聊了啥"},
                    },
                )
            )
            deadline = time.monotonic() + 5.0
            while not seen_turns and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 1
            _first_sid, first_prompt = seen_turns[0]
            assert "[小李] 周末想去公园散步" in first_prompt
            assert "[u-bob] @bot 刚才聊了啥" in first_prompt
            assert first_prompt.count("刚才聊了啥") == 1

            assert adapter._history is not None
            before_poll_active = adapter._history._groups["wr-team"].active_since
            assert before_poll_active is not None

            mcp.messages["wr-team"].append(
                {
                    "send_time": t_follow,
                    "userid": "u-alice",
                    "user_name": "小李",
                    "msg_type": "voice",
                    "voice": {"media_id": "mid-follow-voice"},
                }
            )
            deadline = time.monotonic() + 5.0
            while len(seen_turns) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 2
            second_prompt = seen_turns[1][1]
            assert "[小李]" in second_prompt
            assert ".wav" in second_prompt
            assert (
                adapter._history._groups["wr-team"].active_since == before_poll_active
            )

            proj = adapter.chat_project("group", "wr-team")
            core.post(proj, "wr-team", "收到，马上处理")
            after_reply_active = adapter._history._groups["wr-team"].active_since
            assert after_reply_active is not None
            assert after_reply_active > before_poll_active
    finally:
        adapter.stop()
        runner.join(timeout=5.0)
        mcp.stop()
        gateway.stop()


def test_wecom_adapter_mcp_failure_still_delivers_mention(tmp_path: Path) -> None:
    gateway = _FakeWeComGateway()
    mcp = _FakeMcpServer()
    mcp.fail_next_list = True
    gateway.start()
    mcp.start()
    data_dir = tmp_path / "data"
    seen_turns: list[tuple[str, str]] = []
    runtime = MockRuntime(on_turn=lambda sid, text, env: seen_turns.append((sid, text)))
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
        history_poll=WeComHistoryPollConfig(fast_window=0.0, slow_window=0.0),
    )
    runner = threading.Thread(target=adapter.run, daemon=True)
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
            runner.start()
            assert adapter.client.wait_ready(5.0)
            gateway.push_frame(
                _msg_frame(
                    "req-fail-1",
                    {
                        "msgid": "m-fail-1",
                        "chattype": "group",
                        "chatid": "wr-team",
                        "from": {"userid": "u-bob"},
                        "msgtype": "text",
                        "text": {"content": "@bot still working"},
                    },
                )
            )
            deadline = time.monotonic() + 5.0
            while not seen_turns and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 1
            assert "still working" in seen_turns[0][1]
    finally:
        adapter.stop()
        runner.join(timeout=5.0)
        mcp.stop()
        gateway.stop()
