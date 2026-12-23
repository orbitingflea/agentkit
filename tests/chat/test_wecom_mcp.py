"""Tests for WeCom Message MCP read client and history media/voice conversion."""

from __future__ import annotations

import base64
import http.server
import json
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from agentkit.chat._wecom_mcp import (
    HistoryMessage,
    WeComMsgMcpClient,
    format_history_text,
    save_history_media,
)


class _FakeMcpServer:
    """In-process Streamable HTTP MCP server emulating WeCom Message MCP."""

    def __init__(self) -> None:
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.files: dict[str, tuple[str, bytes]] = {}
        self.initialized_sessions: set[str] = set()
        self.fail_next_list = False
        self.expire_session_once = False
        self.sse_mode = False
        self.sse_emit_notification = False
        self.sse_keep_open = False
        self.always_has_more = False
        self.rotate_media_ids = False
        self.raw_file_content: dict[str, tuple[str, str]] = {}
        self.tool_call_count = 0
        self._media_seq = 0
        self._rotated_media: dict[str, str] = {}
        self._session_counter = 0
        self._valid_session = ""
        self._keep_open_release = threading.Event()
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
                            "result": {"protocolVersion": "2025-03-26"},
                        },
                        session_id=parent._valid_session,
                    )
                    return
                if method == "notifications/initialized":
                    if sid:
                        parent.initialized_sessions.add(sid)
                    self.send_response(202)
                    self.end_headers()
                    return
                if parent.expire_session_once and sid == parent._valid_session:
                    parent.expire_session_once = False
                    self.send_response(404)
                    self.end_headers()
                    return
                if sid not in parent.initialized_sessions:
                    self.send_response(400)
                    self.end_headers()
                    return
                params = req.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                parent.tool_call_count += 1
                if name == "chat_messages_list":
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
                            parent._format_message(m)
                            for m in parent.messages.get(chat_id, [])
                            if begin <= m["send_time"] <= end
                        ]
                        payload = {
                            "errcode": 0,
                            "errmsg": "ok",
                            "has_more": parent.always_has_more,
                            "next_cursor": "next" if parent.always_has_more else "",
                            "messages": matched,
                        }
                elif name == "message_files_get":
                    mid = args.get("media_id", "")
                    resolved_mid = parent._rotated_media.get(mid, mid)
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
                    self.wfile.write(
                        f"event: message\ndata: {json.dumps(obj)}\n\n".encode()
                    )
                    self.wfile.flush()
                    if parent.sse_keep_open:
                        parent._keep_open_release.wait(timeout=5.0)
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
        self._rotated_media[rotated] = media_id
        return rotated

    def _format_message(self, msg: dict[str, Any]) -> dict[str, Any]:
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
        self._keep_open_release.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def test_mcp_client_sse_json_mixed_and_secret_redaction(tmp_path: Path) -> None:
    mcp = _FakeMcpServer()
    mcp.sse_mode = True
    mcp.sse_emit_notification = True
    mcp.sse_keep_open = True
    mcp.expire_session_once = True
    mcp.messages["wr-1"] = [
        {
            "send_time": "2026-12-23 08:00:00",
            "userid": "u-alice",
            "user_name": "Alice",
            "msg_type": "text",
            "text": {"content": "hello team"},
        },
        {
            "send_time": "2026-12-23 08:00:05",
            "userid": "u-bob",
            "user_name": "Bob",
            "msg_type": "mixed",
            "mixed": {
                "msg_item": [
                    {"msg_type": "text", "text": {"content": "two photos"}},
                    {"msg_type": "image", "image": {"media_id": "mid-img-1"}},
                    {"msg_type": "image", "image": {"media_id": "mid-img-2"}},
                ]
            },
        },
    ]
    mcp.files["mid-img-1"] = ("one.jpg", b"jpg-one")
    mcp.files["mid-img-2"] = ("two.jpg", b"jpg-two")
    mcp.start()
    try:
        client = WeComMsgMcpClient(mcp.url)
        msgs = client.list_messages("wr-1", 1797980000, 1798020000)
        assert len(msgs) == 2
        assert format_history_text(msgs[0]) == "[Alice] hello team"
        assert msgs[1].media_ids == ("mid-img-1", "mid-img-2")
        saved = save_history_media(client, msgs[1], media_dir=tmp_path / "media")
        assert len(saved) == 2
        assert all(
            kind == "image" and detail.startswith("saved: ") for kind, detail in saved
        )

        mcp.sse_mode = False
        mcp.messages["wr-2"] = [
            {
                "send_time": "2026-12-23 08:01:00",
                "userid": "u-alice",
                "user_name": "Alice",
                "msg_type": "text",
                "text": {"content": "metadata: updated"},
            }
        ]
        json_msgs = client.list_messages("wr-2", 1797980000, 1798020000)
        assert len(json_msgs) == 1
        assert json_msgs[0].text == "metadata: updated"

        mcp.fail_next_list = True
        calls_before = mcp.tool_call_count
        with pytest.raises(RuntimeError) as exc_info:
            client.list_messages("wr-1", 1797980000, 1798020000)
        assert "secret-placeholder" not in str(exc_info.value)
        assert mcp.tool_call_count == calls_before + 1

        mcp.always_has_more = True
        with pytest.raises(RuntimeError, match="exceeded"):
            client.list_messages("wr-1", 1797980000, 1798020000)
        mcp.always_has_more = False

        mcp.raw_file_content["mid-bad-b64"] = ("bad.bin", "!!!not-base64!!!")
        with pytest.raises(ValueError):
            client.download_file("mid-bad-b64")
    finally:
        mcp.stop()


def test_save_history_media_voice_wav_and_write_error(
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
            media_ids=("mid-voice-1",),
        )

        def _fake_ffmpeg(
            cmd: list[str], **kwargs: Any
        ) -> subprocess.CompletedProcess[bytes]:
            Path(cmd[-1]).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)
        saved = save_history_media(client, msg, media_dir=tmp_path / "media")
        assert len(saved) == 1
        kind, detail = saved[0]
        assert kind == "voice"
        saved_path = Path(detail.removeprefix("saved: "))
        assert saved_path.suffix == ".wav"
        assert saved_path.exists()
        assert not saved_path.with_suffix(".amr").exists()

        def _missing_ffmpeg(*args: Any, **kwargs: Any) -> Any:
            raise FileNotFoundError("ffmpeg")

        monkeypatch.setattr(subprocess, "run", _missing_ffmpeg)
        repeat = save_history_media(client, msg, media_dir=tmp_path / "media")
        assert repeat[0][1].endswith(".amr")
        assert saved_path.exists()

        mcp.files["mid-amr-wav-name"] = ("misnamed.wav", b"#!AMR\nfake-amr-frames")
        misnamed_msg = HistoryMessage(
            send_time="2026-12-23 08:02:00",
            ts=1797984120,
            userid="u-alice",
            user_name="Alice",
            msg_type="voice",
            media_ids=("mid-amr-wav-name",),
        )
        kept = save_history_media(client, misnamed_msg, media_dir=tmp_path / "media")
        kept_path = Path(kept[0][1].removeprefix("saved: "))
        assert kept_path.exists()

        blocked_dir = tmp_path / "not-a-dir"
        blocked_dir.write_text("file", encoding="utf-8")
        failed = save_history_media(client, msg, media_dir=blocked_dir)
        assert len(failed) == 1
        assert failed[0][1].startswith("save failed:")
    finally:
        mcp.stop()
