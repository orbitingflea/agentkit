"""Tests for WeCom Message MCP read client and history media/voice conversion."""

from __future__ import annotations

import http.server
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
from support.wecom import FakeMcpServer

from agentkit.chat._wecom_mcp import (
    HistoryMessage,
    WeComMsgMcpClient,
    _fmt_beijing,
    format_history_text,
    save_history_media,
)
from agentkit.chat._wecom_wire import parse_callback_message


def test_mcp_client_sse_json_mixed_and_secret_redaction(tmp_path: Path) -> None:
    mcp = FakeMcpServer()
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
    mcp = FakeMcpServer()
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
        assert kept_path.suffix == ".amr"

        blocked_dir = tmp_path / "not-a-dir"
        blocked_dir.write_text("file", encoding="utf-8")
        failed = save_history_media(client, msg, media_dir=blocked_dir)
        assert len(failed) == 1
        assert failed[0][1].startswith("save failed:")
    finally:
        mcp.stop()


def test_save_history_media_misnamed_wav_preserves_prior_wav_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp = FakeMcpServer()
    mcp.files["mid-amr-wav"] = ("misnamed.wav", b"#!AMR\nfake-amr-frames")
    mcp.start()
    try:
        client = WeComMsgMcpClient(mcp.url)
        msg = HistoryMessage(
            send_time="2026-12-23 08:02:00",
            ts=1797984120,
            userid="u-alice",
            user_name="Alice",
            msg_type="voice",
            media_ids=("mid-amr-wav",),
        )
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "

        def _fake_ffmpeg(
            cmd: list[str], **kwargs: Any
        ) -> subprocess.CompletedProcess[bytes]:
            Path(cmd[-1]).write_bytes(wav_bytes)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)
        first = save_history_media(client, msg, media_dir=tmp_path / "media")
        wav_path = Path(first[0][1].removeprefix("saved: "))
        assert wav_path.suffix == ".wav"
        assert wav_path.read_bytes() == wav_bytes

        def _failing_ffmpeg(
            cmd: list[str], **kwargs: Any
        ) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(cmd, 1, b"", b"boom")

        monkeypatch.setattr(subprocess, "run", _failing_ffmpeg)
        second = save_history_media(client, msg, media_dir=tmp_path / "media")
        fallback_path = Path(second[0][1].removeprefix("saved: "))
        assert fallback_path.suffix == ".amr"
        assert fallback_path.read_bytes() == b"#!AMR\nfake-amr-frames"
        assert wav_path.read_bytes() == wav_bytes
    finally:
        mcp.stop()


def test_mcp_client_protocol_hardening_and_redirect_rejection() -> None:
    sink_hits: list[tuple[str, str, str | None]] = []

    class _SinkHandler(http.server.BaseHTTPRequestHandler):
        def _record(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            sink_hits.append(
                (self.command, self.path, self.headers.get("Mcp-Session-Id"))
            )
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            self._record()

        def do_POST(self) -> None:
            self._record()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    sink = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SinkHandler)
    sink_port = sink.server_address[1]
    sink_thread = threading.Thread(target=sink.serve_forever, daemon=True)
    sink_thread.start()

    mcp = FakeMcpServer()
    mcp.sse_mode = True
    mcp.sse_emit_server_request = True
    target_ts = 1797984060
    mcp.messages["wr-1"] = [
        {
            "send_time": _fmt_beijing(target_ts - 1),
            "userid": "u-alice",
            "user_name": "Alice",
            "msg_type": "text",
            "text": {"content": "before"},
        },
        {
            "send_time": _fmt_beijing(target_ts),
            "userid": "u-alice",
            "user_name": "Alice",
            "msg_type": "text",
            "text": {"content": "exact"},
        },
        {
            "send_time": _fmt_beijing(target_ts + 1),
            "userid": "u-alice",
            "user_name": "Alice",
            "msg_type": "text",
            "text": {"content": "after"},
        },
    ]
    mcp.start()
    try:
        client = WeComMsgMcpClient(mcp.url)
        exact = client.list_messages("wr-1", target_ts, target_ts)
        assert [m.text for m in exact] == ["exact"]

        with pytest.raises(ValueError, match="end_ts"):
            client.list_messages("wr-1", target_ts + 1, target_ts)

        mcp.sse_mode = False
        mcp.sse_emit_server_request = False
        for bad_cursor in ("", None, 123):
            mcp.always_has_more = True
            mcp.has_more_cursor = bad_cursor
            with pytest.raises(RuntimeError, match="next_cursor"):
                client.list_messages("wr-1", target_ts, target_ts)
        mcp.always_has_more = False

        mcp.redirect_to = f"http://127.0.0.1:{sink_port}/steal"
        with pytest.raises(RuntimeError, match="HTTP 302"):
            client.list_messages("wr-1", target_ts, target_ts)
        assert sink_hits == []
        mcp.redirect_to = ""

        mcp.assign_session_id = False
        mcp.initialize_count = 0
        stateless = WeComMsgMcpClient(mcp.url)
        stateless.list_messages("wr-1", target_ts, target_ts)
        stateless.list_messages("wr-1", target_ts, target_ts)
        assert mcp.initialize_count == 1
    finally:
        mcp.stop()
        sink.shutdown()
        sink.server_close()
        sink_thread.join(timeout=5.0)


def test_voice_text_is_equal_in_callback_and_history() -> None:
    mcp = FakeMcpServer()
    mcp.messages["wr-1"] = [
        {
            "send_time": _fmt_beijing(1797984000),
            "userid": "u-bob",
            "user_name": "Bob",
            "msg_type": "voice",
            "voice": {"media_id": "mid-1", "content": "rain today"},
        }
    ]
    mcp.start()
    try:
        (copy,) = WeComMsgMcpClient(mcp.url).list_messages(
            "wr-1", 1797984000, 1797984060
        )
    finally:
        mcp.stop()
    callback = parse_callback_message(
        {
            "msgid": "m1",
            "chattype": "group",
            "chatid": "wr-1",
            "from": {"userid": "bob"},
            "msgtype": "voice",
            "voice": {"content": "rain today"},
        }
    )
    assert callback is not None
    assert (callback.msgtype, callback.text) == (copy.msg_type, copy.text)
