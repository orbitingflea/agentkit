"""Tests for WeCom Message MCP read client and history media/voice conversion."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from _wecom_fakes import FakeMcpServer

from agentkit.chat._wecom_mcp import (
    HistoryMessage,
    WeComMsgMcpClient,
    format_history_text,
    save_history_media,
)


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

        blocked_dir = tmp_path / "not-a-dir"
        blocked_dir.write_text("file", encoding="utf-8")
        failed = save_history_media(client, msg, media_dir=blocked_dir)
        assert len(failed) == 1
        assert failed[0][1].startswith("save failed:")
    finally:
        mcp.stop()
