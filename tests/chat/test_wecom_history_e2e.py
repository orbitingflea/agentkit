"""End-to-end tests for WeCom group history backfill, polling, and dedup."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from _wecom_fakes import FakeMcpServer, FakeWeComGateway, msg_frame

from agentkit.chat import Core, Router
from agentkit.chat._prompts import wecom_system_prompt
from agentkit.chat._wecom_mcp import _fmt_beijing
from agentkit.chat._wecom_wire import WeComHistoryPollConfig
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter


def test_wecom_adapter_backfill_poll_and_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = FakeWeComGateway()
    mcp = FakeMcpServer()
    gateway.start()
    mcp.start()

    def _fake_ffmpeg(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        Path(cmd[-1]).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)

    now_bj = time.time()
    mcp.messages["wr-team"] = [
        {
            "send_time": _fmt_beijing(now_bj - 20),
            "userid": "u-alice",
            "user_name": "小李",
            "msg_type": "text",
            "text": {"content": "周末想去公园散步"},
        },
        {
            "send_time": _fmt_beijing(now_bj - 5),
            "userid": "u-bob",
            "user_name": "小王",
            "msg_type": "text",
            "text": {"content": "@bot刚才聊了啥"},
        },
    ]
    mcp.files["mid-follow-voice"] = ("follow.amr", b"#!AMR\nvoice-payload")

    data_dir = tmp_path / "data"
    seen_turns: list[tuple[str, str]] = []
    runtime = MockRuntime(on_turn=lambda sid, text, env: seen_turns.append((sid, text)))
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
        history_poll=WeComHistoryPollConfig(
            fast_interval=0.1,
            fast_window=0.45,
            slow_interval=0.15,
            slow_window=0.15,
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
                msg_frame(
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
            first_prompt = seen_turns[0][1]
            assert "[小李] 周末想去公园散步" in first_prompt
            assert "[u-bob] @bot 刚才聊了啥" in first_prompt
            assert first_prompt.count("刚才聊了啥") == 1

            time.sleep(0.25)
            mcp.messages["wr-team"].append(
                {
                    "send_time": _fmt_beijing(now_bj + 1),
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
            assert ".wav" in seen_turns[1][1]

            time.sleep(0.35)
            mcp.messages["wr-team"].append(
                {
                    "send_time": _fmt_beijing(now_bj - 1),
                    "userid": "u-alice",
                    "user_name": "小李",
                    "msg_type": "text",
                    "text": {"content": "window expired chatter"},
                }
            )
            time.sleep(0.2)
            assert len(seen_turns) == 2

            proj = adapter.chat_project("group", "wr-team")
            mcp.messages["wr-team"].append(
                {
                    "send_time": _fmt_beijing(time.time() + 2),
                    "userid": "u-alice",
                    "user_name": "小李",
                    "msg_type": "text",
                    "text": {"content": "after bot reply"},
                }
            )
            core.post(proj, "wr-team", "收到，马上处理")
            deadline = time.monotonic() + 5.0
            while len(seen_turns) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 3
            assert "after bot reply" in seen_turns[2][1]

            mcp.fail_next_list = True
            gateway.push_frame(
                msg_frame(
                    "req-fail-1",
                    {
                        "msgid": "m-fail-1",
                        "chattype": "group",
                        "chatid": "wr-team",
                        "from": {"userid": "u-bob"},
                        "msgtype": "text",
                        "create_time": int(time.time() + 2),
                        "text": {"content": "@bot still working"},
                    },
                )
            )
            deadline = time.monotonic() + 5.0
            while len(seen_turns) < 4 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 4
            assert "still working" in seen_turns[3][1]
    finally:
        adapter.stop()
        runner.join(timeout=5.0)
        mcp.stop()
        gateway.stop()


def test_rotating_media_ids_and_cross_namespace_ws_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = FakeWeComGateway()
    mcp = FakeMcpServer()
    mcp.rotate_media_ids = True
    gateway.start()
    mcp.start()

    def _fake_ffmpeg(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        Path(cmd[-1]).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)

    now_bj = time.time()
    voice_ts = _fmt_beijing(now_bj - 8)
    at_ts = _fmt_beijing(now_bj - 3)
    mcp.messages["wr-team-dedup"] = [
        {
            "send_time": voice_ts,
            "userid": "wo-open-alice",
            "user_name": "Alice",
            "msg_type": "voice",
            "voice": {"media_id": "mid-voice-1"},
        },
        {
            "send_time": at_ts,
            "userid": "wo-open-bob",
            "user_name": "Bob",
            "msg_type": "text",
            "text": {"content": "@botcheck status"},
        },
    ]
    mcp.files["mid-voice-1"] = ("voice.amr", b"#!AMR\nvoice-one")
    mcp.files["mid-voice-2"] = ("voice2.amr", b"#!AMR\nvoice-two")
    mcp.files["mid-img-a"] = ("a.jpg", b"jpg-a")
    mcp.files["mid-img-b"] = ("b.jpg", b"jpg-b")

    data_dir = tmp_path / "data"
    seen_turns: list[tuple[str, str]] = []
    runtime = MockRuntime(on_turn=lambda sid, text, env: seen_turns.append((sid, text)))
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
        history_poll=WeComHistoryPollConfig(
            fast_interval=0.1,
            fast_window=3.0,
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
                msg_frame(
                    "req-at-open-id",
                    {
                        "msgid": "m-at-open-id",
                        "chattype": "group",
                        "chatid": "wr-team-dedup",
                        "from": {"userid": "corp-bob"},
                        "msgtype": "text",
                        "create_time": int(now_bj - 3),
                        "text": {"content": "@bot check status"},
                    },
                )
            )
            deadline = time.monotonic() + 5.0
            while not seen_turns and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 1
            assert "[Alice]" in seen_turns[0][1]
            assert ".wav" in seen_turns[0][1]
            assert seen_turns[0][1].count("check status") == 1

            mcp.messages["wr-team-dedup"].append(
                {
                    "send_time": _fmt_beijing(now_bj + 1),
                    "userid": "wo-open-alice",
                    "user_name": "Alice",
                    "msg_type": "voice",
                    "voice": {"media_id": "mid-voice-2"},
                }
            )
            deadline = time.monotonic() + 5.0
            while len(seen_turns) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 2
            time.sleep(0.35)
            assert len(seen_turns) == 2
            assert len(list((data_dir / "wecom_media").glob("*.wav"))) == 2

            same_sec_img_ts = _fmt_beijing(now_bj + 2)
            mcp.messages["wr-team-dedup"].extend(
                [
                    {
                        "send_time": same_sec_img_ts,
                        "userid": "wo-open-alice",
                        "user_name": "Alice",
                        "msg_type": "image",
                        "image": {"media_id": "mid-img-a"},
                    },
                    {
                        "send_time": same_sec_img_ts,
                        "userid": "wo-open-alice",
                        "user_name": "Alice",
                        "msg_type": "image",
                        "image": {"media_id": "mid-img-b"},
                    },
                ]
            )
            deadline = time.monotonic() + 5.0
            while len(seen_turns) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 3
            assert seen_turns[2][1].count("[image] saved:") == 2
            assert len(list((data_dir / "wecom_media").glob("*.jpg"))) == 2

            time.sleep(0.35)
            assert len(seen_turns) == 3
            assert len(list((data_dir / "wecom_media").glob("*.jpg"))) == 2

            polled_at_ts = int(now_bj + 3)
            mcp.messages["wr-team-dedup"].append(
                {
                    "send_time": _fmt_beijing(polled_at_ts),
                    "userid": "wo-open-bob",
                    "user_name": "Bob",
                    "msg_type": "text",
                    "text": {"content": "@botpolled first"},
                }
            )
            deadline = time.monotonic() + 5.0
            while len(seen_turns) < 4 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 4
            assert "polled first" in seen_turns[3][1]

            gateway.push_frame(
                msg_frame(
                    "req-late-ws",
                    {
                        "msgid": "m-late-ws",
                        "chattype": "group",
                        "chatid": "wr-team-dedup",
                        "from": {"userid": "corp-bob"},
                        "msgtype": "text",
                        "create_time": polled_at_ts,
                        "text": {"content": "@bot polled first"},
                    },
                )
            )
            time.sleep(0.35)
            assert len(seen_turns) == 4
    finally:
        adapter.stop()
        runner.join(timeout=5.0)
        mcp.stop()
        gateway.stop()
