"""Tests for WeCom group history backfill, active-window polling, and adapter wiring."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from test_wecom import _FakeWeComGateway, _msg_frame
from test_wecom_mcp import _FakeMcpServer

from agentkit.chat import Core, Router
from agentkit.chat._prompts import wecom_system_prompt
from agentkit.chat._wecom_history import WeComHistoryTracker
from agentkit.chat._wecom_mcp import WeComMsgMcpClient, _fmt_beijing
from agentkit.chat._wecom_wire import (
    ENV_WECOM_MSG_MCP_URL,
    WeComHistoryPollConfig,
    load_config,
)
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter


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


def test_tracker_window_fairness_lookback_and_nontext_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
            lookback_days=1,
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
        mono_now[0] = 101.0
        tracker.touch_active("wr-2")

        mono_now[0] = 120.0
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        assert tracker._groups["wr-1"].next_poll_at == 130.0
        mono_now[0] = 135.0
        assert tracker.wait_for_due_group(stopped) == "wr-2"

        mono_now[0] = 1000.0
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        assert tracker._groups["wr-1"].next_poll_at == 1030.0

        mono_now[0] = 1870.0
        assert tracker.wait_for_due_group(stopped) == "wr-2"
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        assert tracker._groups["wr-1"].active_since is None

        mcp.messages["wr-1"] = [
            {
                "send_time": "2026-12-23 08:00:00",
                "userid": "u-bob",
                "user_name": "Bob",
                "msg_type": "text",
                "text": {"content": "morning check"},
            },
            {
                "send_time": "2026-12-23 08:00:05",
                "userid": "u-alice",
                "user_name": "Alice",
                "msg_type": "image",
                "image": {"media_id": "mid-img-ws"},
            },
        ]
        tracker.record_ws_group_message("wr-1", "image", "", 1797984005)
        msgs, _ = tracker.fetch_new("wr-1")
        assert len(msgs) == 1
        assert msgs[0].text == "morning check"

        mcp.messages["wr-1"].append(
            {
                "send_time": "2026-12-23 08:00:10",
                "userid": "u-alice",
                "user_name": "Alice",
                "msg_type": "image",
                "image": {"media_id": "mid-img-second"},
            }
        )
        second_msgs, cursor_ts2 = tracker.fetch_new("wr-1")
        assert any(m.media_ids == ("mid-img-second",) for m in second_msgs)
        for m in second_msgs:
            tracker.mark_delivered("wr-1", m)
        tracker.advance_cursor("wr-1", cursor_ts2)
        assert state_file.exists()

        reloaded_same_time = WeComHistoryTracker(
            client=client,
            state_path=state_file,
            config=cfg,
            wall_clock=lambda: wall_now[0],
            mono_clock=lambda: mono_now[0],
        )
        after_restart, _ = reloaded_same_time.fetch_new("wr-1")
        assert not any(m.media_ids == ("mid-img-ws",) for m in after_restart)

        assert tracker.consume_recent_history_match("wr-1", "image", "", 1797984010)
        assert not tracker.consume_recent_history_match("wr-1", "image", "", 1797984010)

        wall_now[0] += 14 * 86400
        reloaded = WeComHistoryTracker(
            client=client,
            state_path=state_file,
            config=cfg,
            wall_clock=lambda: wall_now[0],
            mono_clock=lambda: mono_now[0],
        )
        later_msgs, _ = reloaded.fetch_new("wr-1")
        assert later_msgs == []
        reloaded.touch_active("wr-empty", wall_ts=int(wall_now[0]))
        assert reloaded.active_since_wall("wr-empty") == int(wall_now[0])
        assert reloaded._groups["wr-empty"].cursor_ts is None

        seen_spans: list[int] = []
        orig_list = client.list_messages

        def _capture_list(chat_id: str, begin_ts: int, end_ts: int) -> Any:
            seen_spans.append(end_ts - begin_ts)
            return orig_list(chat_id, begin_ts, end_ts)

        monkeypatch.setattr(client, "list_messages", _capture_list)
        seven_day = WeComHistoryTracker(
            client=client,
            state_path=tmp_path / "seven.json",
            config=WeComHistoryPollConfig(lookback_days=7),
            wall_clock=lambda: wall_now[0],
            mono_clock=lambda: mono_now[0],
        )
        seven_day.fetch_new("wr-fresh")
        assert seen_spans == [7 * 86400]
    finally:
        mcp.stop()


def test_wecom_adapter_backfill_poll_and_resilience(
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
            first_prompt = seen_turns[0][1]
            assert "[小李] 周末想去公园散步" in first_prompt
            assert "[u-bob] @bot 刚才聊了啥" in first_prompt
            assert first_prompt.count("刚才聊了啥") == 1

            assert adapter._history is not None
            before_poll_active = adapter._history._groups["wr-team"].active_since
            assert before_poll_active is not None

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
            assert (
                adapter._history._groups["wr-team"].active_since == before_poll_active
            )

            proj = adapter.chat_project("group", "wr-team")
            core.post(proj, "wr-team", "收到，马上处理")
            after_reply_active = adapter._history._groups["wr-team"].active_since
            assert after_reply_active is not None
            assert after_reply_active > before_poll_active

            mcp.fail_next_list = True
            gateway.push_frame(
                _msg_frame(
                    "req-fail-1",
                    {
                        "msgid": "m-fail-1",
                        "chattype": "group",
                        "chatid": "wr-team",
                        "from": {"userid": "u-bob"},
                        "msgtype": "text",
                        "create_time": int(now_bj + 2),
                        "text": {"content": "@bot still working"},
                    },
                )
            )
            deadline = time.monotonic() + 5.0
            while len(seen_turns) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(seen_turns) == 3
            assert "still working" in seen_turns[2][1]
    finally:
        adapter.stop()
        runner.join(timeout=5.0)
        mcp.stop()
        gateway.stop()


def test_rotating_media_ids_and_cross_namespace_ws_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = _FakeWeComGateway()
    mcp = _FakeMcpServer()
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
                _msg_frame(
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
                _msg_frame(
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


def test_ws_dedup_tight_media_window_and_allowlist_before_matching(
    tmp_path: Path,
) -> None:
    mcp = _FakeMcpServer()
    mcp.start()
    wall_now = [1797984060.0]
    try:
        client = WeComMsgMcpClient(mcp.url)
        tracker = WeComHistoryTracker(
            client=client,
            state_path=tmp_path / "state.json",
            config=WeComHistoryPollConfig(lookback_days=1),
            wall_clock=lambda: wall_now[0],
        )
        mcp.messages["wr-1"] = [
            {
                "send_time": "2026-12-23 08:00:00",
                "userid": "wo-open-alice",
                "user_name": "Alice",
                "msg_type": "image",
                "image": {"media_id": "mid-alice-img"},
            },
        ]
        tracker.record_ws_group_message("wr-1", "image", "", 1797984010)
        fresh, _ = tracker.fetch_new("wr-1")
        assert [m.userid for m in fresh] == ["wo-open-alice"]
        tracker.mark_delivered("wr-1", fresh[0])
        assert not tracker.consume_recent_history_match("wr-1", "image", "", 1797984010)

        mcp.messages["wr-1"].extend(
            [
                {
                    "send_time": "2026-12-23 08:00:08",
                    "userid": "wo-open-alice",
                    "user_name": "Alice",
                    "msg_type": "image",
                    "image": {"media_id": "mid-alice-img-2"},
                },
                {
                    "send_time": "2026-12-23 08:00:10",
                    "userid": "wo-open-bob",
                    "user_name": "Bob",
                    "msg_type": "image",
                    "image": {"media_id": "mid-bob-img"},
                },
            ]
        )
        fresh_close, _ = tracker.fetch_new("wr-1")
        assert [m.userid for m in fresh_close] == ["wo-open-alice"]

        mcp.messages["wr-2"] = [
            {
                "send_time": "2026-12-23 08:00:20",
                "userid": "wo-open-mallory",
                "user_name": "Mallory",
                "msg_type": "text",
                "text": {"content": "@bot hello"},
            },
            {
                "send_time": "2026-12-23 08:00:20",
                "userid": "wo-open-bob",
                "user_name": "Bob",
                "msg_type": "text",
                "text": {"content": "@bot hello"},
            },
        ]
        tracker.record_ws_group_message("wr-2", "text", "@bot hello", 1797984020)
        fresh_allowed, _ = tracker.fetch_new("wr-2", allowed_user_ids={"wo-open-bob"})
        assert fresh_allowed == []
        assert not tracker.consume_recent_history_match(
            "wr-2", "text", "@bot hello", 1797984020
        )
        again, _ = tracker.fetch_new("wr-2", allowed_user_ids={"wo-open-bob"})
        assert again == []
    finally:
        mcp.stop()
