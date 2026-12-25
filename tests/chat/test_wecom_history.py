"""Tests for WeCom group history backfill, active-window polling, and adapter wiring."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from support.wecom import FakeMcpServer

from agentkit.chat._wecom_cli import load_config
from agentkit.chat._wecom_history import WeComHistoryTracker
from agentkit.chat._wecom_mcp import WeComMsgMcpClient, _fmt_beijing
from agentkit.chat._wecom_wire import (
    ENV_WECOM_MSG_MCP_URL,
    WeComHistoryPollConfig,
)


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
    mcp = FakeMcpServer()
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
        mono_now[0] = 135.0
        assert tracker.wait_for_due_group(stopped) == "wr-2"

        mono_now[0] = 1000.0
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        mono_now[0] = 1015.0
        tracker.touch_active("wr-3")
        mono_now[0] = 1030.0
        assert tracker.wait_for_due_group(stopped) == "wr-2"
        assert tracker.wait_for_due_group(stopped) == "wr-3"
        assert tracker.wait_for_due_group(stopped) == "wr-1"

        mono_now[0] = 1870.0
        assert tracker.wait_for_due_group(stopped) == "wr-3"
        assert tracker.wait_for_due_group(stopped) == "wr-1"
        assert tracker.wait_for_due_group(stopped) == "wr-2"
        assert tracker.active_since_wall("wr-1") is None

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
        mcp.messages["wr-empty"] = [
            {
                "send_time": _fmt_beijing(wall_now[0] - 3600),
                "userid": "u-bob",
                "user_name": "Bob",
                "msg_type": "text",
                "text": {"content": "earlier context"},
            }
        ]
        empty_msgs, _ = reloaded.fetch_new("wr-empty")
        assert [m.text for m in empty_msgs] == ["earlier context"]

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


def test_ws_dedup_tight_media_window_and_allowlist_before_matching(
    tmp_path: Path,
) -> None:
    mcp = FakeMcpServer()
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
