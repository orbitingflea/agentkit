"""End-to-end tests for WeCom group history backfill, polling, and dedup."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from support.wecom import (
    FakeMcpServer,
    FakeWeComGateway,
    msg_frame,
    running_bridge,
    text_frame,
)

import agentkit.chat.wecom as wecom_mod
from agentkit.chat import Core, Router
from agentkit.chat._prompts import wecom_system_prompt
from agentkit.chat._wecom_history import WeComHistoryTracker
from agentkit.chat._wecom_mcp import _fmt_beijing
from agentkit.chat._wecom_wire import WeComHistoryPollConfig
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter


class _ManualMonoClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.tracker: WeComHistoryTracker | None = None

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
        if self.tracker is not None:
            self.tracker.notify()


def _install_manual_clock(monkeypatch: pytest.MonkeyPatch) -> _ManualMonoClock:
    clock = _ManualMonoClock()

    def _make_tracker(**kwargs: Any) -> WeComHistoryTracker:
        tracker = WeComHistoryTracker(mono_clock=clock, **kwargs)
        clock.tracker = tracker
        return tracker

    monkeypatch.setattr(wecom_mod, "WeComHistoryTracker", _make_tracker)
    return clock


def _wait_until(predicate: Callable[[], bool], timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _fake_ffmpeg(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
    Path(cmd[-1]).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    return subprocess.CompletedProcess(cmd, 0, b"", b"")


def test_wecom_adapter_backfill_poll_and_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = FakeWeComGateway()
    mcp = FakeMcpServer()
    gateway.start()
    mcp.start()
    clock = _install_manual_clock(monkeypatch)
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
    turn_cond = threading.Condition()

    def _on_turn(sid: str, text: str, env: Any) -> None:
        with turn_cond:
            seen_turns.append((sid, text))
            turn_cond.notify_all()

    def _wait_turns(expected: int, timeout: float = 15.0) -> bool:
        with turn_cond:
            return turn_cond.wait_for(
                lambda: len(seen_turns) >= expected, timeout=timeout
            )

    runtime = MockRuntime(on_turn=_on_turn)
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
        history_poll=WeComHistoryPollConfig(
            fast_interval=10.0,
            fast_window=900.0,
            slow_interval=30.0,
            slow_window=900.0,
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
            assert adapter.client.wait_ready(15.0)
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
            assert _wait_turns(1)
            assert len(seen_turns) == 1
            first_prompt = seen_turns[0][1]
            assert "[小李] 周末想去公园散步" in first_prompt
            assert "[u-bob] @bot 刚才聊了啥" in first_prompt
            assert first_prompt.count("刚才聊了啥") == 1

            mcp.messages["wr-team"].append(
                {
                    "send_time": _fmt_beijing(now_bj + 1),
                    "userid": "u-alice",
                    "user_name": "小李",
                    "msg_type": "voice",
                    "voice": {"media_id": "mid-follow-voice"},
                }
            )
            clock.advance(15.0)
            assert _wait_turns(2)
            assert len(seen_turns) == 2
            assert ".wav" in seen_turns[1][1]

            calls_after_expiry = mcp.list_call_count + 1
            clock.advance(1790.0)
            assert _wait_until(lambda: mcp.list_call_count == calls_after_expiry)
            mcp.messages["wr-team"].append(
                {
                    "send_time": _fmt_beijing(now_bj - 1),
                    "userid": "u-alice",
                    "user_name": "小李",
                    "msg_type": "text",
                    "text": {"content": "window expired chatter"},
                }
            )
            clock.advance(60.0)
            assert mcp.list_call_count == calls_after_expiry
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
            clock.advance(15.0)
            assert _wait_turns(3)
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
            assert _wait_turns(4)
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
    clock = _install_manual_clock(monkeypatch)
    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)

    late_ws_matched = threading.Event()
    orig_receive = WeComHistoryTracker.receive

    def _spy_receive(
        self: WeComHistoryTracker,
        chat_id: str,
        msg_type: str,
        raw_text: str,
        ts: int,
        **opts: Any,
    ) -> str | None:
        thread_id = orig_receive(self, chat_id, msg_type, raw_text, ts, **opts)
        if thread_id is None and "polled first" in raw_text:
            late_ws_matched.set()
        return thread_id

    monkeypatch.setattr(WeComHistoryTracker, "receive", _spy_receive)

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
    turn_cond = threading.Condition()

    def _on_turn(sid: str, text: str, env: Any) -> None:
        with turn_cond:
            seen_turns.append((sid, text))
            turn_cond.notify_all()

    def _wait_turns(expected: int, timeout: float = 15.0) -> bool:
        with turn_cond:
            return turn_cond.wait_for(
                lambda: len(seen_turns) >= expected, timeout=timeout
            )

    def _count(part: str) -> int:
        return sum(text.count(part) for _, text in seen_turns)

    def _run_extra_poll() -> None:
        calls = mcp.list_call_count
        clock.advance(15.0)
        assert _wait_until(lambda: mcp.list_call_count >= calls + 1)
        clock.advance(15.0)
        assert _wait_until(lambda: mcp.list_call_count >= calls + 2)

    runtime = MockRuntime(on_turn=_on_turn)
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
        history_poll=WeComHistoryPollConfig(
            fast_interval=10.0,
            fast_window=900.0,
            slow_interval=30.0,
            slow_window=900.0,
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
            assert adapter.client.wait_ready(15.0)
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
            assert _wait_turns(1)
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
            clock.advance(15.0)
            assert _wait_turns(2)
            _run_extra_poll()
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
            clock.advance(15.0)
            assert _wait_until(lambda: _count("[image] saved:") == 2)
            assert len(list((data_dir / "wecom_media").glob("*.jpg"))) == 2

            _run_extra_poll()
            assert _count("[image] saved:") == 2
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
            clock.advance(15.0)
            assert _wait_until(lambda: _count("polled first") == 1)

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
            assert late_ws_matched.wait(15.0)
            assert _count("polled first") == 1
    finally:
        adapter.stop()
        runner.join(timeout=5.0)
        mcp.stop()
        gateway.stop()


def test_slow_turn_of_one_group_delays_no_poll_of_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = FakeWeComGateway()
    mcp = FakeMcpServer()
    gateway.start()
    mcp.start()
    clock = _install_manual_clock(monkeypatch)
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
    )
    turns: list[str] = []
    slow_may_end = threading.Event()

    def on_turn(_sid: str, text: str, _env: Any) -> None:
        turns.append(text)
        if "slow follow-up" in text:
            slow_may_end.wait(15.0)

    def follow_up(group: str, text: str) -> None:
        mcp.messages[group] = [
            {
                "send_time": _fmt_beijing(time.time() + 2),
                "userid": "wo-alice",
                "user_name": "Alice",
                "msg_type": "text",
                "text": {"content": text},
            }
        ]
        clock.advance(15.0)
        assert _wait_until(lambda: any(text in turn for turn in turns), timeout=10.0)

    now = int(time.time())
    try:
        with running_bridge(adapter, tmp_path, on_turn):
            for idx, group in enumerate(("wr-a", "wr-b")):
                gateway.push_frame(
                    text_frame(f"m-{idx}", "@bot hi", user="alice", group=group, ts=now)
                )
                assert _wait_until(lambda want=idx + 1: len(turns) >= want)
            follow_up("wr-a", "slow follow-up")
            follow_up("wr-b", "quick follow-up")
            slow_may_end.set()
    finally:
        slow_may_end.set()
        mcp.stop()
        gateway.stop()


def test_poll_leaves_a_waiting_mention_and_its_quote_to_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = FakeWeComGateway()
    mcp = FakeMcpServer()
    gateway.start()
    mcp.start()
    clock = _install_manual_clock(monkeypatch)
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path,
        ws_url=gateway.url,
        msg_mcp_url=mcp.url,
    )
    turns: list[str] = []
    began, may_go_on, polled_other, queued = (threading.Event() for _ in range(4))
    real_poll = WeComHistoryTracker.poll

    def spy_poll(
        self: WeComHistoryTracker, chat_id: str, floor: int, store: Any
    ) -> str | None:
        thread_id = real_poll(self, chat_id, floor, store)
        if chat_id == "wr-b":
            polled_other.set()
        return thread_id

    real_parse = wecom_mod.parse_callback_message

    def spy_parse(body: Any) -> Any:
        if body.get("msgid") == "m-after-why":
            queued.set()
        return real_parse(body)

    monkeypatch.setattr(WeComHistoryTracker, "poll", spy_poll)
    monkeypatch.setattr(wecom_mod, "parse_callback_message", spy_parse)
    try:
        with running_bridge(
            adapter, tmp_path, lambda _sid, text, _env: turns.append(text)
        ) as (_, router):
            now = int(time.time())
            for idx, group in enumerate(("wr-a", "wr-b")):
                gateway.push_frame(
                    text_frame(f"m-{idx}", "@bot hi", user="bob", group=group, ts=now)
                )
                assert _wait_until(lambda want=idx + 1: len(turns) >= want)
            real_ingest = router.ingest_message

            def slow_ingest(project: str, key: str, text: str, **opts: Any) -> Any:
                if "slow question" in text:
                    began.set()
                    may_go_on.wait(15.0)
                return real_ingest(project, key, text, **opts)

            monkeypatch.setattr(router, "ingest_message", slow_ingest)
            gateway.push_frame(text_frame("m-slow", "slow question", user="alice"))
            assert began.wait(15.0)
            why = text_frame("m-why", "@bot why?", user="bob", group="wr-a", ts=now + 2)
            why["body"]["quote"] = {
                "msgtype": "text",
                "text": {"content": "rain today"},
            }
            mcp.messages["wr-a"] = [
                {
                    "send_time": _fmt_beijing(now + 2),
                    "userid": "wo-bob",
                    "user_name": "Bob",
                    "msg_type": "text",
                    "text": {"content": "@botwhy?"},
                }
            ]
            gateway.push_frame(why)
            gateway.push_frame(text_frame("m-after-why", "ok", user="alice"))
            assert queued.wait(15.0)
            clock.advance(15.0)
            assert polled_other.wait(15.0)
            may_go_on.set()
            assert _wait_until(lambda: any("why?" in turn for turn in turns))
            answers = [turn for turn in turns if "why?" in turn]
            assert len(answers) == 1
            assert 'replying to: "rain today"' in answers[0]
    finally:
        may_go_on.set()
        mcp.stop()
        gateway.stop()
