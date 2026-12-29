"""Read-only snapshots through the T3 bridge and chat CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from support.chat import RecordingAdapter, chat
from support.cli import run_t3_cli

from agentkit.chat import MockRuntime
from agentkit.chat._router_core import DeliveryCore
from agentkit.chat._rpc import IPCError, send_command
from agentkit.chat._types import Thread, ThreadLog
from agentkit.chat.t3code import T3Bridge


def test_feed_mirrors_live_replies_without_posting_or_subscribing(
    tmp_path: Path, sock: Path
) -> None:
    adapter = RecordingAdapter()
    with (
        chat(tmp_path, adapter, MockRuntime()) as (core, router),
        T3Bridge(router, socket_path=sock) as bridge,
    ):
        router.on_message("p1", "meeting", "question", title="Draft")
        thread = core.resolve_thread("meeting")[1]
        core.post("p1", "meeting", "first")
        mid = core.post("p1", "meeting", "initial")
        core.edit("p1", "meeting", mid, "修改\n$y=x$")
        core.delete("p1", "meeting", core.post("p1", "meeting", "removed"))
        core.receive("p1", "meeting", "next question")
        reply = core.list_messages("p1", "meeting")[-2]
        router.set_session_busy("sess-1", True)
        before = router.subscribers_of(thread.id)
        cli = ["--socket", str(sock), "feed"]
        result = run_t3_cli(
            [
                *cli,
                "--thread",
                "meeting",
                "--channel",
                "p1",
                "--role",
                "agent",
                "--limit",
                "1",
            ],
            thread_id=None,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {
            "thread_id": thread.id,
            "title": "Draft",
            "status": "open",
            "busy": True,
            "messages": [
                {"id": mid, "role": "agent", "text": "修改\n$y=x$", "ts": reply.ts}
            ],
        }
        router.set_session_busy("sess-1", False)
        core.update_thread("p1", "meeting", status="done")
        feed = send_command(bridge.socket_path, "viewer", "feed", {"thread": thread.id})
        assert feed["busy"] is False and feed["status"] == "done"
        assert [m["text"] for m in feed["messages"]] == [
            "question",
            "first",
            "修改\n$y=x$",
            "next question",
        ]
        assert json.loads(run_t3_cli(cli, thread_id="sess-1").stdout) == feed
        assert router.subscribers_of(thread.id) == before
        assert len(adapter.messages) == 2


def test_feed_tracks_start_and_turn_only_for_its_thread(tmp_path: Path) -> None:
    seen = []

    def observe() -> None:
        seen.append(
            [
                router.dispatch_command(None, "feed", {"thread": key})["busy"]
                for key in ("one", "two")
            ]
        )

    class Runtime(MockRuntime):
        def start(self, system_prompt: str) -> str:
            observe()
            return super().start(system_prompt)

    with chat(tmp_path, RecordingAdapter(), Runtime(lambda *_: observe())) as (
        core,
        router,
    ):
        core.ensure_thread("p1", "two")
        router.on_message("p1", "one", "question")
        observe()
        assert seen == [[True, False], [True, False], [False, False]]


def test_feed_does_not_show_idle_before_the_final_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "meeting", "question")
        router.set_session_busy("sess-1", True)
        read_snapshot = core.thread_snapshot

        def finish_after_read(project: str, thread_id: str) -> tuple[Thread, ThreadLog]:
            snapshot = read_snapshot(project, thread_id)
            core.post("p1", "meeting", "final")
            router.set_session_busy("sess-1", False)
            return snapshot

        with monkeypatch.context() as patch:
            patch.setattr(core, "thread_snapshot", finish_after_read)
            view = router.dispatch_command("sess-1", "feed", {"role": "agent"})
            assert view["busy"] or view["messages"]
        view = router.dispatch_command("sess-1", "feed", {"role": "agent"})
        assert not view["busy"] and view["messages"][0]["text"] == "final"


def test_feed_returns_consistent_status_when_thread_reopens_mid_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router):
        core.receive("p1", "meeting", "initial")
        core.update_thread("p1", "meeting", status="done")
        real_busy = router.thread_busy

        def reopen_during_busy(thread_id: str) -> bool:
            busy = real_busy(thread_id)
            core.receive("p1", "meeting", "reopened")
            return busy

        with monkeypatch.context() as patch:
            patch.setattr(router, "thread_busy", reopen_during_busy)
            view = router.dispatch_command("", "feed", {"thread": "meeting"})
        assert view["status"] == "open"
        assert [m["text"] for m in view["messages"]] == ["initial", "reopened"]


def test_thread_busy_queries_status_and_rows_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_ask = DeliveryCore.ask
    forbid = False

    def guarded_ask(self: DeliveryCore, *args: Any, **kwargs: Any) -> list[str]:
        if forbid and args and args[0] in ("status", "rows"):
            raise AssertionError("thread_busy must not split queries across ask()")
        return real_ask(self, *args, **kwargs)

    monkeypatch.setattr(DeliveryCore, "ask", guarded_ask)
    with chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "meeting", "question")
        thread = core.find_thread_by_key("p1", "meeting")
        assert thread is not None
        router.set_session_busy("sess-1", True)
        forbid = True
        try:
            assert router.thread_busy(thread.id) is True
        finally:
            forbid = False


def test_feed_requires_one_target_valid_role_and_positive_limit(
    tmp_path: Path, sock: Path
) -> None:
    with (
        chat(tmp_path, RecordingAdapter(), MockRuntime()) as (core, router),
        T3Bridge(router, socket_path=sock) as bridge,
    ):
        core.ensure_thread("p1", "one")
        core.ensure_thread("p1", "two")
        router.subscribe("s", "one")
        router.subscribe("s", "two")
        for caller in ("", "s"):
            with pytest.raises(IPCError, match="feed needs --thread"):
                send_command(bridge.socket_path, caller, "feed", {})
        for field, value in (("role", "user"), ("limit", 0), ("limit", True)):
            with pytest.raises(IPCError, match=field):
                send_command(
                    bridge.socket_path, "", "feed", {"thread": "one", field: value}
                )
