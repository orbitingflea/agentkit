"""End-to-end tests for T3 dispatch-to-watcher busy handoff in `Router.thread_busy` and `feed`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from support.chat import RecordingAdapter, chat
from support.t3_server import (
    SYNCED,
    FakeT3,
    busy_of,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
)

from agentkit.chat.t3code import T3Bridge, T3FailureWatcher


def _seq_for(fake: FakeT3, command_type: str, index: int = -1) -> int:
    cmd = fake.commands(command_type)[index]
    return int(fake.receipts[cmd["commandId"]]["value"]["sequence"])


def test_feed_stays_busy_after_t3_dispatch_until_watcher_observes_shell_state(
    fake: FakeT3, tmp_path: Path, sock: Path
) -> None:
    adapter = RecordingAdapter()
    runtime = make_t3_runtime(fake)
    with (
        chat(tmp_path, adapter, runtime) as (core, router),
        T3Bridge(router, socket_path=sock),
        T3FailureWatcher(router, runtime, settle_delay=0.0, reconnect_delays=(0.0,)),
    ):
        fake.wait_for(lambda: len(fake.shell_payloads) == 1)
        fake.shell_send(shell_snapshot(0), SYNCED)

        router.on_message("p1", "meeting", "question")
        assert router.snapshot().active_sessions == frozenset()
        t3_sid = fake.commands("thread.create")[0]["threadId"]
        create_seq = _seq_for(fake, "thread.create", 0)
        dispatch_seq = _seq_for(fake, "message.dispatch", 0)
        assert create_seq < dispatch_seq

        view = router.dispatch_command(
            "", "feed", {"thread": "meeting", "role": "agent"}
        )
        assert view["busy"] is True
        assert view["messages"] == []
        assert adapter.busy == []

        fake.shell_send(shell_updated(shell_thread(t3_sid, status="idle"), create_seq))
        view = router.dispatch_command(
            "", "feed", {"thread": "meeting", "role": "agent"}
        )
        assert view["busy"] is True
        assert view["messages"] == []

        fake.shell_send(
            shell_updated(
                shell_thread("other-t3-thread", status="idle"), dispatch_seq + 10
            )
        )
        view = router.dispatch_command(
            "", "feed", {"thread": "meeting", "role": "agent"}
        )
        assert view["busy"] is True

        fake.shell_send(
            shell_updated(shell_thread(t3_sid, status="running"), dispatch_seq)
        )
        assert busy_of(adapter, 1) == [("meeting", True)]
        view = router.dispatch_command(
            "", "feed", {"thread": "meeting", "role": "agent"}
        )
        assert view["busy"] is True

        core.post("p1", "meeting", "final reply")
        fake.shell_send(
            shell_updated(shell_thread(t3_sid, status="completed"), dispatch_seq + 1)
        )
        assert busy_of(adapter, 2) == [("meeting", True), ("meeting", False)]
        view = router.dispatch_command(
            "", "feed", {"thread": "meeting", "role": "agent"}
        )
        assert view["busy"] is False
        assert [m["text"] for m in view["messages"]] == ["final reply"]


@pytest.mark.parametrize(
    "terminal_thread",
    [
        {"status": "completed"},
        {"status": "idle"},
        {"status": "failed"},
        {"status": "waiting", "pendingRuntimeRequest": {"requestId": "req-1"}},
    ],
)
def test_coalesced_non_busy_shell_update_clears_pending_without_typing(
    fake: FakeT3, tmp_path: Path, terminal_thread: dict[str, Any]
) -> None:
    adapter = RecordingAdapter()
    runtime = make_t3_runtime(fake)
    with (
        chat(tmp_path, adapter, runtime) as (_, router),
        T3FailureWatcher(router, runtime, settle_delay=60.0, reconnect_delays=(0.0,)),
    ):
        fake.wait_for(lambda: len(fake.shell_payloads) == 1)
        fake.shell_send(shell_snapshot(0), SYNCED)

        router.on_message("p1", "meeting", "question")
        t3_sid = fake.commands("thread.create")[0]["threadId"]
        dispatch_seq = _seq_for(fake, "message.dispatch", 0)
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is True
        )

        fake.shell_send(
            shell_updated(shell_thread(t3_sid, **terminal_thread), dispatch_seq)
        )
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is False
        )
        assert adapter.busy == []


def test_out_of_order_completion_before_dispatch_record_never_sticks_busy(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    runtime = make_t3_runtime(fake)
    with (
        chat(tmp_path, adapter, runtime) as (_, router),
        T3FailureWatcher(router, runtime, settle_delay=0.0, reconnect_delays=(0.0,)),
    ):
        fake.wait_for(lambda: len(fake.shell_payloads) == 1)
        fake.shell_send(shell_snapshot(0), SYNCED)

        router.on_message("p1", "meeting", "first")
        t3_sid = fake.commands("thread.create")[0]["threadId"]
        first_seq = _seq_for(fake, "message.dispatch", 0)
        fake.shell_send(
            shell_updated(shell_thread(t3_sid, status="completed"), first_seq)
        )
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is False
        )

        next_seq = first_seq + 1
        fake.shell_send(
            shell_updated(shell_thread(t3_sid, status="running"), next_seq),
            shell_updated(shell_thread(t3_sid, status="completed"), next_seq + 1),
        )
        router.on_message("p1", "meeting", "second")
        assert _seq_for(fake, "message.dispatch", -1) == next_seq
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is False
        )
        assert busy_of(adapter, 2) == [("meeting", True), ("meeting", False)]


def test_authoritative_snapshot_resolves_pending_but_enrichment_snapshot_does_not(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    runtime = make_t3_runtime(fake)
    with (
        chat(tmp_path, adapter, runtime) as (_, router),
        T3FailureWatcher(router, runtime, settle_delay=0.0, reconnect_delays=(0.0,)),
    ):
        fake.wait_for(lambda: len(fake.shell_payloads) == 1)
        fake.shell_send(shell_snapshot(0), SYNCED)

        router.on_message("p1", "meeting", "question")
        t3_sid = fake.commands("thread.create")[0]["threadId"]
        dispatch_seq = _seq_for(fake, "message.dispatch", 0)
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is True
        )

        enrichment = {
            **shell_snapshot(dispatch_seq + 50),
            "resolvedRepositoryIdentityRoots": ["/repo"],
        }
        fake.shell_send(enrichment)
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is True
        )

        fake.shell_send(shell_snapshot(dispatch_seq - 1))
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is True
        )

        fake.shell_send(
            shell_snapshot(dispatch_seq, shell_thread(t3_sid, status="completed"))
        )
        assert (
            router.dispatch_command("", "feed", {"thread": "meeting"})["busy"] is False
        )


def test_disconnect_close_and_standalone_runtime_never_stick_busy(
    fake: FakeT3, tmp_path: Path
) -> None:
    adapter = RecordingAdapter()
    runtime = make_t3_runtime(fake)
    with chat(tmp_path, adapter, runtime) as (_, router):
        router.on_message("p1", "standalone", "hello")
        assert (
            router.dispatch_command("", "feed", {"thread": "standalone"})["busy"]
            is False
        )

        standalone_seq = _seq_for(fake, "message.dispatch", 0)
        with T3FailureWatcher(
            router, runtime, settle_delay=0.0, reconnect_delays=(0.2,)
        ) as watcher:
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(standalone_seq), SYNCED)

            router.on_message("p1", "meeting", "question")
            assert (
                router.dispatch_command("", "feed", {"thread": "meeting"})["busy"]
                is True
            )

            fake.shell_drop()
            fake.wait_for(
                lambda: not router.dispatch_command("", "feed", {"thread": "meeting"})[
                    "busy"
                ]
            )

            fake.wait_for(lambda: len(fake.shell_payloads) == 2)
            assert fake.shell_payloads[1]["afterSequence"] == standalone_seq

            router.on_message("p1", "meeting", "second")
            assert (
                router.dispatch_command("", "feed", {"thread": "meeting"})["busy"]
                is True
            )
            watcher.close()
            assert (
                router.dispatch_command("", "feed", {"thread": "meeting"})["busy"]
                is False
            )

        with T3FailureWatcher(
            router, runtime, settle_delay=0.0, reconnect_delays=(0.0,)
        ):
            fake.wait_for(lambda: len(fake.shell_payloads) == 3)
            fake.shell_send(shell_snapshot(50), SYNCED)
            fake.shell_drop()
            fake.wait_for(lambda: len(fake.shell_payloads) == 4)
            assert fake.shell_payloads[3]["afterSequence"] == 50

            router.on_message("p1", "meeting", "replayed")
            assert _seq_for(fake, "message.dispatch", -1) < 50
            assert (
                router.dispatch_command("", "feed", {"thread": "meeting"})["busy"]
                is False
            )


def test_thread_busy_bridges_pending_to_watcher_busy_handoff_race(
    fake: FakeT3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = RecordingAdapter()
    runtime = make_t3_runtime(fake)
    real_has_pending = runtime.has_pending_turn
    hook: list[Callable[[str], bool]] = [real_has_pending]
    monkeypatch.setattr(runtime, "has_pending_turn", lambda sid: hook[0](sid))
    with (
        chat(tmp_path, adapter, runtime) as (core, router),
        T3FailureWatcher(router, runtime, settle_delay=0.0, reconnect_delays=(0.0,)),
    ):
        fake.wait_for(lambda: len(fake.shell_payloads) == 1)
        fake.shell_send(shell_snapshot(0), SYNCED)

        router.on_message("p1", "meeting", "question")
        thread = core.resolve_thread("meeting")[1]
        t3_sid = fake.commands("thread.create")[0]["threadId"]
        dispatch_seq = _seq_for(fake, "message.dispatch", 0)

        def watcher_wins_mid_check(session_id: str) -> bool:
            fake.shell_send(
                shell_updated(shell_thread(t3_sid, status="running"), dispatch_seq)
            )
            return real_has_pending(session_id)

        hook[0] = watcher_wins_mid_check
        assert router.thread_busy(thread.id) is True
        assert runtime.has_pending_turn(t3_sid) is False
