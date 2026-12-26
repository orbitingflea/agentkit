"""Targeted regression tests for Router membership lookup and cursor projection."""

from __future__ import annotations

from pathlib import Path

import pytest
from support.chat import RecordingAdapter, chat, thread_id_for

from agentkit.chat import Core, MockAdapter, MockRuntime
from agentkit.chat._router_store import RouterStore, Row
from agentkit.chat._rpc import send_command
from agentkit.chat._types import Subscription, ThreadLog
from agentkit.chat.t3code import T3Bridge


def test_membership_callers_skip_thread_log_reads_and_single_log_per_subscribers_of(
    tmp_path: Path, sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = RecordingAdapter()
    with (
        chat(tmp_path, adapter, MockRuntime()) as (core, router),
        T3Bridge(router, socket_path=sock_dir / "bridge.sock") as bridge,
    ):
        router.on_message("p1", "k1", "first thread")
        router.on_message("p1", "k2", "second thread")
        t1_id = thread_id_for(core, "k1")
        t2_id = thread_id_for(core, "k2")
        router.subscribe("sess-1", t2_id)
        router.subscribe("sess-extra-a", t1_id)
        router.subscribe("sess-extra-b", t1_id)
        # Ensure all three subscribers on t1 have cur >= 0.
        router.on_message("p1", "k1", "second message on k1")

        # Thread with no real subscriber and no unread messages (for bind_thread check).
        t3, _ = core.ensure_thread("p1", "k3", title="unbound")

        log_reads: list[tuple[str, str]] = []
        real_thread_log = core.thread_log

        def spy_thread_log(project: str, thread_id: str) -> ThreadLog:
            log_reads.append((project, thread_id))
            return real_thread_log(project, thread_id)

        monkeypatch.setattr(core, "thread_log", spy_thread_log)

        # 1. Router.session() does not read any thread log.
        actions = router.session("sess-1")
        assert actions is not None
        assert log_reads == []

        # 2. T3Bridge read RPC with explicit thread does not call core.thread_log eagerly.
        reply = send_command(
            bridge.socket_path, "sess-1", "read", {"thread": t1_id, "limit": 5}
        )
        assert "second message on k1" in reply["text"]
        assert log_reads == []

        # Single-sub T3Bridge read without --thread reads only the target log once.
        reply_single = send_command(
            bridge.socket_path, "sess-extra-a", "read", {"limit": 5}
        )
        assert "second message on k1" in reply_single["text"]
        assert log_reads == [("p1", t1_id)]

        # 3. T3Bridge list & update-thread RPCs do not read any thread log.
        log_reads.clear()
        listed = send_command(bridge.socket_path, "sess-1", "list", {})
        assert "k1" in listed["text"]
        assert log_reads == []

        send_command(
            bridge.socket_path,
            "sess-1",
            "update-thread",
            {"thread": t1_id, "follow": False},
        )
        assert log_reads == []

        # 4. Router.notify_session() does not read any thread log.
        router.notify_session("sess-1", "heads up")
        assert log_reads == []

        # 5. SessionActions.thread_id (single-sub session) does not read any thread log.
        single_actions = router.session("sess-extra-a")
        assert single_actions is not None
        assert single_actions.thread_id == t1_id
        assert log_reads == []

        # 6. Router.bind_thread() membership check skips logs on rejection.
        with pytest.raises(ValueError, match="Thread key already bound"):
            router.bind_thread("p1", "k1", "sess-other")
        assert log_reads == []

        # New bind on empty t3 spawns no background turn and does not read sibling thread logs.
        router.bind_thread("p1", t3.key, "sess-bound")
        assert router.snapshot().active_sessions == frozenset()
        assert ("p1", t1_id) not in log_reads
        assert ("p1", t2_id) not in log_reads

        # 7. Router.unsubscribe() skips reading sibling thread logs.
        assert router.unsubscribe("sess-1", t2_id) is True
        assert ("p1", t1_id) not in log_reads

        # 8. subscribers_of(t1_id) with 3 subscribers (all cur >= 0) reads t1's log ONCE.
        log_reads.clear()
        subs = router.subscribers_of(t1_id)
        assert [s.session_id for s in subs] == [
            "sess-1",
            "sess-extra-a",
            "sess-extra-b",
        ]
        assert [s.sub_gen for s in subs] == sorted(s.sub_gen for s in subs)
        last_msg_id = real_thread_log("p1", t1_id).entries[-1].message.id
        assert [s.cursor_msg_id for s in subs] == [last_msg_id] * 3
        assert log_reads == [("p1", t1_id)]


def test_cursor_projection_and_post_for_include_deleted_entries(
    tmp_path: Path,
) -> None:
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "first user msg")
        t1_id = thread_id_for(core, "k1")
        m1_id = core.thread_log("p1", t1_id).entries[0].message.id

        # sess-1 posts m2 -> cursor advances to index 1 (m2).
        m2_id = router.post_for("p1", t1_id, "sess-1", "temp reply", after=m1_id)
        # Delete m2 so entry[1] is a tombstone (deleted=True).
        core.delete("p1", "k1", m2_id)

        # Projection must still return m2_id (matching ThreadLog.ids semantics).
        [sub_by_thread] = router.subscribers_of(t1_id)
        [sub_by_session] = router.subscriptions_for("sess-1")
        assert sub_by_thread.cursor_msg_id == m2_id
        assert sub_by_session.cursor_msg_id == m2_id

        # post_for direct entry indexing handles deleted entry at known - 1.
        m3_id = router.post_for("p1", t1_id, "sess-1", "follow up", after=m2_id)
        assert router.subscribers_of(t1_id)[0].cursor_msg_id == m3_id

        # A second subscriber joining at the tip sees index 2 (m3_id), counting the deleted slot.
        _, _, sub2 = router.subscribe("sess-2", t1_id)
        assert sub2.cursor_msg_id == m3_id
        assert [s.cursor_msg_id for s in router.subscribers_of(t1_id)] == [
            m3_id,
            m3_id,
        ]


def test_cursor_projection_handles_out_of_range_missing_and_placeholder_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Core(data_dir=tmp_path, adapter=MockAdapter()) as core:
        t1, m1, _, _ = core.receive("p1", "k1", "one", addressed=False)
        _, m2, _, _ = core.receive("p1", "k1", "two", addressed=False)
        core.update_thread("p1", "k1", status="done")

        t2, _ = core.ensure_thread("p1", "k2", title="empty")
        core.update_thread("p1", "k2", status="done")

        t3, _ = core.ensure_thread("p1", "k3", title="placeholder")
        core.update_thread("p1", "k3", status="done")

    RouterStore(tmp_path).save(
        [
            Row(t1.id, "sess-valid", 1, False, "sess-valid", 1),
            Row(t1.id, "sess-oob", 9, False, "sess-oob", 2),
            Row(t1.id, "sess-neg", -1, True, "sess-neg", 3),
            Row(t2.id, "sess-empty-oob", 0, False, "sess-empty-oob", 4),
            Row(t3.id, None, -1, True, "", 0),
        ],
        next_sub_gen=5,
    )

    with chat(tmp_path, MockAdapter(), MockRuntime()) as (core, router):
        log_reads: list[str] = []
        real_thread_log = core.thread_log

        def spy_thread_log(project: str, thread_id: str) -> ThreadLog:
            log_reads.append(thread_id)
            return real_thread_log(project, thread_id)

        monkeypatch.setattr(core, "thread_log", spy_thread_log)

        # Out-of-range and negative cursors project as None; t1 log is read only once.
        assert router.subscribers_of(t1.id) == [
            Subscription(t1.id, "sess-valid", m2.id, 1),
            Subscription(t1.id, "sess-oob", None, 2),
            Subscription(t1.id, "sess-neg", None, 3),
        ]
        assert log_reads == [t1.id]

        # Negative-only cursor session does not read any thread log at all.
        log_reads.clear()
        assert router.subscriptions_for("sess-neg") == [
            Subscription(t1.id, "sess-neg", None, 3),
        ]
        assert log_reads == []

        # Out-of-range cursor on an empty log projects as None.
        assert router.subscriptions_for("sess-empty-oob") == [
            Subscription(t2.id, "sess-empty-oob", None, 4),
        ]

        # Missing thread metadata after startup projects cursor as None without raising.
        (tmp_path / "p1" / "threads" / f"{t2.id}.json").unlink()
        assert router.subscriptions_for("sess-empty-oob") == [
            Subscription(t2.id, "sess-empty-oob", None, 4),
        ]

        # Placeholder row (session_id=None) is excluded from both projection and membership.
        assert router.subscribers_of(t3.id) == []
        assert router.bind_thread("p1", "k3", "sess-real").key == "k3"
        assert [s.session_id for s in router.subscribers_of(t3.id)] == ["sess-real"]

        # Membership still holds for an out-of-range cursor session without reading logs.
        log_reads.clear()
        assert router.session("sess-oob") is not None
        assert log_reads == []
        assert m1.id != m2.id
