"""Integration tests for Zulip topic renames, merges, splits, and reconnect catch-up."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import Mock

import pytest
from support.zulip import running
from support.zulip_server import FakeZulipServer

from agentkit.chat._zulip_events import RealmState
from agentkit.chat._zulip_http import ZulipClient
from agentkit.chat._zulip_sync import catch_up_streams
from agentkit.chat._zulip_typing import TypingManager
from agentkit.chat.zulip import StreamConfig, ZulipAdapter


def test_live_rename_resolve_unresolve_partial_split_and_cross_stream_close(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[10, 20]) as (core, _, _, rt):
            m1 = srv.mention(10, "bug", "investigate")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            m2 = srv.add_message(10, "bug", "extra detail", sender_id=11)
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert len(core.list_messages("zulip-10", "bug")) == 2

            # Partial split (`change_one` and `change_later` after adoption_floor) leaves thread intact.
            srv.update_topic([m2], 10, "bug", "side-topic", propagate_mode="change_one")
            srv.update_topic(
                [m2], 10, "bug", "side-topic-2", propagate_mode="change_later"
            )

            # Same-stream rename (`change_all`) updates key and title.
            srv.update_topic(
                [m1, m2], 10, "bug", "login bug", propagate_mode="change_all"
            )
            assert srv.wait_for(
                lambda: core.find_thread_by_key("zulip-10", "login bug") is not None
            )
            assert core.find_thread_by_key("zulip-10", "bug") is None

            # Resolve topic (`✔ `) sets status="done" while keeping title without `✔ `.
            srv.update_topic(
                [m1, m2],
                10,
                "login bug",
                "\u2714 login bug",
                propagate_mode="change_all",
            )
            assert srv.wait_for(
                lambda: (t := core.find_thread_by_key("zulip-10", "\u2714 login bug"))
                is not None
                and t.status == "done"
            )
            resolved = core.find_thread_by_key("zulip-10", "\u2714 login bug")
            assert resolved is not None and resolved.title == "login bug"

            # Passive chatter on resolved topic neither reopens nor wakes.
            srv.add_message(10, "\u2714 login bug", "thanks!", sender_id=11)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "\u2714 login bug")) == 3
            )
            t_still = core.find_thread_by_key("zulip-10", "\u2714 login bug")
            assert t_still is not None and t_still.status == "done"
            assert len(rt.calls) == 2

            # Brand-new topic with same base name stays distinct from `✔ login bug`.
            srv.mention(10, "login bug", "new regression")
            assert srv.wait_for(lambda: len(rt.calls) == 3)
            assert core.find_thread_by_key("zulip-10", "\u2714 login bug") is not None
            assert core.find_thread_by_key("zulip-10", "login bug") is not None

            # Unresolve a resolved topic back to open.
            m3 = srv.mention(10, "\u2714 old", "check")
            assert srv.wait_for(lambda: len(rt.calls) == 4)
            srv.update_topic([m3], 10, "\u2714 old", "old", propagate_mode="change_all")
            assert srv.wait_for(
                lambda: (t := core.find_thread_by_key("zulip-10", "old")) is not None
                and t.status == "open"
            )

            # Cross-stream move closes old thread cleanly.
            srv.update_topic(
                [m3], 10, "old", "old", propagate_mode="change_all", new_stream_id=20
            )
            assert srv.wait_for(
                lambda: (t := core.find_thread_by_key("zulip-10", "old")) is not None
                and t.status == "done"
            )


def test_topic_merge_uses_printable_tombstone_and_notifies_source_once(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[StreamConfig(10, respond="mention")]) as (
            core,
            _,
            _,
            rt,
        ):
            m_src = srv.mention(10, "dup", "src")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.mention(10, "main", "main")
            assert srv.wait_for(lambda: len(rt.calls) == 2)

            # Merge `dup` into already-tracked `main`.
            srv.update_topic([m_src], 10, "dup", "main", propagate_mode="change_all")
            tomb_key = f"dup [merged-{m_src}]"
            assert srv.wait_for(
                lambda: (t := core.find_thread_by_key("zulip-10", tomb_key)) is not None
                and t.status == "done"
                and len(rt.calls) == 3
            )
            assert "merged into 'main'" in rt.calls[2][1]
            # Future messages in `main` continue routing to `main`.
            srv.mention(10, "main", "follow up")
            assert srv.wait_for(lambda: len(rt.calls) == 4)
            assert "follow up" in rt.calls[3][1]


def test_queue_expiry_gap_catchup_and_batch_vs_single_offline_rename(
    tmp_path: Path,
) -> None:
    with FakeZulipServer(feature_level=350) as srv:
        srv.add_stream(10, "dev")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[StreamConfig(10, respond="mention")]) as (
            core,
            _,
            _,
            rt,
        ):
            m1 = srv.mention(10, "alpha", "start")
            assert srv.wait_for(lambda: len(rt.calls) == 1)

            # Expire the queue, rename `alpha -> beta` offline, and add missed messages.
            srv.expire_queues()
            srv.update_topic(
                [m1], 10, "alpha", "beta", propagate_mode="change_all", emit_event=False
            )
            srv.add_message(
                10, "beta", "missed passive note", sender_id=11, emit_event=False
            )
            srv.mention(10, "beta", "missed mention", emit_event=False)

            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert core.find_thread_by_key("zulip-10", "beta") is not None
            assert core.find_thread_by_key("zulip-10", "alpha") is None
            assert "missed passive note" in rt.calls[1][1]
            assert "missed mention" in rt.calls[1][1]
            # Used batch `message_ids` fetch on Zulip 10+ (feature_level=350).
            assert any("message_ids" in f for f in srv.message_fetches)

    # Older Zulip server (feature_level=250) falls back to single-ID `/messages/{id}`.
    with FakeZulipServer(feature_level=250) as srv_old:
        srv_old.add_stream(10, "dev")
        srv_old.add_user(11, "Alice")
        data_dir = tmp_path / "old"
        with running(data_dir, srv_old, streams=[10]) as (core_old, _, _, rt_old):
            m_old = srv_old.mention(10, "legacy", "hi")
            assert srv_old.wait_for(lambda: len(rt_old.calls) == 1)
            srv_old.expire_queues()
            srv_old.update_topic(
                [m_old],
                10,
                "legacy",
                "Legacy",
                propagate_mode="change_all",
                emit_event=False,
            )
            assert srv_old.wait_for(
                lambda: core_old.find_thread_by_key("zulip-10", "Legacy") is not None
            )
            assert any(f.get("single_id") == m_old for f in srv_old.message_fetches)


def test_empty_topic_split_and_stream_rename(
    tmp_path: Path,
) -> None:
    with FakeZulipServer(feature_level=350) as srv:
        srv.add_stream(10, "general")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[10]) as (core, _, adapter, rt):
            # Empty topic normalizes to `general chat`.
            srv.mention(10, "", "hello")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert core.find_thread_by_key("zulip-10", "general chat") is not None

            # Splitting a later message out of `general chat` leaves it intact.
            m2 = srv.add_message(10, "", "side thread", sender_id=11)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "general chat")) == 2
            )
            srv.update_topic([m2], 10, "", "new-topic", propagate_mode="change_later")
            srv.mention(10, "new-topic", "adopt new")
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert core.find_thread_by_key("zulip-10", "general chat") is not None
            assert core.find_thread_by_key("zulip-10", "new-topic") is not None

            # Live stream rename updates `list_channels()` label.
            srv.push_event(
                {
                    "type": "stream",
                    "op": "update",
                    "stream_id": 10,
                    "name": "general",
                    "property": "name",
                    "value": "lobby",
                }
            )
            assert srv.wait_for(
                lambda: [c.label for c in adapter.list_channels()] == ["#lobby"]
            )


def test_catch_up_reads_the_first_mention_in_a_stream(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_user(11, "Alice")
        srv.mention(20, "old", "before the bridge ran", emit_event=False)

        with running(tmp_path, srv, streams=[10, 20]) as (core, _, _, rt):
            srv.mention(10, "bug", "start")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.expire_queues()
            srv.mention(20, "deploy", "first mention here", emit_event=False)
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert "first mention here" in rt.calls[1][1]
            assert core.find_thread_by_key("zulip-20", "old") is None


def test_catch_up_loses_no_message_when_a_channel_fails(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[10, 20, 999]) as (_, _, _, rt):
            srv.mention(10, "bug", "start")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.failing_streams.add(20)
            srv.message_fetches.clear()
            srv.expire_queues()
            srv.mention(20, "deploy", "older message", emit_event=False)
            srv.mention(10, "bug", "newer message", emit_event=False)
            assert srv.wait_for(
                lambda: any("20" in f.get("narrow", "") for f in srv.message_fetches)
            )
            srv.failing_streams.clear()
            assert srv.wait_for(lambda: len(rt.calls) == 3, timeout=15.0)
            woken = "".join(text for _, text, *_ in rt.calls[1:])
            assert "older message" in woken and "newer message" in woken


def test_offline_move_of_the_first_message_leaves_the_thread(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[10, 20]) as (core, _, _, rt):
            moves = [("bug", 10), ("plan", 20)]
            for topic, target in moves:
                first = srv.mention(10, topic, "start")
                srv.add_message(10, topic, "more", sender_id=11)
                assert srv.wait_for(
                    lambda t=topic: len(core.list_messages("zulip-10", t)) == 2
                )
                srv.update_topic(
                    [first],
                    10,
                    topic,
                    "side",
                    propagate_mode="change_one",
                    new_stream_id=target,
                    emit_event=False,
                )
            srv.expire_queues()
            srv.mention(10, "bug", "still here", emit_event=False)
            assert srv.wait_for(
                lambda: any("still here" in call[1] for call in rt.calls)
            )
            for topic, _ in moves:
                thread = core.find_thread_by_key("zulip-10", topic)
                assert thread is not None and thread.status == "open"


def test_offline_move_of_a_reply_leaves_the_thread_the_bot_opened(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv) as (core, router, _, rt):
            router.open_thread("zulip-10", "alert", "Build failed.")
            reply = srv.mention(10, "alert", "looking")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.update_topic(
                [reply],
                10,
                "alert",
                "side",
                propagate_mode="change_one",
                emit_event=False,
            )
            srv.expire_queues()
            srv.mention(10, "alert", "fixed", emit_event=False)
            assert srv.wait_for(lambda: any("fixed" in call[1] for call in rt.calls))
            assert core.find_thread_by_key("zulip-10", "alert") is not None
            assert core.find_thread_by_key("zulip-10", "side") is None


def test_thread_moved_out_of_a_deleted_channel_does_not_stop_the_rest(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_user(11, "Alice")

        with running(tmp_path, srv, streams=[10, 20]) as (_, _, _, rt):
            moved = srv.mention(20, "plan", "start")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.update_topic(
                [moved],
                20,
                "plan",
                "plan",
                propagate_mode="change_all",
                new_stream_id=10,
                emit_event=False,
            )
            srv.streams.pop(20)
            srv.expire_queues()
            srv.mention(10, "bug", "still served", emit_event=False)
            assert srv.wait_for(
                lambda: any("still served" in call[1] for call in rt.calls)
            )


def test_stop_before_run_ends_the_run() -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(credentials=srv.credentials, streams=[10])
        adapter.stop()
        adapter.run()
        assert srv.register_calls == []


def test_stop_during_catch_up_leaves_the_later_messages() -> None:
    stop = threading.Event()
    handled: list[int] = []
    state = Mock(**{"allowed_stream_ids.return_value": {10}})
    state.highest_user_ext_id.return_value = 1
    client = Mock(**{"get_messages.return_value": ([{"id": 3}, {"id": 2}], True)})

    def handle(msg: Mapping[str, Any], *_: Any) -> None:
        handled.append(msg["id"])
        stop.set()

    catch_up_streams(Mock(), Mock(), client, Mock(), state, stop, handle)
    assert handled == [2]


def test_stop_does_not_block_on_delete_queue_or_typing_join(tmp_path: Path) -> None:
    delete_entered = threading.Event()
    delete_release = threading.Event()
    typing_entered = threading.Event()
    typing_release = threading.Event()

    class SlowCloseClient(ZulipClient):
        def delete_event_queue(self, queue_id: str, *, timeout: float = 5.0) -> None:
            delete_entered.set()
            delete_release.wait(timeout=5.0)
            super().delete_event_queue(queue_id, timeout=timeout)

        def set_typing(
            self,
            stream_id: int,
            topic: str,
            op: Literal["start", "stop"],
            *,
            timeout: float = 5.0,
        ) -> None:
            if op == "start":
                typing_entered.set()
                typing_release.wait(timeout=5.0)
            super().set_typing(stream_id, topic, op, timeout=timeout)

    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        client = SlowCloseClient(srv.credentials, timeout=5.0)
        adapter = ZulipAdapter(
            credentials=srv.credentials, streams=[10], poll_timeout=2.0, client=client
        )
        worker = threading.Thread(target=adapter.run, daemon=True)
        worker.start()
        assert adapter.wait_ready(timeout=5.0)
        adapter.set_busy("zulip-10", "deploy", True)
        assert typing_entered.wait(timeout=5.0)

        t0 = time.monotonic()
        adapter.stop()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5
        assert delete_entered.wait(timeout=2.0)

        delete_release.set()
        typing_release.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive()


def test_typing_close_wait_false_then_wait_true_joins_worker() -> None:
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    class FakeClient:
        def set_typing(
            self,
            stream_id: int,
            topic: str,
            op: Literal["start", "stop"],
            *,
            timeout: float = 5.0,
        ) -> None:
            _ = (stream_id, topic, timeout)
            calls.append(op)
            if op == "start":
                entered.set()
                release.wait(timeout=5.0)

    mgr = TypingManager(cast(Any, FakeClient()), RealmState())
    mgr.set_busy(10, "t", True)
    assert entered.wait(timeout=5.0)
    t0 = time.monotonic()
    mgr.close(wait=False)
    assert time.monotonic() - t0 < 0.5
    release.set()
    mgr.close(wait=True)
    assert calls == ["start", "stop"]


def test_completed_merge_tombstone_updates_catchup_mark_without_polluting_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_user(11, "Alice")

        with running(
            tmp_path, srv, streams=[StreamConfig(10, respond="mention"), 20]
        ) as (
            core,
            _,
            adapter,
            rt,
        ):
            m_main = srv.mention(10, "main", "main start")
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            m_src = srv.mention(10, "dup", "src higher id")
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert m_src > m_main

            # Merge `dup` (with higher user msg ID) into `main`, leaving a done tombstone.
            srv.update_topic([m_src], 10, "dup", "main", propagate_mode="change_all")
            tomb_key = f"dup [merged-{m_src}]"
            assert srv.wait_for(
                lambda: (t := core.find_thread_by_key("zulip-10", tomb_key)) is not None
                and t.status == "done"
                and len(rt.calls) == 3
            )

            # Single-pass rebuild returns the tombstone's higher mark without indexing
            # the tombstone key or seeding tombstone caches.
            fresh_state = RealmState()
            marks = fresh_state.rebuild_topic_index(core, "zulip", frozenset({10, 20}))
            assert marks == {10: m_src, 20: 0}
            assert fresh_state.highest_user_ext_id(core, "zulip-10") == m_src
            assert fresh_state.tracked_key(10, tomb_key) is None
            assert fresh_state.tracked_key(10, "main") == "main"
            assert fresh_state.message_sender(m_src) is None
            assert fresh_state.message_sender(m_main) == (11, "Alice")

            # Reconnect catch-up uses the single-pass marks without calling
            # `highest_user_ext_id` again and uses `m_src` as anchor (not `m_main`).
            def fail_highest(*_: Any, **__: Any) -> int | None:
                raise AssertionError("catch_up_streams must reuse single-pass marks")

            monkeypatch.setattr(adapter._state, "highest_user_ext_id", fail_highest)
            srv.message_fetches.clear()
            srv.expire_queues()
            srv.mention(10, "main", "after merge reconnect", emit_event=False)
            assert srv.wait_for(lambda: len(rt.calls) == 4)
            assert "after merge reconnect" in rt.calls[3][1]
            assert any(
                f.get("anchor") == str(m_src) and "10" in f.get("narrow", "")
                for f in srv.message_fetches
            )
            # Global newest-ID fallback still applies to stream 20 (mark 0 -> anchor m_src).
            assert any(
                f.get("anchor") == str(m_src) and "20" in f.get("narrow", "")
                for f in srv.message_fetches
            )
