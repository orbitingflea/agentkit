"""Integration tests for Zulip topic renames, merges, splits, and reconnect catch-up."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from support.chat import chat
from support.zulip_server import FakeZulipServer

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat.zulip import StreamConfig, ZulipAdapter


@contextmanager
def _running(
    tmp_path: Path,
    srv: FakeZulipServer,
    *,
    streams: list[int | StreamConfig],
    runtime: MockRuntime | None = None,
) -> Generator[tuple[Core, Router, ZulipAdapter, MockRuntime]]:
    rt = runtime if runtime is not None else MockRuntime()
    adapter = ZulipAdapter(
        credentials=srv.credentials, streams=streams, poll_timeout=2.0
    )
    with chat(tmp_path, adapter, rt) as (core, router):
        adapter.bind(router)
        thread = threading.Thread(target=adapter.run, daemon=True)
        thread.start()
        assert adapter.wait_ready(timeout=5.0)
        try:
            yield core, router, adapter, rt
        finally:
            adapter.stop()
            thread.join(timeout=5.0)


def test_live_rename_resolve_unresolve_partial_split_and_cross_stream_close(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_user(11, "Alice")

        with _running(tmp_path, srv, streams=[10, 20]) as (core, _, _, rt):
            m1 = srv.add_message(
                10,
                "bug",
                "@**AgentKitChat Bot|5** investigate",
                sender_id=11,
                flags=["mentioned"],
            )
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
            srv.add_message(
                10,
                "login bug",
                "@**AgentKitChat Bot|5** new regression",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 3)
            assert core.find_thread_by_key("zulip-10", "\u2714 login bug") is not None
            assert core.find_thread_by_key("zulip-10", "login bug") is not None

            # Unresolve a resolved topic back to open.
            m3 = srv.add_message(
                10,
                "\u2714 old",
                "@**AgentKitChat Bot|5** check",
                sender_id=11,
                flags=["mentioned"],
            )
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

        with _running(tmp_path, srv, streams=[StreamConfig(10, respond="mention")]) as (
            core,
            _,
            _,
            rt,
        ):
            m_src = srv.add_message(
                10,
                "dup",
                "@**AgentKitChat Bot|5** src",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            srv.add_message(
                10,
                "main",
                "@**AgentKitChat Bot|5** main",
                sender_id=11,
                flags=["mentioned"],
            )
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
            srv.add_message(
                10,
                "main",
                "@**AgentKitChat Bot|5** follow up",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 4)
            assert "follow up" in rt.calls[3][1]


def test_queue_expiry_gap_catchup_and_batch_vs_single_offline_rename(
    tmp_path: Path,
) -> None:
    with FakeZulipServer(feature_level=350) as srv:
        srv.add_stream(10, "dev")
        srv.add_user(11, "Alice")

        with _running(tmp_path, srv, streams=[StreamConfig(10, respond="mention")]) as (
            core,
            _,
            _,
            rt,
        ):
            m1 = srv.add_message(
                10,
                "alpha",
                "@**AgentKitChat Bot|5** start",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)

            # Expire the queue, rename `alpha -> beta` offline, and add missed messages.
            srv.expire_queues()
            srv.update_topic(
                [m1], 10, "alpha", "beta", propagate_mode="change_all", emit_event=False
            )
            srv.add_message(
                10, "beta", "missed passive note", sender_id=11, emit_event=False
            )
            srv.add_message(
                10,
                "beta",
                "@**AgentKitChat Bot|5** missed mention",
                sender_id=11,
                flags=["mentioned"],
                emit_event=False,
            )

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
        with _running(data_dir, srv_old, streams=[10]) as (core_old, _, _, rt_old):
            m_old = srv_old.add_message(
                10,
                "legacy",
                "@**AgentKitChat Bot|5** hi",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv_old.wait_for(lambda: len(rt_old.calls) == 1)
            srv_old.expire_queues()
            srv_old.update_topic(
                [m_old],
                10,
                "legacy",
                "legacy-renamed",
                propagate_mode="change_all",
                emit_event=False,
            )
            assert srv_old.wait_for(
                lambda: core_old.find_thread_by_key("zulip-10", "legacy-renamed")
                is not None
            )
            assert any(f.get("single_id") == m_old for f in srv_old.message_fetches)


def test_empty_topic_split_stream_rename_and_batch_400_fallback(
    tmp_path: Path,
) -> None:
    with FakeZulipServer(feature_level=350) as srv:
        srv.add_stream(10, "general")
        srv.add_user(11, "Alice")
        srv.reject_batch_message_ids = True

        with _running(tmp_path, srv, streams=[10]) as (core, _, adapter, rt):
            # Empty topic normalizes to `general chat`.
            srv.add_message(
                10,
                "",
                "@**AgentKitChat Bot|5** hello",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert core.find_thread_by_key("zulip-10", "general chat") is not None

            # Splitting a later message out of `general chat` leaves it intact.
            m2 = srv.add_message(10, "", "side thread", sender_id=11)
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "general chat")) == 2
            )
            srv.update_topic([m2], 10, "", "new-topic", propagate_mode="change_later")
            srv.add_message(
                10,
                "new-topic",
                "@**AgentKitChat Bot|5** adopt new",
                sender_id=11,
                flags=["mentioned"],
            )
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

            # Batch `message_ids` returning HTTP 400 falls back to single-ID fetch.
            srv.expire_queues()
            assert srv.wait_for(
                lambda: any("single_id" in f for f in srv.message_fetches)
            )
