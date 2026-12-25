"""Tests for Zulip outbound send, edit, can_edit edit-window, delete, and typing."""

from __future__ import annotations

from pathlib import Path

import pytest
from support.zulip import connected
from support.zulip_server import FakeZulipServer

from agentkit.chat import (
    Core,
    DuplicateRepostError,
    MockRuntime,
    PartialDelivery,
    Router,
)
from agentkit.chat.zulip import ZulipAdapter

_LONG_BODY = (
    "Deployment status for the payment service after running the integration suite: "
    "all twelve database migrations applied cleanly, the worker pool drained pending "
    "jobs without timeouts, and the canary node passed every health check."
)


def test_send_neutralizes_wildcards_stops_typing_and_chunks() -> None:
    with FakeZulipServer(max_message_length=40) as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(
            credentials=srv.credentials, streams=[10], poll_timeout=2.0
        )
        with connected(adapter):
            adapter.set_busy("zulip-10", "ops", True)
            assert srv.wait_for(lambda: (10, "ops", "start") in srv.typing_events)

            ext_id = adapter.send(
                "zulip-10",
                "ops",
                "Hello @**Alice|11** and @**all** @*team*\nSecond line of message here.",
            )
            assert "," in ext_id
            # Typing stop happened BEFORE POST /messages on the wire.
            req_paths = [
                (r["method"], r["path"], r["form"].get("op")) for r in srv.requests
            ]
            stop_idx = req_paths.index(("POST", "/api/v1/typing", "stop"))
            send_idx = next(
                i
                for i, item in enumerate(req_paths)
                if item[:2] == ("POST", "/api/v1/messages")
            )
            assert stop_idx < send_idx

            combined = "".join(m["content"] for m in srv.sent_messages)
            assert "@**Alice|11**" in combined
            assert "@_**all**" in combined
            assert "@_*team*" in combined

            # A split can cut a code block, so its mentions are made silent too.
            code = "```\n" + "first line of code\n" * 2 + "@**all** end\n```"
            adapter.send("zulip-10", "ops", code)
            assert "@**all**" not in srv.sent_messages[-1]["content"]
            assert "@_**all** end" in srv.sent_messages[-1]["content"]

            # Silent marks outside the code can also make the post too long.
            adapter.send(
                "zulip-10", "ops", "@**all** " + "x" * 14 + "\n```\n@**all**\n```"
            )
            assert all("@**all**" not in m["content"] for m in srv.sent_messages)


def test_can_edit_enforces_edit_window_allow_flag_and_repost_guard(
    tmp_path: Path,
) -> None:
    now = [1000.0]
    with FakeZulipServer(
        allow_message_editing=True, edit_limit_seconds=600, max_message_length=10_000
    ) as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(
            credentials=srv.credentials, streams=[10], clock=lambda: now[0]
        )
        with connected(adapter):
            pass

        with Core(data_dir=tmp_path, adapter=adapter) as core:
            _, m0, _, _ = core.receive("zulip-10", "status", "[@**Alice|11**] update?")
            mid = core.post(
                "zulip-10", "status", _LONG_BODY, author_id="s1", check_repost=True
            )
            ext_id = core.list_message_records("zulip-10", "status")[-1][1]
            assert adapter.can_edit(ext_id, _LONG_BODY) is True

            # Within edit window: repost guard rejects duplicate and tells agent to edit.
            with pytest.raises(DuplicateRepostError, match=mid):
                core.post(
                    "zulip-10",
                    "status",
                    _LONG_BODY + " Minor fix.",
                    author_id="s1",
                    expected_last_msg_id=m0.id,
                    check_repost=True,
                )

            # After edit window expires (600s): can_edit returns False, so repost guard
            # allows posting a fresh message instead of steering into a rejected edit!
            now[0] = 1601.0
            assert adapter.can_edit(ext_id, _LONG_BODY) is False
            new_mid = core.post(
                "zulip-10",
                "status",
                _LONG_BODY + " Minor fix.",
                author_id="s1",
                expected_last_msg_id=m0.id,
                check_repost=True,
            )
            assert new_mid != mid

    # Realm with editing disabled -> can_edit always False.
    with FakeZulipServer(allow_message_editing=False) as srv_no_edit:
        srv_no_edit.add_stream(10, "dev")
        adapter_no = ZulipAdapter(credentials=srv_no_edit.credentials, streams=[10])
        with connected(adapter_no):
            pass
        assert adapter_no.can_edit("100", "updated") is False


def test_edit_and_delete_multi_chunk_and_idempotency() -> None:
    with FakeZulipServer(max_message_length=10) as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(credentials=srv.credentials, streams=[10])
        with connected(adapter):
            pass

        ext_id = adapter.send("zulip-10", "topic", "1234567890abcdefghij")
        m1, m2 = [int(x) for x in ext_id.split(",")]

        # Shrinking edit edits chunk 1 and deletes chunk 2.
        new_ext = adapter.edit("zulip-10", "topic", ext_id, "short")
        assert new_ext == str(m1)
        assert srv.edited_messages == [(m1, "short")]
        assert srv.deleted_messages == [m2]

        # Growing edit beyond original chunk count is rejected.
        with pytest.raises(ValueError, match="exceeding"):
            adapter.edit("zulip-10", "topic", new_ext, "1234567890abcdefghij")

        # Deleting already-deleted message ID succeeds idempotently.
        adapter.delete("zulip-10", "topic", f"{m1},{m2}")
        assert m1 in srv.deleted_messages

        # Multi-chunk delete failure after first delete raises PartialDelivery.
        ext2 = adapter.send("zulip-10", "topic", "aaaaaaaaaabbbbbbbbbb")
        d1, d2 = [int(x) for x in ext2.split(",")]
        srv.queue_fault("DELETE", f"/api/v1/messages/{d2}", 403)
        with pytest.raises(PartialDelivery) as p_exc:
            adapter.delete("zulip-10", "topic", ext2)
        assert p_exc.value.ext_id == str(d2)
        assert d1 in srv.deleted_messages


def test_restart_edit_window_seeding(tmp_path: Path) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(credentials=srv.credentials, streams=[10])
        with Core(data_dir=tmp_path, adapter=adapter) as core:
            core.receive("zulip-10", "t", "hi")
            # Seed timestamps across restart via Router bind.
            posted_mid = core.post("zulip-10", "t", "initial post")
            assert posted_mid
            posted_ext = core.list_message_records("zulip-10", "t")[-1][1]
            with Router(core, runtime=MockRuntime(), data_dir=tmp_path) as router:
                fresh = ZulipAdapter(
                    credentials=srv.credentials,
                    streams=[10],
                    clock=lambda: 9_999_999_999.0,
                )
                fresh.bind(router)
                with connected(fresh):
                    pass
                # Server default edit_limit_seconds=600 -> seeded past timestamp expires.
                assert fresh.can_edit(posted_ext, "too late") is False
