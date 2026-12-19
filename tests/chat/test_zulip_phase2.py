"""Phase 2 Zulip parity tests: quote-replies, uploads, open-thread, local_id, heartbeat."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
from support.chat import chat
from support.zulip_server import FakeZulipServer

from agentkit.chat import Core, DeliveryUnknown, MockRuntime, Router
from agentkit.chat.zulip import ZulipAdapter, ZulipClient


@contextmanager
def _running(
    tmp_path: Path,
    srv: FakeZulipServer,
    *,
    streams: list[int] | None = None,
    operator_user_id: int | None = None,
    local_echo_timeout: float = 1.0,
    runtime: MockRuntime | None = None,
) -> Generator[tuple[Core, Router, ZulipAdapter, MockRuntime]]:
    rt = runtime if runtime is not None else MockRuntime()
    adapter = ZulipAdapter(
        credentials=srv.credentials,
        streams=streams if streams is not None else [10],
        operator_user_id=operator_user_id,
        local_echo_timeout=local_echo_timeout,
        poll_timeout=2.0,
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


def test_heartbeat_gap_does_not_drop_subsequent_events(tmp_path: Path) -> None:
    with FakeZulipServer(heartbeat_wait_seconds=0.04) as srv:
        srv.add_stream(10, "dev")
        srv.add_user(11, "Alice")

        # Direct client check: heartbeats consume sequential IDs, real events stay > last_id.
        client = ZulipClient(srv.credentials, timeout=2.0)
        reg = client.register(event_types=["message"])
        qid, last_id = reg["queue_id"], reg["last_event_id"]
        ev1 = client.get_events(qid, last_id)
        assert ev1 == [{"type": "heartbeat", "id": 0}]
        ev2 = client.get_events(qid, ev1[-1]["id"])
        assert ev2 == [{"type": "heartbeat", "id": 1}]
        srv.add_message(10, "ping", "after gap", sender_id=11)
        ev3 = client.get_events(qid, ev2[-1]["id"], dont_block=True)
        assert len(ev3) == 1 and ev3[0]["type"] == "message" and ev3[0]["id"] == 2
        client.delete_event_queue(qid)

        # Full adapter check: multiple quiet heartbeats followed by a mention still wakes.
        with _running(tmp_path, srv) as (core, _, _, rt):
            before_hb = srv.heartbeats_sent
            assert srv.wait_for(lambda: srv.heartbeats_sent >= before_hb + 2)
            srv.add_message(
                10,
                "quiet",
                "@**AgentKitChat Bot|5** still alive?",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            assert core.find_thread_by_key("zulip-10", "quiet") is not None


def test_quote_reply_inbound_outbound_and_edit_preservation_across_restart(
    tmp_path: Path,
) -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        srv.add_user(11, "Alice")

        with _running(tmp_path, srv) as (core, router, _, rt):
            m1_ext = srv.add_message(
                10,
                "bug",
                "@**AgentKitChat Bot|5** check error [log](/user_uploads/1/a.log)",
                sender_id=11,
                flags=["mentioned"],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            msgs = core.list_messages("zulip-10", "bug")
            assert f"{srv.url}/user_uploads/1/a.log" in msgs[0].text

            # Outbound quote-reply emits `@_**Alice|11** [↪](...near/<id>)` on line 1.
            sess = router.session("sess-1")
            assert sess is not None
            reply_id = sess.post(
                "Fixed in PR #42.", after=msgs[0].id, reply_to=msgs[0].id
            )
            sent_body = srv.sent_messages[-1]["content"]
            expected_prefix = (
                f"@_**Alice|11** [\u21aa]({srv.url}/#narrow/channel/10-dev/"
                f"topic/bug/near/{m1_ext})"
            )
            assert sent_body == f"{expected_prefix}\nFixed in PR #42."

            # Inbound quote-reply resolves `reply_to` in Core and renders `->` in prompt.
            bot_ext = srv.sent_messages[-1]["id"]
            srv.add_message(
                10,
                "bug",
                f"@_**AgentKitChat Bot|5** [said]({srv.url}/#narrow/channel/10-dev/"
                f"topic/bug/near/{bot_ext}):\n```quote\nFixed\n```\nVerified!",
                sender_id=11,
                flags=[],
            )
            assert srv.wait_for(lambda: len(rt.calls) == 2)
            assert f"-> {reply_id}" in rt.calls[1][1]

            # In-memory edit preserves the quote-reply prefix line.
            sess.edit(reply_id, "Fixed in PR #43.")
            assert srv.edited_messages[-1][1] == f"{expected_prefix}\nFixed in PR #43."

        # Restart with a fresh adapter: editing the same reply fetches & keeps prefix!
        with _running(tmp_path, srv) as (core2, _, _, _):
            core2.edit("zulip-10", "bug", reply_id, "Fixed in PR #44.")
            assert srv.edited_messages[-1][1] == f"{expected_prefix}\nFixed in PR #44."


def test_file_uploads_429_retry_limits_and_edit_preservation(tmp_path: Path) -> None:
    sleeps: list[float] = []
    f1 = tmp_path / "notes.txt"
    f1.write_bytes(b"hello zulip upload\n")
    f2 = tmp_path / "data [1].bin"
    f2.write_bytes(b"\x00\x01\x02\x03")

    with FakeZulipServer(max_file_upload_size_mib=1) as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(
            credentials=srv.credentials,
            streams=[10],
            sleep=sleeps.append,
            poll_timeout=2.0,
        )
        with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
            adapter.bind(router)
            t = threading.Thread(target=adapter.run, daemon=True)
            t.start()
            assert adapter.wait_ready(timeout=5.0)
            try:
                core.receive("zulip-10", "files", "[@**Alice|11**] share logs")
                # Inject 429 on first upload to verify fp.seek(0) retry preserves bytes.
                srv.queue_fault(
                    "POST",
                    "/api/v1/user_uploads",
                    429,
                    {
                        "result": "error",
                        "code": "RATE_LIMIT_HIT",
                        "msg": "slow",
                        "retry-after": 0.05,
                    },
                )
                mid = core.post(
                    "zulip-10", "files", "Here are the files:", files=[str(f1), str(f2)]
                )
                assert sleeps == [0.05]
                assert len(srv.uploaded_files) == 2
                assert srv.uploaded_files[0]["data"] == b"hello zulip upload\n"
                assert srv.uploaded_files[1]["data"] == b"\x00\x01\x02\x03"
                u1 = srv.uploaded_files[0]["url"]
                u2 = srv.uploaded_files[1]["url"]
                assert srv.sent_messages[-1]["content"] == (
                    f"Here are the files:\n[notes.txt]({u1})\n[data \\[1\\].bin]({u2})"
                )

                # Files-only post (blank text) works cleanly.
                core.post("zulip-10", "files", "", files=[str(f1)])
                u3 = srv.uploaded_files[2]["url"]
                assert srv.sent_messages[-1]["content"] == f"[notes.txt]({u3})"

                # In-memory edit with has_files preserves upload links.
                core.edit("zulip-10", "files", mid, "Updated caption:")
                assert srv.edited_messages[-1][1] == (
                    f"Updated caption:\n[notes.txt]({u1})\n[data \\[1\\].bin]({u2})"
                )

                # Oversized file (> 1 MiB) fails before uploading.
                big = tmp_path / "big.bin"
                big.write_bytes(b"x" * (1024 * 1024 + 1))
                with pytest.raises(ValueError, match="exceeds the Zulip limit"):
                    core.post("zulip-10", "files", "too big", files=[str(big)])
            finally:
                adapter.stop()
                t.join(timeout=5.0)

        # After restart, editing a file-bearing message still preserves upload links.
        with _running(tmp_path / "data", srv) as (core2, _, _, _):
            core2.edit("zulip-10", "files", mid, "Caption after restart:")
            assert srv.edited_messages[-1][1] == (
                f"Caption after restart:\n[notes.txt]({u1})\n[data \\[1\\].bin]({u2})"
            )

    # Realm with uploads disabled (`max_file_upload_size_mib=0`) rejects attachments.
    with FakeZulipServer(max_file_upload_size_mib=0) as srv_no_up:
        srv_no_up.add_stream(10, "dev")
        with _running(tmp_path / "no_up", srv_no_up) as (core_no, _, _, _):
            core_no.receive("zulip-10", "files", "[@**Alice|11**] upload?")
            with pytest.raises(ValueError, match="file uploads disabled"):
                core_no.post("zulip-10", "files", "nope", files=[str(f1)])


def test_open_thread_dedup_operator_ping_and_create_gate(tmp_path: Path) -> None:
    with FakeZulipServer(max_topic_length=20) as srv:
        srv.add_stream(10, "dev")
        srv.add_stream(20, "ops")
        srv.add_stream(30, "secret", invite_only=True)
        srv.add_stream(40, "unlisted-secret", invite_only=True)
        srv.add_user(11, "Alice")
        srv.add_user(99, "Ops Lead")
        srv.add_topic(10, "Deploy Check")

        with _running(tmp_path, srv, streams=[10, 20, 30], operator_user_id=99) as (
            core,
            router,
            adapter,
            rt,
        ):
            # Channel resolution rules (explicitly listed private stream 30 is allowed).
            assert adapter.resolve_channel_project("zulip-10") == "zulip-10"
            assert adapter.resolve_channel_project("20") == "zulip-20"
            assert adapter.resolve_channel_project(10) == "zulip-10"
            assert adapter.resolve_channel_project("zulip-30") == "zulip-30"
            with pytest.raises(ValueError, match="multiple Zulip streams"):
                adapter.resolve_channel_project(None)
            with pytest.raises(ValueError, match="allowed stream"):
                adapter.resolve_channel_project("zulip-40")

            # Case-insensitive remote topic collision picks `Deploy Check (2)` and pings operator once.
            summary = router.open_thread("zulip-10", "deploy check", "Build succeeded.")
            assert summary.key == "deploy check (2)"
            assert srv.sent_messages[-1]["topic"] == "deploy check (2)"
            assert (
                srv.sent_messages[-1]["content"] == "@**Ops Lead|99**\nBuild succeeded."
            )

            # Second post in same opened topic does NOT ping operator again.
            core.post("zulip-10", "deploy check (2)", "Follow-up details.")
            assert srv.sent_messages[-1]["content"] == "Follow-up details."

            # Explicit operator mention in opener is not duplicated.
            s2 = router.open_thread(
                "zulip-10", "Alert", "FYI @**Ops Lead|99** disk full."
            )
            assert s2.key == "Alert"
            assert srv.sent_messages[-1]["content"] == "FYI @**Ops Lead|99** disk full."

            # Eager `--prompt` open without opener text pings operator on first agent post.
            s3 = router.open_thread("zulip-10", "Investigate", prompt="Check metrics")
            assert s3.key == "Investigate"
            assert srv.wait_for(lambda: len(rt.calls) == 1)
            sess = router.session(rt.calls[0][0])
            assert sess is not None
            sess.post("Metrics look healthy.", after="none")
            assert srv.sent_messages[-1]["topic"] == "Investigate"
            assert (
                srv.sent_messages[-1]["content"]
                == "@**Ops Lead|99**\nMetrics look healthy."
            )
            sess.post(
                "All clear.", after=core.list_messages("zulip-10", "Investigate")[-1].id
            )
            assert srv.sent_messages[-1]["content"] == "All clear."

            # Create gate blocks concurrent inbound message until `create_thread` exits.
            entered, release = threading.Event(), threading.Event()
            created_key: list[str] = []

            def hold_create() -> None:
                with adapter.create_thread("zulip-10", "Gated Topic") as key:
                    created_key.append(key)
                    entered.set()
                    assert release.wait(timeout=5.0)
                    core.ensure_thread("zulip-10", key, title=key)

            worker = threading.Thread(target=hold_create, daemon=True)
            worker.start()
            assert entered.wait(timeout=5.0)
            srv.add_message(
                10,
                "Gated Topic",
                "@**AgentKitChat Bot|5** racing reply",
                sender_id=11,
                flags=["mentioned"],
            )
            release.set()
            worker.join(timeout=5.0)
            assert created_key == ["Gated Topic"]
            assert srv.wait_for(
                lambda: len(core.list_messages("zulip-10", "Gated Topic")) == 1
            )

    # Single-stream adapter resolves channel_id=None to that sole stream.
    with FakeZulipServer() as srv1:
        srv1.add_stream(10, "solo")
        solo = ZulipAdapter(credentials=srv1.credentials, streams=[10])
        assert solo.resolve_channel_project(None) == "zulip-10"


def test_local_id_echo_reconciles_uncertain_sends_and_times_out_on_true_loss(
    tmp_path: Path,
) -> None:
    with FakeZulipServer(max_message_length=15) as srv:
        srv.add_stream(10, "dev")

        with _running(tmp_path, srv, local_echo_timeout=0.35) as (
            core,
            _,
            adapter,
            _,
        ):
            core.receive("zulip-10", "ops", "[@**Alice|11**] status?")

            # 1. Server accepts message, emits `local_message_id`, then drops TCP connection.
            srv.queue_fault("POST", "/api/v1/messages", "accept_then_drop")
            post_reqs_before = len(
                [
                    r
                    for r in srv.requests
                    if r["method"] == "POST" and r["path"] == "/api/v1/messages"
                ]
            )
            ext1 = adapter.send("zulip-10", "ops", "chunk-one")
            post_reqs_after = len(
                [
                    r
                    for r in srv.requests
                    if r["method"] == "POST" and r["path"] == "/api/v1/messages"
                ]
            )
            assert post_reqs_after - post_reqs_before == 1
            assert ext1 == str(srv.sent_messages[-1]["id"])
            assert srv.sent_messages[-1]["queue_id"] is not None
            assert srv.sent_messages[-1]["local_id"] is not None

            # 2. Server accepts message, emits `local_message_id`, then returns HTTP 502.
            srv.queue_fault("POST", "/api/v1/messages", "accept_then_502")
            ext2 = adapter.send("zulip-10", "ops", "chunk-two")
            assert ext2 == str(srv.sent_messages[-1]["id"])

            # 3. Multi-chunk send: chunk 1 succeeds, chunk 2 hits `accept_then_drop` -> reconciled!
            srv.queue_fault(
                "POST", "/api/v1/messages", 200, {"result": "success", "id": 700}
            )
            srv.queue_fault("POST", "/api/v1/messages", "accept_then_drop")
            ext_multi = adapter.send("zulip-10", "ops", "123456789012345abcdefgh")
            assert ext_multi == f"700,{srv.sent_messages[-1]['id']}"

            # 4. True 502 loss (no server write, no echo) still raises DeliveryUnknown after wait.
            srv.queue_fault("POST", "/api/v1/messages", 502)
            with pytest.raises(DeliveryUnknown) as exc_info:
                adapter.send("zulip-10", "ops", "lost-msg")
            assert exc_info.value.visible_ext_id is None

            # 5. Stale queue_id returning 400 BAD_EVENT_QUEUE_ID retries once without queue_id.
            srv.queue_fault(
                "POST",
                "/api/v1/messages",
                400,
                {"result": "error", "code": "BAD_EVENT_QUEUE_ID", "msg": "bad queue"},
            )
            ext_retry = adapter.send("zulip-10", "ops", "after-400")
            assert ext_retry == str(srv.sent_messages[-1]["id"])
            assert srv.sent_messages[-1]["queue_id"] is None
