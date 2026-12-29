"""End-to-end tests for the WeCom AI Bot long-connection bridge."""

from __future__ import annotations

import hashlib
import http.client
import http.server
import io
import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from support.chat import wait_until
from support.wecom import (
    FakeWeComGateway,
    encrypt_wecom,
    msg_frame,
    running_bridge,
    text_frame,
)

import agentkit.chat._wecom_ws as ws_mod
import agentkit.chat.wecom as wecom_mod
from agentkit.chat import Core, DeliveryUnknown, PartialDelivery, Router
from agentkit.chat._prompts import wecom_system_prompt
from agentkit.chat._wecom_mcp import WeComMsgMcpClient
from agentkit.chat._wecom_ws import (
    CMD_EVENT_CALLBACK,
    CMD_SEND_MSG,
    CMD_UPLOAD_INIT,
    WeComApiError,
    WeComWSClient,
)
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter


def test_wecom_e2e_single_group_media_and_attachments(tmp_path: Path) -> None:
    gateway = FakeWeComGateway()
    gateway.start()
    key = bytes(range(32))
    img_bytes = b"\x89PNG\r\n\x1a\nfake-image-payload"
    encrypted_img, aeskey = encrypt_wecom(img_bytes, key)

    class _MediaHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header(
                "Content-Disposition",
                "attachment; filename*=UTF-8''%E5%9B%BE%E7%89%87.png",
            )
            self.end_headers()
            self.wfile.write(encrypted_img)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    media_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MediaHandler)
    media_port = media_srv.server_address[1]
    media_thread = threading.Thread(target=media_srv.serve_forever, daemon=True)
    media_thread.start()

    data_dir = tmp_path / "data"
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=data_dir,
        ws_url=gateway.url,
        allowed_user_ids=("alice", "bob"),
        heartbeat_interval=0.15,
        send_timeout=5.0,
    )
    seen_turns: list[tuple[str, str]] = []
    turn_event = threading.Event()

    def on_turn(session_id: str, input_text: str, env: Any) -> None:
        seen_turns.append((session_id, input_text))
        if len(seen_turns) >= 2:
            turn_event.set()

    runtime = MockRuntime(on_turn=on_turn)
    run_thread = threading.Thread(target=adapter.run, daemon=True)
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
            run_thread.start()
            assert adapter.client.wait_ready(15.0)

            gateway.push_frame(
                msg_frame(
                    "cb-0",
                    {
                        "msgid": "ignored-1",
                        "chattype": "single",
                        "from": {"userid": "stranger"},
                        "msgtype": "text",
                        "text": {"content": "should be ignored"},
                    },
                )
            )
            group_body = {
                "msgid": "msg-group-1",
                "chattype": "group",
                "chatid": "wr-team-1",
                "from": {"userid": "bob"},
                "msgtype": "text",
                "text": {"content": "@bot hello team"},
            }
            gateway.push_frame(msg_frame("cb-1", group_body))
            gateway.push_frame(msg_frame("cb-1-dup", group_body))
            gateway.push_frame(
                msg_frame(
                    "cb-2",
                    {
                        "msgid": "msg-dm-1",
                        "chattype": "single",
                        "from": {"userid": "alice"},
                        "msgtype": "image",
                        "image": {
                            "url": f"http://127.0.0.1:{media_port}/download",
                            "aeskey": aeskey,
                        },
                    },
                )
            )

            assert turn_event.wait(15.0)
            time.sleep(0.25)
            assert len(seen_turns) == 2
            seen_turns.sort(key=lambda turn: ".png" in turn[1])
            assert "[bob] @bot hello team" in seen_turns[0][1]
            assert "Other open threads" not in seen_turns[1][1]
            assert ".png" in seen_turns[1][1]
            saved_files = list((data_dir / "wecom_media").glob("*.png"))
            assert len(saved_files) == 1
            assert saved_files[0].read_bytes() == img_bytes
            assert gateway.pings >= 1

            group_proj = adapter.chat_project("group", "wr-team-1")
            attach = tmp_path / "reply.png"
            attach.write_bytes(b"png-bytes-123")
            msg_id = core.post(
                group_proj,
                "wr-team-1",
                "reply text",
                files=[str(attach)],
            )
            assert msg_id

            sent_cmds = [f for f in gateway.received if f.get("cmd") == CMD_SEND_MSG]
            assert len(sent_cmds) == 2
            assert sent_cmds[0]["body"] == {
                "chatid": "wr-team-1",
                "msgtype": "markdown",
                "markdown": {"content": "reply text"},
            }
            assert sent_cmds[1]["body"]["chatid"] == "wr-team-1"
            assert sent_cmds[1]["body"]["msgtype"] == "image"
            up = next(iter(gateway.uploads.values()))
            assert up["assembled"] == b"png-bytes-123"
            assert up["meta"]["md5"] == hashlib.md5(b"png-bytes-123").hexdigest()

            assert not adapter.can_edit("any", "anything")
            with pytest.raises(ValueError, match="does not support editing"):
                core.edit(group_proj, "wr-team-1", msg_id, "updated")

            long_reply = "repeated outbound text long enough for repost guard " * 6
            core.post(group_proj, "wr-team-1", long_reply)
            core.post(group_proj, "wr-team-1", long_reply)

            with pytest.raises(ValueError, match="non-empty"):
                adapter.send(group_proj, "wr-team-1", "   \n  ")

            gateway.close_active()
            wait_until(lambda: gateway.connections >= 2)

            conns_before = gateway.connections
            gateway.push_frame(
                {
                    "cmd": CMD_EVENT_CALLBACK,
                    "headers": {"req_id": "ev-1"},
                    "body": {
                        "msgtype": "event",
                        "event": {"eventtype": "disconnected_event"},
                    },
                }
            )
            run_thread.join(timeout=5.0)
            assert not run_thread.is_alive()
            assert gateway.connections == conns_before
    finally:
        adapter.stop()
        run_thread.join(timeout=5.0)
        media_srv.shutdown()
        media_thread.join(timeout=5.0)
        gateway.stop()


def test_displaced_before_the_subscribe_reply_stops_at_once() -> None:
    class DisplacingGateway(FakeWeComGateway):
        async def _handle(self, ws: Any) -> None:
            event = {"msgtype": "event", "event": {"eventtype": "disconnected_event"}}
            await ws.send(json.dumps({"cmd": CMD_EVENT_CALLBACK, "body": event}))
            await ws.wait_closed()

    gateway = DisplacingGateway()
    gateway.start()
    client = WeComWSClient(
        bot_id="b", secret="s", ws_url=gateway.url, send_timeout=30.0
    )
    runner = threading.Thread(target=client.run_forever, daemon=True)
    try:
        runner.start()
        runner.join(timeout=10.0)
        assert not runner.is_alive()
    finally:
        client.stop()
        gateway.stop()


def test_unanswered_upload_step_keeps_the_connection() -> None:
    gateway = FakeWeComGateway(silent_cmds=(CMD_UPLOAD_INIT,))
    gateway.start()
    client = WeComWSClient(
        bot_id="aib-test", secret="sec-test", ws_url=gateway.url, send_timeout=2.0
    )
    runner = threading.Thread(target=client.run_forever, daemon=True)
    try:
        runner.start()
        assert client.wait_ready(15.0)
        with pytest.raises(TimeoutError, match="waiting for ack"):
            client.upload_and_send_media("alice", "a.txt", b"hello")
        assert client.send_markdown("alice", "still here")
        assert gateway.connections == 1
    finally:
        client.stop()
        runner.join(timeout=10.0)
        gateway.stop()


def test_wecom_auth_fail_fast_and_delivery_errors(tmp_path: Path) -> None:
    bad_gw = FakeWeComGateway(expected_bot_id="right", expected_secret="right")
    bad_gw.start()
    try:
        client = WeComWSClient(
            bot_id="wrong",
            secret="wrong",
            ws_url=bad_gw.url,
            send_timeout=5.0,
        )
        with pytest.raises(WeComApiError) as exc_info:
            client.run_forever()
        assert exc_info.value.errcode == 853000
    finally:
        bad_gw.stop()

    partial_gw = FakeWeComGateway(fail_send_after=1)
    partial_gw.start()
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path / "p",
        ws_url=partial_gw.url,
        send_timeout=5.0,
    )
    t = threading.Thread(target=adapter.run, daemon=True)
    t.start()
    try:
        assert adapter.client.wait_ready(5.0)
        assert not adapter.owns_project("wecom-private")
        dm_proj = adapter.chat_project("single", "alice")
        with pytest.raises(PartialDelivery) as p_err:
            adapter.send(
                dm_proj,
                "alice",
                "first",
                files=[("a.txt", io.BytesIO(b"hello"))],
            )
        assert p_err.value.ext_id
        before_sent = len(partial_gw.received)
        with pytest.raises(ValueError, match="exceeds WeCom upload limit"):
            adapter.send(
                dm_proj,
                "alice",
                "should not send",
                files=[
                    (
                        "huge.bin",
                        io.BytesIO(
                            b"x"
                            * (
                                wecom_mod.UPLOAD_CHUNK_BYTES
                                * wecom_mod.MAX_UPLOAD_CHUNKS
                                + 1
                            )
                        ),
                    )
                ],
            )
        assert len(partial_gw.received) == before_sent
    finally:
        adapter.stop()
        t.join(timeout=5.0)
        partial_gw.stop()

    timeout_gw = FakeWeComGateway(silent_cmds=(CMD_SEND_MSG,))
    timeout_gw.start()
    t_adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path / "t",
        ws_url=timeout_gw.url,
        send_timeout=0.3,
    )
    t2 = threading.Thread(target=t_adapter.run, daemon=True)
    t2.start()
    try:
        assert t_adapter.client.wait_ready(5.0)
        with pytest.raises(DeliveryUnknown):
            t_adapter.send(t_adapter.chat_project("single", "alice"), "alice", "hello")
    finally:
        t_adapter.stop()
        t2.join(timeout=5.0)
        timeout_gw.stop()


def test_each_login_starts_the_reconnect_delay_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class DroppingGateway(FakeWeComGateway):
        async def _handle(self, ws: Any) -> None:
            headers = json.loads(await ws.recv())["headers"]
            await ws.send(json.dumps({"headers": headers, "errcode": 0}))
            await ws.close(code=1011)

    monkeypatch.setattr(ws_mod, "_RECONNECT_BASE_DELAY", 0.01)
    gateway = DroppingGateway()
    gateway.start()
    client = WeComWSClient(bot_id="b", secret="s", ws_url=gateway.url)
    runner = threading.Thread(target=client.run_forever, daemon=True)

    def attempts() -> list[Any]:
        return [
            record.args[0]
            for record in caplog.records
            if isinstance(record.args, tuple) and "attempt" in str(record.msg)
        ]

    try:
        runner.start()
        wait_until(lambda: len(attempts()) >= 3, timeout=15.0)
        assert set(attempts()) == {1}
    finally:
        client.stop()
        runner.join(timeout=5.0)
        gateway.stop()


@pytest.mark.parametrize("step", ["ingest_message", "wake"])
def test_a_message_that_failed_is_taken_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, step: str
) -> None:
    def incomplete_read(*_args: Any, **_kwargs: Any) -> Any:
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(urllib.request, "urlopen", incomplete_read)
    gateway = FakeWeComGateway()
    gateway.start()
    adapter = WeComAdapter(
        bot_id="aib-test", secret="sec-test", data_dir=tmp_path, ws_url=gateway.url
    )
    failed, turns = threading.Event(), []
    parts = [
        {"msgtype": "text", "text": {"content": "caption"}},
        {"msgtype": "image", "image": {"url": "http://127.0.0.1:1/img.png"}},
    ]
    body = {
        "msgid": "m-1",
        "chattype": "single",
        "from": {"userid": "alice"},
        "msgtype": "mixed",
        "mixed": {"msg_item": parts},
    }
    try:
        with running_bridge(
            adapter, tmp_path, lambda _sid, text, _env: turns.append(text)
        ) as (_, router):
            real, ingest = getattr(router, step), router.ingest_message
            stored: list[Any] = []

            def store(*args: Any, **opts: Any) -> Any:
                stored.append(args)
                return ingest(*args, **opts)

            monkeypatch.setattr(router, "ingest_message", store)

            def flaky(*args: Any, **opts: Any) -> Any:
                if not failed.is_set():
                    failed.set()
                    raise RuntimeError("transient failure")
                return real(*args, **opts)

            monkeypatch.setattr(router, step, flaky)
            gateway.push_frame(msg_frame("r-1", body))
            assert failed.wait(15.0)
            assert turns == []

            def pushed_again() -> bool:
                gateway.push_frame(msg_frame("r-1", body))
                return bool(turns)

            wait_until(pushed_again, timeout=15.0, interval=0.1)
            assert len(stored) == (1 if step == "wake" else 0)
    finally:
        gateway.stop()
    assert "caption" in turns[0] and "download failed:" in turns[0]


def test_slow_turn_holds_up_no_other_chat(tmp_path: Path) -> None:
    gateway = FakeWeComGateway()
    gateway.start()
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path,
        ws_url=gateway.url,
    )
    slow_began, slow_may_end, other_began = (threading.Event() for _ in range(3))

    def on_turn(_sid: str, text: str, _env: Any) -> None:
        if "slow question" in text:
            slow_began.set()
            slow_may_end.wait(15.0)
        else:
            other_began.set()

    try:
        with running_bridge(adapter, tmp_path, on_turn):
            gateway.push_frame(text_frame("m-1", "slow question", user="alice"))
            assert slow_began.wait(15.0)
            gateway.push_frame(text_frame("m-2", "quick question", user="bob"))
            assert other_began.wait(10.0)
            slow_may_end.set()
    finally:
        slow_may_end.set()
        gateway.stop()


def test_full_queue_drops_and_accepts_the_message_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(wecom_mod, "_QUEUE_CAP", 1)
    gateway = FakeWeComGateway()
    gateway.start()
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path,
        ws_url=gateway.url,
    )
    began, may_go_on, dropped = (threading.Event() for _ in range(3))
    stored: list[str] = []

    def on_error(message: str, *_args: Any) -> None:
        assert "queue is full" in message
        dropped.set()

    def wait_stored(count: int) -> None:
        wait_until(lambda: len(stored) >= count, timeout=15.0)

    monkeypatch.setattr(wecom_mod.logger, "error", on_error)
    try:
        with running_bridge(adapter, tmp_path, lambda *_: None) as (_, router):
            real_ingest = router.ingest_message

            def slow_ingest(project: str, key: str, text: str, **opts: Any) -> Any:
                began.set()
                may_go_on.wait(15.0)
                ingested = real_ingest(project, key, text, **opts)
                stored.append(opts["ext_id"])
                return ingested

            monkeypatch.setattr(router, "ingest_message", slow_ingest)
            gateway.push_frame(text_frame("m-1", "one", user="alice"))
            assert began.wait(15.0)
            gateway.push_frame(text_frame("m-2", "two", user="alice"))
            gateway.push_frame(text_frame("m-3", "three", user="alice"))
            assert dropped.wait(10.0)
            may_go_on.set()
            wait_stored(2)
            assert stored == ["m-1", "m-2"]
            gateway.push_frame(text_frame("m-3", "three", user="alice"))
            wait_stored(3)
            assert stored == ["m-1", "m-2", "m-3"]
    finally:
        may_go_on.set()
        gateway.stop()


def test_send_refuses_the_project_of_another_chat(tmp_path: Path) -> None:
    adapter = WeComAdapter(bot_id="aib-test", secret="sec-test", data_dir=tmp_path)
    for kind in ("group", "single"):
        project = adapter.chat_project(kind, "wr-family")
        assert adapter.owns_project(project)
        with pytest.raises(ValueError, match="does not belong to this chat"):
            adapter.send(project, "wr-work", "private", files=[("a", io.BytesIO(b"x"))])
        with pytest.raises(RuntimeError, match="not connected"):
            adapter.send(project, "wr-family", "hello")


def test_group_replay_skips_history_query_via_has_ext_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = FakeWeComGateway()
    gateway.start()
    queries: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        WeComMsgMcpClient,
        "list_messages",
        lambda _s, cid, a, b: queries.append((cid, a, b)) or [],
    )
    adapter = WeComAdapter(
        bot_id="aib-test",
        secret="sec-test",
        data_dir=tmp_path,
        ws_url=gateway.url,
        msg_mcp_url="http://127.0.0.1:1",
    )
    proj = adapter.chat_project("group", "wr-replay")
    dm_proj = adapter.chat_project("single", "bob")
    try:
        with running_bridge(adapter, tmp_path, lambda *_: None) as (core, router):
            checked: list[tuple[str, bool]] = []
            real_has_ext = core.has_ext_id

            def spy_has_ext(project: str, tid: str, ext_id: str) -> bool:
                res = real_has_ext(project, tid, ext_id)
                checked.append((ext_id, res))
                return res

            monkeypatch.setattr(core, "has_ext_id", spy_has_ext)
            router.ingest_message(
                proj, "wr-replay", "same", title="team", ext_id="orig-1", addressed=True
            )
            gateway.push_frame(
                msg_frame(
                    "cb-replay",
                    {
                        "msgid": "orig-1",
                        "chatid": "wr-replay",
                        "chattype": "group",
                        "from": {"userid": "bob"},
                        "msgtype": "text",
                        "text": {"content": "same"},
                        "create_time": 1797984000,
                    },
                )
            )
            gateway.push_frame(text_frame("sentinel", "done", user="bob"))
            wait_until(lambda: bool(core.list_messages(dm_proj, "bob")))
            assert checked == [("orig-1", True)]
            assert queries == []
            assert [m.text for m in core.list_messages(proj, "wr-replay")] == ["same"]
    finally:
        gateway.stop()
