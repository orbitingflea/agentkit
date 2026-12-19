"""Spec B3 tests: ChunkIO serialization, DeliveryUnknown, 3-path FD cleanup, and TypingLoops."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import discord
import pytest
from support.discord_harness import (
    FakeChannel,
    FakeClient,
    FakeGuild,
    HTTPError,
    running,
    wait_until,
)

import agentkit.chat._discord_loop as discord_loop
from agentkit.chat import DeliveryUnknown, PartialDelivery
from agentkit.chat._discord_chunks import (
    ChunkIO,
    close_attachments,
    dup_attachments,
    is_uncertain_error,
)
from agentkit.chat._discord_loop import LoopBridge, TypingLoops, wrap_http_timeout


def _make_thread(client: FakeClient, *, channel_id: int = 500) -> FakeChannel:
    guild = FakeGuild(1)
    client.guilds.append(guild)
    return FakeChannel(
        client,
        name="t",
        guild=guild,
        kind=discord.ChannelType.public_thread,
        channel_id=channel_id,
    )


def test_error_classification_definite_vs_uncertain() -> None:
    for exc in (
        TimeoutError("t"),
        OSError("reset"),
        aiohttp.ClientError("net"),
        discord.RateLimited(5.0),
        HTTPError(429),
        HTTPError(500),
        HTTPError(503),
    ):
        assert is_uncertain_error(exc) is True
    for exc in (HTTPError(400), HTTPError(403), HTTPError(404), ValueError("bad")):
        assert is_uncertain_error(exc) is False


def test_wrap_http_timeout_sets_client_timeout_and_preserves_explicit() -> None:
    seen: list[Any] = []

    async def fake_request(route: str, **kwargs: Any) -> str:
        seen.append((route, kwargs.get("timeout")))
        return "ok"

    client = SimpleNamespace(http=SimpleNamespace(request=fake_request))
    wrap_http_timeout(client, 12.5)
    asyncio.run(client.http.request("POST /messages"))
    explicit = aiohttp.ClientTimeout(total=3.0)
    asyncio.run(client.http.request("GET /channels", timeout=explicit))

    assert isinstance(seen[0][1], aiohttp.ClientTimeout)
    assert seen[0][1].total == 12.5
    assert seen[1][1] is explicit
    # Client without `.http` is a clean no-op.
    wrap_http_timeout(FakeClient(), 15.0)


def test_chunkio_send_edit_delete_partial_vs_delivery_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    thread = _make_thread(client)
    io = ChunkIO()

    async def run() -> None:
        # 1. send: uncertain on c_0 -> DeliveryUnknown(visible_ext_id=None).
        thread.send_errors = [TimeoutError("slow")]
        with pytest.raises(DeliveryUnknown) as e0:
            await io.send(client, thread.id, ["a", "b"], 1)
        assert e0.value.visible_ext_id is None
        assert not isinstance(e0.value, PartialDelivery)

        # 2. send: uncertain on c_1 -> DeliveryUnknown(visible_ext_id=sent[0]).
        thread.sent.clear()
        thread.send_errors = [None, aiohttp.ClientError("drop")]
        with pytest.raises(DeliveryUnknown) as e1:
            await io.send(client, thread.id, ["a", "b"], 1)
        assert e1.value.visible_ext_id == str(thread.sent[0].id)

        # 3. edit same-count: uncertain on old_0 -> DeliveryUnknown(old_ids).
        thread.edit_errors[101] = discord.RateLimited(10.0)
        with pytest.raises(DeliveryUnknown) as e2:
            await io.edit(client, thread.id, [101, 102], ["x", "y"])
        assert e2.value.visible_ext_id == "101,102"

        # 4. edit shrink with has_files=True: preserves attachment chunk old[-1]
        # and reports chronological surviving IDs on drop failure.
        thread.edits.clear()
        thread.deletes.clear()
        thread.delete_errors[203] = HTTPError(403)
        with pytest.raises(PartialDelivery) as e3:
            await io.edit(
                client, thread.id, [201, 202, 203, 204], ["one"], has_files=True
            )
        assert thread.edits == [(201, "one"), (204, "")]
        assert thread.deletes == [202]
        assert e3.value.ext_id == "201,203,204"

        thread.edits.clear()
        thread.deletes.clear()
        thread.delete_errors[203] = OSError("conn reset")
        with pytest.raises(DeliveryUnknown) as e4:
            await io.edit(
                client, thread.id, [201, 202, 203, 204], ["one"], has_files=True
            )
        assert e4.value.visible_ext_id == "201,203,204"

        # 5. edit growing: definite on old_0 rolls back overflow cleanly -> raw error.
        thread.sent.clear()
        thread.edits.clear()
        thread.deletes.clear()
        thread.messages = [SimpleNamespace(id=301, is_system=lambda: False)]
        thread.edit_errors[301] = HTTPError(400)
        with pytest.raises(HTTPError):
            await io.edit(client, thread.id, [301], ["a", "b", "c"], allow_append=True)
        added = [m.id for m in thread.sent]
        assert thread.deletes == [added[1], added[0]]

        # 6. edit growing: uncertain rollback error -> DeliveryUnknown with chronological IDs.
        thread.sent.clear()
        thread.deletes.clear()
        orig_partial = thread.get_partial_message

        def fail_second_rollback(mid: int) -> Any:
            if len(thread.sent) == 2 and mid == thread.sent[0].id:
                thread.delete_errors[mid] = HTTPError(500)
            return orig_partial(mid)

        thread.edit_errors[301] = HTTPError(400)
        monkeypatch.setattr(thread, "get_partial_message", fail_second_rollback)
        with pytest.raises(DeliveryUnknown) as e5:
            await io.edit(client, thread.id, [301], ["a", "b", "c"], allow_append=True)
        added2 = [m.id for m in thread.sent]
        assert thread.deletes == [added2[1]]
        assert e5.value.visible_ext_id == f"301,{added2[0]}"
        monkeypatch.setattr(thread, "get_partial_message", orig_partial)

        # 7. edit growing: uncertain overflow send skips rollback -> DeliveryUnknown.
        thread.sent.clear()
        thread.deletes.clear()
        thread.send_errors = [None, HTTPError(502)]
        with pytest.raises(DeliveryUnknown) as e6:
            await io.edit(client, thread.id, [301], ["a", "b", "c"], allow_append=True)
        assert thread.deletes == []
        assert e6.value.visible_ext_id == f"301,{thread.sent[0].id}"

        # 8. delete: uncertain on old_0 -> DeliveryUnknown(all IDs).
        thread.delete_errors[401] = TimeoutError("gone?")
        with pytest.raises(DeliveryUnknown) as e7:
            await io.delete(client, thread.id, [401, 402])
        assert e7.value.visible_ext_id == "401,402"

    asyncio.run(run())


def test_chunkio_serializes_per_thread_and_caller_expired_skips_rpc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_path = tmp_path / "payload.txt"
    file_path.write_bytes(b"hello")
    with running(tmp_path / "data", send_timeout=0.1) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        first_entered = threading.Event()
        release_first = asyncio.Event()
        orig_send = thread.send
        active = 0
        max_overlap = 0

        async def tracked_send(content: str | None = None, **kwargs: Any) -> Any:
            nonlocal active, max_overlap
            active += 1
            max_overlap = max(max_overlap, active)
            try:
                if content == "first":
                    first_entered.set()
                    await release_first.wait()
                return await orig_send(content, **kwargs)
            finally:
                active -= 1

        monkeypatch.setattr(thread, "send", tracked_send)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(h.adapter.send, project, key, "first")
            assert first_entered.wait(5.0)
            # Second write queues behind _thread_io_lock[tid], times out before starting,
            # and must issue ZERO RPCs once lock releases.
            with pytest.raises(DeliveryUnknown) as exp_err:
                h.adapter.send(project, key, "expired-second", files=[str(file_path)])
            assert isinstance(exp_err.value.cause, TimeoutError)
            assert exp_err.value.visible_ext_id is None
            h.loop.call_soon_threadsafe(release_first.set)
            with pytest.raises(DeliveryUnknown):
                f1.result(timeout=5.0)

        wait_until(lambda: thread.texts == ["first"])
        h.drain()
        h.drain()
        assert thread.texts == ["first"]
        assert max_overlap == 1


def test_three_path_fd_cleanup_preschedule_prestep_cancel_and_finally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = tmp_path / "f.txt"
    sample.write_bytes(b"data")

    # Path 3: LoopBridge.submit pre-schedule error handler (detached bridge).
    bridge = LoopBridge()
    with sample.open("rb") as raw:
        duped3 = dup_attachments([("f.txt", raw)])
        with pytest.raises(RuntimeError, match="not running"):
            bridge.submit(
                lambda _c, _e: ChunkIO().send(FakeClient(), 1, ["hi"], 1),
                timeout=1.0,
                on_done=lambda: close_attachments(duped3),
            )
        assert duped3[0][1].closed

    # Path 2: future.add_done_callback closes FDs when task is cancelled before first step.
    started_step1: list[bool] = []
    client = FakeClient()
    _make_thread(client, channel_id=77)
    loop = asyncio.new_event_loop()
    bridge.attach(loop, client)
    with sample.open("rb") as raw:
        duped2 = dup_attachments([("f.txt", raw)])

        async def never_runs(_c: Any, _e: threading.Event) -> str:
            started_step1.append(True)
            return "ok"

        err_box: list[BaseException] = []

        def worker() -> None:
            try:
                bridge.submit(
                    never_runs,
                    timeout=5.0,
                    on_done=lambda: close_attachments(duped2),
                )
            except CancelledError as exc:
                err_box.append(exc)

        queued = threading.Event()
        orig_call_soon = loop.call_soon_threadsafe

        def signal_queued(*args: Any, **kwargs: Any) -> Any:
            handle = orig_call_soon(*args, **kwargs)
            queued.set()
            return handle

        monkeypatch.setattr(loop, "call_soon_threadsafe", signal_queued)
        t = threading.Thread(target=worker)
        t.start()
        assert queued.wait(5.0)
        monkeypatch.setattr(loop, "call_soon_threadsafe", orig_call_soon)

        async def cancel_other_tasks() -> None:
            me = asyncio.current_task()
            for task in asyncio.all_tasks():
                if task is not me:
                    task.cancel()
            await asyncio.sleep(0.01)

        loop.run_until_complete(cancel_other_tasks())
        t.join(5.0)
        loop.close()
        assert not started_step1
        assert duped2[0][1].closed
        assert len(err_box) == 1

    # Path 1: coro finally closes FDs on caller_expired early exit before any RPC.
    with sample.open("rb") as raw:
        duped1 = dup_attachments([("f.txt", raw)])
        expired = threading.Event()
        expired.set()
        res = asyncio.run(
            ChunkIO().send(client, 77, ["hi"], 1, attachments=duped1, expired=expired)
        )
        assert res == ""
        assert duped1[0][1].closed


def test_typing_loops_flag_stop_never_cancels_in_flight_typing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(discord_loop, "TYPING_INTERVAL", 60.0)

    async def run() -> None:
        client = FakeClient()
        thread = _make_thread(client, channel_id=88)
        bridge = LoopBridge()
        bridge.attach(asyncio.get_running_loop(), client)
        typing = TypingLoops(bridge)

        entered = asyncio.Event()
        release = asyncio.Event()
        cancelled: list[bool] = []
        calls = 0

        async def gated_typing() -> None:
            nonlocal calls
            calls += 1
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        monkeypatch.setattr(thread, "typing", gated_typing)
        typing.set_busy(thread.id, True)
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        # Stopping via flag while channel.typing() is in flight must NOT cancel it.
        typing.set_busy(thread.id, False)
        await asyncio.sleep(0.02)
        assert not cancelled
        release.set()
        await typing.aclose()
        assert not cancelled
        assert calls == 1

        # Stopping during the 60 s idle sleep wakes immediately without waiting.
        calls = 0
        second_done = asyncio.Event()

        async def fast_typing() -> None:
            nonlocal calls
            calls += 1
            second_done.set()

        monkeypatch.setattr(thread, "typing", fast_typing)
        typing.set_busy(thread.id, True)
        await asyncio.wait_for(second_done.wait(), timeout=2.0)
        await asyncio.sleep(0.01)
        t0 = time.monotonic()
        await typing.aclose()
        assert time.monotonic() - t0 < 1.0
        assert calls == 1

    asyncio.run(run())


def test_shutdown_waits_for_active_chunkio_before_closing_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class TrackedClient(FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.http_closed = False

        async def close(self) -> None:
            if not self.http_closed:
                self.http_closed = True
                events.append("client_close")
            await super().close()

        async def __aexit__(self, *args: object) -> None:
            events.append("client_aexit")
            await super().__aexit__(*args)

    client = TrackedClient()
    with running(tmp_path / "data", client=client, send_timeout=2.0) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        entered = threading.Event()
        release = asyncio.Event()
        orig_send = thread.send

        async def slow_send(content: str | None = None, **kwargs: Any) -> Any:
            entered.set()
            await release.wait()
            if client.http_closed:
                raise RuntimeError("Session is closed")
            res = await orig_send(content, **kwargs)
            events.append("send_finished")
            return res

        monkeypatch.setattr(thread, "send", slow_send)
        send_done = threading.Event()

        def do_send() -> None:
            h.adapter.send(project, key, "inflight")
            send_done.set()

        sender = threading.Thread(target=do_send)
        sender.start()
        assert entered.wait(5.0)
        # Release the in-flight send slightly after stop begins.
        threading.Timer(0.08, lambda: h.loop.call_soon_threadsafe(release.set)).start()
    sender.join(5.0)
    assert send_done.is_set()
    assert events == ["send_finished", "client_close", "client_aexit"]


def test_submit_preserves_coroutine_timeout_and_visible_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path / "data", send_timeout=0.15) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        # Coroutine-raised TimeoutError on read-only path is not wrapped as DeliveryUnknown.
        async def fail_fetch(_cid: int) -> Any:
            raise TimeoutError("inner read timeout")

        monkeypatch.setattr(h.client, "fetch_channel", fail_fetch)
        with pytest.raises(TimeoutError, match="inner read timeout") as exc_info:
            h.adapter.resolve_channel_project(999999)
        assert not isinstance(exc_info.value, DeliveryUnknown)

        # Multi-chunk caller timeout surfaces already-committed chunk IDs.
        orig_send = thread.send
        release_second = asyncio.Event()
        first_id_box: list[int] = []

        async def slow_second(content: str | None = None, **kwargs: Any) -> Any:
            if not first_id_box:
                msg = await orig_send(content, **kwargs)
                first_id_box.append(msg.id)
                return msg
            await release_second.wait()
            return await orig_send(content, **kwargs)

        monkeypatch.setattr(thread, "send", slow_second)
        two_chunks = "a" * 2001
        with pytest.raises(DeliveryUnknown) as dup_err:
            h.adapter.send(project, key, two_chunks)
        assert first_id_box
        assert dup_err.value.visible_ext_id == str(first_id_box[0])
        h.loop.call_soon_threadsafe(release_second.set)


def test_typing_rebusy_waits_for_ready_and_propagates_task_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        ready = asyncio.Event()
        typing_calls = 0
        ready_calls = 0

        class SlowReadyClient(FakeClient):
            async def wait_until_ready(self) -> None:
                nonlocal ready_calls
                ready_calls += 1
                await ready.wait()

        client = SlowReadyClient()
        thread = _make_thread(client, channel_id=99)

        async def count_typing() -> None:
            nonlocal typing_calls
            typing_calls += 1

        monkeypatch.setattr(thread, "typing", count_typing)
        bridge = LoopBridge()
        bridge.attach(asyncio.get_running_loop(), client)
        typing = TypingLoops(bridge)

        typing.set_busy(thread.id, True)
        await asyncio.sleep(0.01)
        typing.set_busy(thread.id, False)
        await asyncio.sleep(0)
        typing.set_busy(thread.id, True)
        await asyncio.sleep(0.02)
        assert ready_calls >= 2
        assert typing_calls == 0

        me = asyncio.current_task()
        outer = next(
            t for t in asyncio.all_tasks() if t is not me and "keep_typing" in repr(t)
        )
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        await typing.aclose()

    asyncio.run(run())


def test_edit_timeout_preserves_existing_ids_and_concurrent_wait_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #502: outer edit timeout before any mutation preserves existing message_ids.
    with running(tmp_path / "edit_to", send_timeout=0.1) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        release = asyncio.Event()
        orig_pm = thread.get_partial_message

        def slow_pm(mid: int) -> Any:
            pm = orig_pm(mid)

            async def slow_edit(*, content: str) -> None:
                await release.wait()
                await pm.edit(content=content)

            return SimpleNamespace(edit=slow_edit, delete=pm.delete)

        monkeypatch.setattr(thread, "get_partial_message", slow_pm)
        with pytest.raises(DeliveryUnknown) as err:
            h.adapter.edit(project, key, "701,702", "short")
        assert err.value.visible_ext_id == "701,702"
        h.loop.call_soon_threadsafe(release.set)

    # #506: concurrent ChunkIO.wait_idle callers both wake when active write finishes.
    async def run_idle() -> None:
        client = FakeClient()
        thread = _make_thread(client, channel_id=506)
        io = ChunkIO()
        entered, gate = asyncio.Event(), asyncio.Event()

        async def slow_send(content: str | None = None, **_kw: Any) -> Any:
            entered.set()
            await gate.wait()
            return SimpleNamespace(id=1)

        monkeypatch.setattr(thread, "send", slow_send)
        writer = asyncio.create_task(io.send(client, thread.id, ["hi"], 1))
        await entered.wait()
        w1 = asyncio.create_task(io.wait_idle(timeout=2.0))
        w2 = asyncio.create_task(io.wait_idle(timeout=2.0))
        await asyncio.sleep(0.01)
        gate.set()
        await asyncio.wait_for(asyncio.gather(writer, w1, w2), timeout=2.0)

    asyncio.run(run_idle())
