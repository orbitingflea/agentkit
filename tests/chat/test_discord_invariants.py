"""Invariant regression tests for Discord I2 (#325, #328), #345, #350, and I11."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import discord
import pytest
from support.discord_harness import (
    FakeClient,
    HTTPError,
    http_error,
    running,
    sf,
    tagged,
    wait_until,
)

import agentkit.chat._discord_catchup as discord_catchup
from agentkit.chat import Core, DeliveryUnknown, MockRuntime, PartialDelivery, Router
from agentkit.chat._adapter_port import AdapterPort
from agentkit.chat._discord_catchup import MAX_SYNC_RETRIES
from agentkit.chat._discord_directory import ThreadIndex
from agentkit.chat._discord_ingest import ThreadIngest
from agentkit.chat._discord_loop import LoopBridge
from agentkit.chat._discord_names import DiscordCodec
from agentkit.chat._discord_settings import DiscordSettings
from agentkit.chat._discord_wire import EditPlan, plan_edit
from agentkit.chat._names import NameSync
from agentkit.chat.discord import DiscordAdapter


@pytest.mark.parametrize(
    ("old_ids", "chunks", "has_files", "expected"),
    [
        ([10], ["a"], False, EditPlan(((10, "a"),), ())),
        ([10], ["a"], True, EditPlan(((10, "a"),), ())),
        ([10, 20, 30], ["a"], False, EditPlan(((10, "a"),), (20, 30))),
        ([10, 20, 30], ["a", "b"], False, EditPlan(((10, "a"), (20, "b")), (30,))),
        (
            [10, 20, 30],
            ["a", "b", "c"],
            False,
            EditPlan(((10, "a"), (20, "b"), (30, "c")), ()),
        ),
        ([10, 20], ["a"], True, EditPlan(((10, "a"), (20, "")), ())),
        ([10, 20, 30], ["a"], True, EditPlan(((10, "a"), (30, "")), (20,))),
        ([10, 20, 30], ["a", "b"], True, EditPlan(((10, "a"), (30, "b")), (20,))),
        (
            [10, 20, 30, 40],
            ["a", "b"],
            True,
            EditPlan(((10, "a"), (40, "b")), (20, 30)),
        ),
        (
            [10, 20, 30, 40],
            ["a", "b", "c"],
            True,
            EditPlan(((10, "a"), (20, "b"), (40, "c")), (30,)),
        ),
    ],
)
def test_plan_edit_preserves_reply_anchor_and_attachments(
    old_ids: list[int],
    chunks: list[str],
    has_files: bool,
    expected: EditPlan,
) -> None:
    plan = plan_edit(old_ids, chunks, has_files=has_files)
    assert plan == expected
    assert plan.kept_ids[0] == old_ids[0]
    if has_files:
        assert plan.kept_ids[-1] == old_ids[-1]
    assert sorted((*plan.kept_ids, *plan.drops)) == sorted(old_ids)


def test_plan_edit_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="old_ids"):
        plan_edit([], ["a"], has_files=False)
    with pytest.raises(ValueError, match="chunks"):
        plan_edit([10], [], has_files=False)
    with pytest.raises(ValueError, match="exceeding the original 1"):
        plan_edit([10], ["a", "b"], has_files=False)


def test_shrink_edit_preserves_reply_anchor_and_file_chunk_end_to_end(
    tmp_path: Path,
) -> None:
    adapter = DiscordAdapter(token="t", guild_ids=[1])
    assert AdapterPort(adapter).supports_edit_has_files is True

    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        # Reply with 3 chunks shrunk to 1 chunk keeps chunk 0 so reply anchor survives.
        target = h.core.post(project, key, "original")
        thread.sent.clear()
        three = ("a" * 1900 + "\n") * 3
        reply_msg = h.core.post(project, key, three, reply_to=target)
        reply_ids = [m.id for m in thread.sent]
        assert len(reply_ids) == 3

        h.core.edit(project, key, reply_msg, "shrunk reply")
        assert thread.edits[-1] == (reply_ids[0], "shrunk reply")
        assert thread.deletes == [reply_ids[1], reply_ids[2]]
        assert h.core.list_message_records(project, key)[-1][1] == str(reply_ids[0])

        # Human replying to chunk 0 still resolves to `reply_msg` in Core.
        follow = h.message("got it", channel=thread, kind=discord.MessageType.reply)
        follow.reference = SimpleNamespace(message_id=reply_ids[0], resolved=None)
        h.deliver(follow)
        assert h.core.list_messages(project, key)[-1].reply_to == reply_msg

        # With files (`has_files=True`), shrinking keeps both chunk 0 and last chunk.
        thread.edits.clear()
        thread.deletes.clear()
        ext = "101,102,103,104"
        kept = h.adapter.edit(project, key, ext, "one", has_files=True)
        assert kept == "101,104"
        assert thread.edits == [(101, "one"), (104, "")]
        assert thread.deletes == [102, 103]

        thread.edits.clear()
        thread.deletes.clear()
        two = ("b" * 1900 + "\n") * 2
        kept_two = h.adapter.edit(project, key, ext, two, has_files=True)
        assert kept_two == "101,104"
        assert thread.edits == [(101, "b" * 1900 + "\n"), (104, "b" * 1900 + "\n")]
        assert thread.deletes == [102, 103]

        with pytest.raises(TypeError, match="has_files must be a bool"):
            h.adapter.edit(project, key, "101", "hi", has_files=cast(Any, "yes"))
        with pytest.raises(TypeError, match="allow_append must be a bool"):
            h.adapter.edit(project, key, "101", "hi", allow_append=cast(Any, "yes"))
        with pytest.raises(ValueError, match="newest text message"):
            h.adapter.edit(project, key, "101", two, has_files=True, allow_append=True)


def test_partial_delivery_on_send_edit_and_delete_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        three = ("a" * 1900 + "\n") * 3

        # 1. Definite send failure on chunk 0 raises raw error (no mutation).
        thread.send_errors = [HTTPError(400)]
        with pytest.raises(HTTPError):
            h.adapter.send(project, key, three)
        assert thread.sent == []

        # 2. Definite send failure on chunk 2 raises PartialDelivery with chunks 0..1.
        thread.send_errors = [None, None, HTTPError(403)]
        with pytest.raises(PartialDelivery) as exc_send:
            h.adapter.send(project, key, three)
        sent_ids = [m.id for m in thread.sent]
        assert len(sent_ids) == 2
        assert exc_send.value.ext_id == f"{sent_ids[0]},{sent_ids[1]}"
        assert isinstance(exc_send.value.cause, HTTPError)

        # 3. Definite edit failure on edit 0 raises raw error (no mutation).
        thread.edit_errors[201] = HTTPError(400)
        with pytest.raises(HTTPError):
            h.adapter.edit(project, key, "201,202,203", three)

        # 4. Definite edit failure on edit 1 raises PartialDelivery with all original IDs.
        thread.edit_errors[202] = HTTPError(403)
        with pytest.raises(PartialDelivery) as exc_edit_mid:
            h.adapter.edit(project, key, "201,202,203", three)
        assert exc_edit_mid.value.ext_id == "201,202,203"
        assert isinstance(exc_edit_mid.value.cause, HTTPError)

        # 5. Definite shrink drop failure reports exact surviving IDs (issue #328).
        thread.edits.clear()
        thread.deletes.clear()
        thread.delete_errors[303] = HTTPError(403)
        with pytest.raises(PartialDelivery) as exc_drop:
            h.adapter.edit(project, key, "301,302,303", "short")
        assert thread.edits == [(301, "short")]
        assert thread.deletes == [302]
        assert exc_drop.value.ext_id == "301,303"
        assert isinstance(exc_drop.value.cause, HTTPError)

        # 6. Definite delete failure on chunk 0 raises raw error; chunk 2 raises PartialDelivery.
        thread.deletes.clear()
        thread.delete_errors[401] = HTTPError(403)
        with pytest.raises(HTTPError):
            h.adapter.delete(project, key, "401,402,403")

        thread.delete_errors[402] = HTTPError(404)
        thread.delete_errors[403] = HTTPError(403)
        with pytest.raises(PartialDelivery) as exc_del:
            h.adapter.delete(project, key, "401,402,403")
        assert thread.deletes == [401]
        assert exc_del.value.ext_id == "403"
        assert isinstance(exc_del.value.cause, HTTPError)

        # 7. Tail append definite failure on existing chunk 1 skips rollback (Spec B3).
        thread.sent.clear()
        thread.edits.clear()
        thread.deletes.clear()
        thread.messages.append(SimpleNamespace(id=502, is_system=lambda: False))
        thread.edit_errors[502] = HTTPError(403)
        with pytest.raises(PartialDelivery) as exc_append_mid:
            h.adapter.edit(project, key, "501,502", three, allow_append=True)
        (overflow,) = thread.sent
        assert thread.edits == [(501, "a" * 1900 + "\n")]
        assert thread.deletes == []
        assert exc_append_mid.value.ext_id == f"501,502,{overflow.id}"
        assert isinstance(exc_append_mid.value.cause, HTTPError)

        # 8. Tail append old_0 definite failure with rollback failure keeps surviving overflow IDs.
        thread.sent.clear()
        thread.edits.clear()
        thread.deletes.clear()
        thread.messages.append(SimpleNamespace(id=601, is_system=lambda: False))
        orig_partial = thread.get_partial_message

        def fail_edit_and_rollback(mid: int) -> Any:
            if mid != 601:
                thread.delete_errors[mid] = HTTPError(403)
            return orig_partial(mid)

        thread.edit_errors[601] = HTTPError(400)
        monkeypatch.setattr(thread, "get_partial_message", fail_edit_and_rollback)
        with pytest.raises(PartialDelivery) as exc_append_rb:
            h.adapter.edit(project, key, "601", three, allow_append=True)
        extra_ids = [m.id for m in thread.sent]
        assert len(extra_ids) == 2
        assert exc_append_rb.value.ext_id == f"601,{extra_ids[0]},{extra_ids[1]}"
        assert isinstance(exc_append_rb.value.cause, HTTPError)

        # 9. Uncertain 5xx failures raise distinct DeliveryUnknown (not PartialDelivery).
        monkeypatch.setattr(thread, "get_partial_message", orig_partial)
        thread.sent.clear()
        thread.send_errors = [None, HTTPError(503)]
        with pytest.raises(DeliveryUnknown) as exc_unk:
            h.adapter.send(project, key, three)
        assert not isinstance(exc_unk.value, PartialDelivery)
        assert exc_unk.value.visible_ext_id == str(thread.sent[0].id)


def test_backfill_retry_delays_follow_exact_exponential_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(discord_catchup, "RETRY_BASE", 0.01)
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def record_sleep(delay: float) -> None:
        if delay > 0:
            delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        attempts = 0

        async def fail_history(**kwargs: Any) -> Any:
            nonlocal attempts
            _ = kwargs
            attempts += 1
            raise http_error(discord.HTTPException, 500, 0)
            yield  # pragma: no cover

        monkeypatch.setattr(thread, "history", fail_history)
        h.guild.active = [thread]
        h.fire("ready").result(timeout=5)
        wait_until(lambda: attempts == MAX_SYNC_RETRIES)

    assert delays == [0.01, 0.02, 0.04]


def test_transient_outage_blocks_live_gap_and_dedups_via_core_on_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(discord_catchup, "RETRY_BASE", 0.005)

    with running(tmp_path) as h:
        starter = h.message("start", mention=True)
        starter.id = sf(0)
        h.deliver(starter)
        (thread,) = h.client.created
        missed = h.message("missed outage", channel=thread)
        missed.id = sf(1_000)
        thread.messages = [missed]
        h.guild.active = [thread]

        real_history = thread.history
        outage, failed = True, 0

        async def flaky_history(**kwargs: Any) -> Any:
            nonlocal failed
            if outage:
                failed += 1
                raise http_error(discord.HTTPException, 500, 0)
            async for item in real_history(**kwargs):
                yield item

        monkeypatch.setattr(thread, "history", flaky_history)
        h.fire("connect").result(timeout=5)
        h.fire("ready").result(timeout=5)
        wait_until(lambda: failed == MAX_SYNC_RETRIES)

        # Live message waits behind catch-up backoff until outage clears (no gap!).
        live = h.message("live after outage", channel=thread)
        live.id = sf(2_000)
        thread.messages.append(live)
        live_fut = h.fire("message", live)
        wait_until(lambda: failed > MAX_SYNC_RETRIES)
        assert not live_fut.done()
        assert h.user_texts(thread) == tagged(h, "start")

        outage = False
        live_fut.result(timeout=5)
        # Re-delivering live message is deduped cleanly by Core without seen_ext_ids.
        h.deliver(live)
        assert h.user_texts(thread) == tagged(
            h, "start", "missed outage", "live after outage"
        )


def test_shutdown_stops_inbound_during_drain_and_avoids_double_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #501 + #505: stop() rejects inbound during drain and avoids a second wait_idle.
    with running(tmp_path / "drain", send_timeout=0.12) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        entered = threading.Event()
        never = asyncio.Event()

        async def hang_send(_c: str | None = None, **_kw: Any) -> Any:
            entered.set()
            await never.wait()
            return SimpleNamespace(id=1)

        monkeypatch.setattr(thread, "send", hang_send)
        sender = threading.Thread(
            target=lambda: pytest.raises(
                DeliveryUnknown, h.adapter.send, project, key, "stuck"
            )
        )
        sender.start()
        assert entered.wait(5.0)
        t0 = time.monotonic()
        h.adapter.stop()
        h.deliver(h.message("ignored during stop", channel=thread))
        sender.join(timeout=2.0)
        # Must not wait 2 * send_timeout on shutdown when stop() already drained.
        assert time.monotonic() - t0 < 0.22
        assert h.user_texts(thread) == tagged(h, "topic")

    # #504: LoopBridge orders submit vs stop_client under lock.
    bridge = LoopBridge()
    loop = asyncio.new_event_loop()
    client = FakeClient()
    bridge.attach(loop, client)
    order: list[str] = []

    async def before_close() -> None:
        order.append("drain")

    async def closed() -> None:
        order.append("close")

    monkeypatch.setattr(client, "close", closed)

    async def run_order() -> None:
        bridge.stop_client(before_close)
        with pytest.raises(RuntimeError, match="not running"):
            bridge.submit(lambda _c, _e: asyncio.sleep(0), timeout=1.0)
        await asyncio.sleep(0.02)

    loop.run_until_complete(run_order())
    loop.close()
    assert order == ["drain", "close"]


def test_thread_index_and_ingest_enforce_i11_caps(tmp_path: Path) -> None:
    async def noop_adopt(_k: str, _b: str, _ks: Any) -> None:
        return

    index = ThreadIndex(
        project="discord",
        guild_ids=frozenset({1}),
        adopt_fn=noop_adopt,
        max_entries=4,
    )
    adapter = DiscordAdapter(token="t", guild_ids=[1])
    with (
        Core(data_dir=tmp_path, adapter=adapter) as core,
        Router(core, data_dir=tmp_path, runtime=MockRuntime()) as router,
    ):
        index.bind(router)
        project = "discord-1-10"
        for i in range(1, 13):
            key = str(1000 + i)
            core.ensure_thread(project, key, title=f"T{i}")
            index.remember_place(key, (1, 10))
            index.add_known_key(project, key)
            index.core_title_of(core, project, key)

        places_n, tids_n, known_n, loaded_n = index.cache_sizes()
        assert places_n <= 4 and tids_n <= 4 and known_n <= 4 and loaded_n <= 4

        # Evicted key #1 still resolves accurately via Core fallback without leaking size.
        assert asyncio.run(index.is_known_key(core, project, "1001")) is True
        assert asyncio.run(index.is_known_key(core, project, "9999")) is False
        assert index.cache_sizes()[2] <= 4

        # Title-shown mutations resolve evicted keys via Core fallback instead of dropping.
        evicted = next(
            str(1000 + i) for i in range(1, 13) if index.place_of(str(1000 + i)) is None
        )
        title = f"T{int(evicted) - 1000}"
        assert index.record_title_shown(evicted, "Extra") is True
        snap1 = index.snapshot(evicted)
        assert snap1 is not None and snap1.title_shown == (title, "Extra")
        index.unrecord_title_shown(evicted, "Extra")
        snap2 = index.snapshot(evicted)
        assert snap2 is not None and snap2.title_shown == (title,)
        assert index.record_title_shown(evicted, "Extra") is True
        index.confirm_title_shown(evicted, "Extra")
        snap3 = index.snapshot(evicted)
        assert snap3 is not None and snap3.title_shown == ("Extra",)

    settings = DiscordSettings.from_kwargs(token="t", guild_ids=[1])
    ingest = ThreadIngest(
        settings, index, NameSync(DiscordCodec(), index), LoopBridge(), sync_max=4
    )
    for tid in range(1, 13):
        ingest.mark_created(tid, 1, float(tid))
    assert ingest.sync_keys() == (9, 10, 11, 12)
