"""Tests for Discord backfill/live races, cancellation, backoff, and shutdown drain."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping
from concurrent.futures import CancelledError as FutureCancelledError
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from support.discord_harness import (
    FakeChannel,
    Harness,
    running,
    sf,
    tagged,
    wait_until,
)

from agentkit.chat import PostConflict
from agentkit.chat._discord_wire import DISCORD_EPOCH_MS


def _bodies(h: Harness, thread: FakeChannel) -> list[str]:
    return [t.split("] ", 1)[1] for t in h.user_texts(thread)]


def _gate_active(
    h: Harness, snapshot: bool = False
) -> tuple[threading.Event, asyncio.Event]:
    entered, gate = threading.Event(), asyncio.Event()

    async def slow_active() -> list[FakeChannel]:
        snap = list(h.guild.active) if snapshot else []
        entered.set()
        await gate.wait()
        return snap

    h.guild.active_threads = slow_active
    return entered, gate


@pytest.mark.parametrize("live_in_rest", [True, False])
def test_concurrent_live_message_during_backfill_stays_ordered_and_deduped(
    tmp_path: Path, live_in_rest: bool
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]
        m1 = h.message("missed 1", channel=thread)
        m2 = h.message("missed 2", channel=thread)
        live = h.message("live 3", channel=thread)
        thread.messages = [m1, m2, *([live] if live_in_rest else [])]
        thread.history_gate = gate = asyncio.Event()

        ready_fut = h.fire("ready")
        assert thread.history_entered.wait(timeout=5)
        live_fut = h.fire("message", live)
        h.drain()
        assert not live_fut.done()

        h.loop.call_soon_threadsafe(gate.set)
        ready_fut.result(timeout=5)
        live_fut.result(timeout=5)
        assert h.user_texts(thread) == tagged(
            h, "start", "missed 1", "missed 2", "live 3"
        )


def test_concurrent_live_message_during_discovery_backfills_before_ingest(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        thread.messages = [h.message("missed", channel=thread)]
        h.guild.active = [thread]
        entered, gate = _gate_active(h, snapshot=True)

        ready_fut = h.fire("ready")
        assert entered.wait(timeout=5)
        h.fire("message", h.message("live", channel=thread)).result(timeout=5)

        h.loop.call_soon_threadsafe(gate.set)
        ready_fut.result(timeout=5)

        assert h.user_texts(thread) == tagged(h, "start", "missed", "live")
        assert len(thread.history_calls) == 1


def test_followup_ingests_while_dispatch_rpc_in_flight(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def on_turn(session_id: str, text: str, env: Mapping[str, str]) -> None:
        if "first follow" in text:
            entered.set()
            assert release.wait(timeout=5)

    with running(tmp_path, on_turn=on_turn) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        fut_1 = h.fire("message", h.message("first follow", channel=thread))
        assert entered.wait(timeout=5)
        m1_id = h.core.list_message_records(h.project(), str(thread.id))[-1][0].id

        fut_2 = h.fire("message", h.message("second follow", channel=thread))
        wait_until(
            lambda: h.user_texts(thread)
            == tagged(h, "start", "first follow", "second follow")
        )
        found = h.core.find_thread_by_key(h.project(), str(thread.id))
        assert found is not None
        with pytest.raises(PostConflict):
            h.core.post_by_id(
                h.project(), found.id, "stale reply", expected_last_msg_id=m1_id
            )

        release.set()
        fut_1.result(timeout=5)
        fut_2.result(timeout=5)


def test_cancelled_ready_mid_discovery_does_not_block_live_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        thread.messages = [h.message("missed", channel=thread)]
        h.guild.active = [thread]

        async def edit_thread(*, name: str) -> None:
            thread.name = name

        monkeypatch.setattr(thread, "edit", edit_thread, raising=False)
        entered, _ = _gate_active(h, snapshot=True)
        ready_fut = h.fire("ready")
        assert entered.wait(timeout=5)
        ready_fut.cancel()
        with pytest.raises(FutureCancelledError):
            ready_fut.result(timeout=5)

        h.deliver(h.message("live after cancel", channel=thread))
        assert h.user_texts(thread) == tagged(h, "start", "missed", "live after cancel")
        # NameSync is not wedged waiting on ready_idle after cancellation.
        found = h.core.find_thread_by_key(h.project(), str(thread.id))
        assert found is not None
        h.core.set_title(found.id, "renamed after cancel")
        wait_until(lambda: thread.name == "renamed after cancel")


def test_archive_event_cannot_overtake_live_message_and_respects_archive_ts(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]
        thread.messages = [h.message("missed", channel=thread)]
        thread.history_gate = gate = asyncio.Event()

        ready_fut = h.fire("ready")
        assert thread.history_entered.wait(timeout=5)
        live_fut = h.fire("message", h.message("before archive", channel=thread))
        archive_fut = h.update(thread, name="start", thread_metadata={"archived": True})
        h.drain()
        h.loop.call_soon_threadsafe(gate.set)
        for fut in (ready_fut, live_fut, archive_fut):
            fut.result(timeout=5)

        assert h.user_texts(thread) == tagged(h, "start", "missed", "before archive")
        assert h.summaries()[0].status == "done"

        newer = h.message("reopened live", channel=thread)
        newer.id = sf(30_000, low=1)
        h.deliver(newer)
        assert h.summaries()[0].status == "open"
        older_ts = datetime.fromtimestamp(
            (((sf(25_000) >> 22) + DISCORD_EPOCH_MS) / 1000.0), tz=UTC
        ).isoformat()
        h.update(
            thread,
            name="start",
            thread_metadata={"archived": True, "archive_timestamp": older_ts},
        ).result(timeout=5)
        assert h.summaries()[0].status == "open"


def test_multiple_live_messages_waking_from_backfill_preserve_arrival_order(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        h.guild.active = [thread]
        live_msgs = [h.message(f"live {i}", channel=thread) for i in range(5)]
        thread.messages = [h.message("missed", channel=thread)]
        thread.history_gate = gate = asyncio.Event()

        ready_fut = h.fire("ready")
        assert thread.history_entered.wait(timeout=5)
        live_futs = [h.fire("message", msg) for msg in live_msgs]
        h.drain()
        h.loop.call_soon_threadsafe(gate.set)
        ready_fut.result(timeout=5)
        for fut in live_futs:
            fut.result(timeout=5)

        assert h.user_texts(thread) == tagged(
            h, "start", "missed", *(f"live {i}" for i in range(5))
        )


def test_redelivered_last_seen_msg_and_stale_archive_ts_during_ready(
    tmp_path: Path,
) -> None:
    with running(tmp_path / "redeliver") as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        m1, m2 = h.message("m1", channel=thread), h.message("m2", channel=thread)
        m1.id, m2.id = sf(1_000), sf(10_000)
        h.deliver(m1)
        h.deliver(m2)
        h.fire("connect").result(timeout=5)
        missed = h.message("missed after m2", channel=thread)
        missed.id = sf(15_000)
        thread.messages = [m1, m2, missed]
        h.guild.active = [thread]
        h.deliver(m2)
        h.fire("ready").result(timeout=5)
        assert _bodies(h, thread) == ["start", "m1", "m2", "missed after m2"]

    with running(tmp_path / "stale_arch") as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        newer = h.message("newer live", channel=thread)
        newer.id = sf(10_000)
        h.deliver(newer)
        missed = h.message("missed before ready", channel=thread)
        missed.id = sf(12_000)
        thread.messages = [newer, missed]
        h.guild.active = [thread]
        entered, gate = _gate_active(h, snapshot=True)
        h.fire("connect").result(timeout=5)
        ready = h.fire("ready")
        assert entered.wait(timeout=5)
        h.update(
            thread,
            name=thread.name,
            thread_metadata={
                "archived": True,
                "archive_timestamp": datetime.fromtimestamp(
                    1_770_000_005, UTC
                ).isoformat(),
            },
        ).result(timeout=5)
        h.loop.call_soon_threadsafe(gate.set)
        ready.result(timeout=5)
        assert h.summaries()[0].status == "open"
        entry = h.adapter.inspect_name(str(thread.id))
        assert entry is None or entry.park is None
        assert "missed before ready" in _bodies(h, thread)


def test_in_flight_live_backfill_not_parked_and_redelivered_old_msg_scans_forward(
    tmp_path: Path,
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        m1, m2 = h.message("m1", channel=thread), h.message("m2", channel=thread)
        m1.id, m2.id = sf(1_000), sf(10_000)
        h.deliver(m1)
        h.deliver(m2)
        h.fire("connect").result(timeout=5)
        missed = h.message("missed offline", channel=thread)
        missed.id = sf(15_000)
        thread.messages = [m1, m2, missed]
        h.deliver(m1)
        assert _bodies(h, thread) == ["start", "m1", "m2", "missed offline"]

        h.fire("connect").result(timeout=5)
        entered, ready_gate = _gate_active(h, snapshot=False)
        ready_fut = h.fire("ready")
        assert entered.wait(timeout=5)
        thread.history_gate = hist_gate = asyncio.Event()
        live = h.message("still active", channel=thread)
        live.id = sf(20_000)
        live_fut = h.fire("message", live)
        assert thread.history_entered.wait(timeout=5)
        h.loop.call_soon_threadsafe(ready_gate.set)
        h.drain()
        entry = h.adapter.inspect_name(str(thread.id))
        assert entry is None or entry.park is None
        h.loop.call_soon_threadsafe(hist_gate.set)
        live_fut.result(timeout=5)
        ready_fut.result(timeout=5)


def test_capped_backoff_does_not_overflow_and_cancel_finishes_in_flight_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        attempts, max_delay = {"n": 0}, {"v": 0.0}
        orig_active, orig_sleep = h.guild.active_threads, asyncio.sleep
        thread.messages = [h.message("recovered", channel=thread)]

        async def flaky_active() -> list[FakeChannel]:
            attempts["n"] += 1
            if attempts["n"] <= 1030:
                raise OSError("outage")
            return [thread]

        async def fast_sleep(delay: float) -> None:
            max_delay["v"] = max(max_delay["v"], delay)
            await orig_sleep(0)

        monkeypatch.setattr(asyncio, "sleep", fast_sleep)
        monkeypatch.setattr(h.guild, "active_threads", flaky_active)
        h.fire("connect").result(timeout=5)
        h.fire("ready").result(timeout=5)
        wait_until(lambda: attempts["n"] == 1031 and len(h.user_texts(thread)) == 2)
        assert max_delay["v"] == 60.0
        assert _bodies(h, thread) == ["start", "recovered"]

        monkeypatch.setattr(asyncio, "sleep", orig_sleep)
        monkeypatch.setattr(h.guild, "active_threads", orig_active)
        thread.history_gate = asyncio.Event()
        thread.history_entered.clear()
        h.fire("connect").result(timeout=5)
        blocked_fut = h.fire("message", h.message("during shutdown", channel=thread))
        assert thread.history_entered.wait(timeout=5)
        h.adapter.stop()
        blocked_fut.result(timeout=5)
        assert "during shutdown" not in " ".join(h.user_texts(thread))


def test_shutdown_drains_queued_and_in_flight_dispatches_for_saved_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m1_started, m1_release = threading.Event(), threading.Event()
    dispatched: list[str] = []

    def on_turn(session_id: str, text: str, env: Mapping[str, str]) -> None:
        dispatched.append(text)
        if "first queued" in text:
            m1_started.set()
            assert m1_release.wait(timeout=5)

    with running(tmp_path / "queued", on_turn=on_turn) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        fut_1 = h.fire("message", h.message("first queued", channel=thread))
        assert m1_started.wait(timeout=5)
        fut_2 = h.fire("message", h.message("second queued", channel=thread))
        wait_until(
            lambda: h.user_texts(thread)
            == tagged(h, "start", "first queued", "second queued")
        )
        h.adapter.stop()
        time.sleep(0.05)
        m1_release.set()
        fut_1.result(timeout=5)
        fut_2.result(timeout=5)

    assert any("second queued" in text for text in dispatched)

    ingest_started, ingest_release = threading.Event(), threading.Event()
    in_flight: list[str] = []

    with running(
        tmp_path / "inflight", on_turn=lambda _s, text, _e: in_flight.append(text)
    ) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        real_ingest = h.router.ingest_message
        m_slow = h.message("slow ingest", channel=thread)

        def slow_ingest(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("ext_id") == str(m_slow.id):
                ingest_started.set()
                assert ingest_release.wait(timeout=5)
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(h.router, "ingest_message", slow_ingest)
        fut_slow = h.fire("message", m_slow)
        assert ingest_started.wait(timeout=5)
        h.adapter.stop()
        time.sleep(0.05)
        ingest_release.set()
        fut_slow.result(timeout=5)

    assert any("slow ingest" in text for text in in_flight)
