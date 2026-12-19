"""Tests for `Ledger` locking, v2 persistence, and stop/restart durability."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from support.names_fakes import FakeClock, FakePlatformPort, FakeSource, settle_names

from agentkit.chat._discord_names import STATUS_PREFIXES, DiscordCodec
from agentkit.chat._names import Limits, NameSync
from agentkit.chat._names_ledger import Ledger, gather_tasks

BELL = STATUS_PREFIXES["blocked"]
DONE = STATUS_PREFIXES["done"]
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_second_process_lock_fails_with_clear_error(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.acquire()
    try:
        code = (
            "from agentkit.chat._names_ledger import Ledger\n"
            f"Ledger({str(tmp_path)!r}).acquire()\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
            check=False,
        )
        assert proc.returncode != 0
        assert "Another process holds the name reconciler lock" in proc.stderr
    finally:
        ledger.release()
    ledger2 = Ledger(tmp_path)
    ledger2.acquire()
    ledger2.release()


def test_ledger_clamps_future_timestamps_and_ignores_invalid_utf8(
    tmp_path: Path,
) -> None:
    now = 10_000.0
    lim = Limits(delay=30.0, unblock_delay=60.0, hold=600.0, window=600.0, cap=2)
    (tmp_path / "names.json").write_text(
        json.dumps(
            {
                "v": 2,
                "global_retry_at": now + 99_999.0,
                "slots": {"1": [now + 5000.0, now - 100.0, now - 900.0]},
                "unclear_retry_at": {"1": now + 99_999.0, "old": now - 1.0},
                "patch_retry_at": {"1": now + 99_999.0, "old": now - 1.0},
            }
        ),
        encoding="utf-8",
    )
    loaded = Ledger(tmp_path).load(now, lim)
    assert loaded.slots["1"] == [now - 100.0, now + lim.unclear_window]
    assert loaded.unclear_retry_at == {"1": now + lim.unclear_window}
    assert loaded.patch_retry_at == {"1": now + 3600.0}
    assert loaded.global_retry_at == now + 3600.0

    (tmp_path / "names.json").write_bytes(b"\xff\xfe\xfd")
    empty = Ledger(tmp_path).load(now, lim)
    assert (
        empty.slots == {}
        and empty.unclear_retry_at == {}
        and empty.patch_retry_at == {}
    )


def test_ledger_ignores_v1_and_persists_v2_immediately(tmp_path: Path) -> None:
    """v1 ledgers are ignored cleanly; v2 reservations persist immediately (#512)."""
    now = 10_000.0
    lim = Limits(delay=30.0, unblock_delay=60.0, hold=600.0, window=600.0, cap=2)
    path = tmp_path / "names.json"
    path.write_text(
        json.dumps({"v": 1, "threads": {"1": {"wire": "Starter", "slots": [now]}}}),
        encoding="utf-8",
    )
    loaded = Ledger(tmp_path).load(now, lim)
    assert loaded.slots == {} and loaded.unclear_retry_at == {}
    assert loaded.patch_retry_at == {}

    async def run() -> None:
        clock = FakeClock(now)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "Starter"
        source = FakeSource({"1": "Starter"})
        sync = NameSync(
            DiscordCodec(),
            source,
            limits=Limits(pacer_burst=100, pacer_rate=1000.0),
            data_dir=tmp_path,
            clock=clock,
        )
        sync.start(port)
        try:
            source.set_desired("1", "Updated")
            sync.title_changed("1")
            await settle_names(sync)
            saved = json.loads(path.read_text(encoding="utf-8"))
            assert saved["v"] == 2
            assert saved["slots"]["1"] == [now + 2.0]
        finally:
            await sync.stop()

    asyncio.run(run())


def test_stop_drains_tasks_across_repeated_cancellation(tmp_path: Path) -> None:
    """Regression for #509: repeated CancelledError drains tasks and releases lock."""

    async def run() -> None:
        release = asyncio.Event()
        cancels = 0

        async def stubborn() -> None:
            nonlocal cancels
            while True:
                try:
                    await release.wait()
                    return
                except asyncio.CancelledError:
                    cancels += 1
                    if cancels >= 2:
                        await asyncio.sleep(0)
                        return

        t = asyncio.create_task(stubborn())
        await asyncio.sleep(0)
        gatherer = asyncio.create_task(gather_tasks([t]))
        await asyncio.sleep(0)
        gatherer.cancel()
        await asyncio.sleep(0)
        assert not t.done()
        gatherer.cancel()
        err = await gatherer
        assert isinstance(err, asyncio.CancelledError)
        assert t.done() and cancels == 2

        clock = FakeClock(10_000.0)
        entered, gate = threading.Event(), threading.Event()

        class _SlowSnap(FakeSource):
            def snapshot(self, key: str) -> Any:
                if not entered.is_set():
                    entered.set()
                    gate.wait(2.0)
                return super().snapshot(key)

        source = _SlowSnap({"1": "Old"})
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "Old"
        sync = NameSync(
            DiscordCodec(),
            source,
            limits=Limits(pacer_burst=100, pacer_rate=1000.0),
            data_dir=tmp_path,
            clock=clock,
        )
        sync.start(port)
        try:
            sync.title_changed("1")
            assert await asyncio.to_thread(entered.wait, 2.0)
            stop_task = asyncio.create_task(sync.stop())
            await asyncio.sleep(0.02)
            stop_task.cancel()
            await asyncio.sleep(0.02)
            stop_task.cancel()
            await asyncio.sleep(0.02)
            assert not stop_task.done()
            gate.set()
            with pytest.raises(asyncio.CancelledError):
                await stop_task
            assert sync.entry_keys() == set()
            contender = Ledger(tmp_path)
            contender.acquire()
            contender.release()
        finally:
            gate.set()

    asyncio.run(run())


def test_persist_serializes_snapshot_and_stop_drains_inflight_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        lim = Limits(delay=30.0, unblock_delay=60.0, hold=600.0, pacer_rate=1000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "old"
        source = FakeSource({"1": "old"})
        sync = NameSync(
            DiscordCodec(), source, limits=lim, data_dir=tmp_path, clock=clock
        )
        sync.start(port)
        orig_save = Ledger.save
        entered, release = threading.Event(), threading.Event()
        locked_during_save: list[bool] = []
        contender = Ledger(tmp_path)

        def slow_save(ledger: Ledger, state: Any) -> None:
            if not entered.is_set():
                entered.set()
                release.wait(2.0)
            locked_during_save.append(ledger.is_locked)
            orig_save(ledger, state)

        monkeypatch.setattr(Ledger, "save", slow_save)
        try:
            source.set_desired("1", "new")
            sync.title_changed("1")
            assert await asyncio.to_thread(entered.wait, 2.0)
            stop_task = asyncio.create_task(sync.stop())
            await asyncio.sleep(0.05)
            with pytest.raises(RuntimeError):
                contender.acquire()
            assert not stop_task.done()
            release.set()
            await stop_task
            contender.acquire()
            contender.release()
            assert locked_during_save and all(locked_during_save)
            assert sync.entry_keys() == set()
        finally:
            release.set()
            contender.release()

    asyncio.run(run())


def test_stop_releases_lock_on_final_save_error_and_restart_dedupes_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        lim = Limits(delay=30.0, unblock_delay=60.0, cap=2, pacer_rate=1000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "old"
        source = FakeSource({"1": "old"})
        sync = NameSync(
            DiscordCodec(), source, limits=lim, data_dir=tmp_path, clock=clock
        )
        sync.start(port)
        source.set_desired("1", "new")
        sync.title_changed("1")
        await settle_names(sync)
        view = sync.inspect("1")
        assert view is not None and view.slots == (10_002.0,)

        orig_save = Ledger.save
        monkeypatch.setattr(
            Ledger,
            "save",
            lambda _self, _s: (_ for _ in ()).throw(OSError("disk full")),
        )
        with pytest.raises(OSError, match="disk full"):
            await sync.stop()
        contender = Ledger(tmp_path)
        contender.acquire()
        contender.release()
        assert sync.entry_keys() == set()

        monkeypatch.setattr(Ledger, "save", orig_save)
        sync.start(port)
        try:
            view2 = sync.inspect("1")
            assert view2 is not None and view2.slots == (10_002.0,)
        finally:
            await sync.stop()

    asyncio.run(run())


def test_late_hint_with_missing_or_closed_loop_is_safe(tmp_path: Path) -> None:
    clock = FakeClock(10_000.0)
    lim = Limits(pacer_burst=100, pacer_rate=1000.0)

    async def write_once(
        sync: NameSync, source: FakeSource, port: FakePlatformPort
    ) -> None:
        sync.start(port)
        sync.created("1", "Topic")
        source.set_desired("1", "Auto")
        sync.title_changed("1")
        await settle_names(sync)

    checked: list[bool] = []
    src1 = FakeSource({"1": "Topic"})
    sync1 = NameSync(
        DiscordCodec(), src1, limits=lim, data_dir=tmp_path / "none", clock=clock
    )

    class _HookPort(FakePlatformPort):
        def close(self) -> None:
            sync1.thread_update("1")
            assert sync1.is_busy("1") is False
            checked.append(True)

    port1 = _HookPort(clock, cap=2, window=600.0)
    port1.wire["1"] = "Topic"

    async def run_none() -> None:
        await write_once(sync1, src1, port1)
        await sync1.stop()

    asyncio.run(run_none())
    assert checked == [True]

    src2 = FakeSource({"1": "Topic"})
    sync2 = NameSync(
        DiscordCodec(), src2, limits=lim, data_dir=tmp_path / "closed", clock=clock
    )
    port2 = FakePlatformPort(clock, cap=2, window=600.0)
    port2.wire["1"] = "Topic"
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(write_once(sync2, src2, port2))
    finally:
        loop.close()
    try:
        sync2.thread_update("1")
        assert sync2.is_busy("1") is False
    finally:
        asyncio.run(sync2.stop())


def test_unclear_retry_and_slot_survive_restart(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        lim = Limits(delay=30.0, unblock_delay=60.0, pacer_rate=1000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "old"
        source = FakeSource({"1": "old"})
        sync = NameSync(
            DiscordCodec(), source, limits=lim, data_dir=tmp_path, clock=clock
        )
        sync.start(port)
        try:
            sync.created("1", "old")
            source.set_desired("1", "Auto")
            port.next_write_result.append("unclear_landed")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == "Auto"
            v = sync.inspect("1")
            assert v is not None and v.unclear_retry_at == 10_060.0
            assert v.slots == (10_060.0,)
            assert source.shown["1"] == ("old", "Auto")
        finally:
            await sync.stop()

        reads_before = len(port.reads)
        sync2 = NameSync(
            DiscordCodec(), source, limits=lim, data_dir=tmp_path, clock=clock
        )
        sync2.start(port)
        try:
            v2 = sync2.inspect("1")
            assert v2 is not None and v2.unclear_retry_at == 10_060.0
            assert v2.slots == (10_060.0,)
            clock.now = 10_030.0
            sync2.wake("1")
            await settle_names(sync2)
            assert len(port.reads) == reads_before
            clock.now = 10_061.0
            sync2.wake("1")
            await settle_names(sync2)
            assert len(port.reads) == reads_before + 1
            assert source.shown["1"] == ("Auto",)
            assert len(port.writes) == 1
        finally:
            await sync2.stop()

    asyncio.run(run())
