"""Tests for `NameSync` concurrent races, unclear settle windows, shutdown, and crashes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from support.names_fakes import FakeClock, FakePlatformPort, FakeSource, settle_names

from agentkit.chat._discord_names import STATUS_PREFIXES, DiscordCodec
from agentkit.chat._names import Limits, NameSync
from agentkit.chat._names_ledger import Ledger

BELL = STATUS_PREFIXES["blocked"]


def _view(sync: NameSync, key: str = "1") -> Any:
    v = sync.inspect(key)
    assert v is not None
    return v


@asynccontextmanager
async def _running_sync(
    source: FakeSource,
    port: Any,
    clock: FakeClock,
    *,
    data_dir: Path | None = None,
    cap: int = 2,
) -> AsyncGenerator[NameSync]:
    sync = NameSync(
        DiscordCodec(),
        source,
        limits=Limits(
            delay=30.0,
            unblock_delay=60.0,
            window=600.0,
            cap=cap,
            pacer_burst=100,
            pacer_rate=1000.0,
        ),
        data_dir=data_dir,
        clock=clock,
    )
    sync.start(port)
    try:
        yield sync
    finally:
        await sync.stop()


def test_post_write_human_rename_and_revert_are_adopted_via_rest(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        clock = FakeClock(1000.0)
        port = FakePlatformPort(clock, cap=5, window=600.0)
        port.wire["1"] = "A"
        source = FakeSource({"1": "A"})
        async with _running_sync(source, port, clock, data_dir=tmp_path, cap=5) as sync:
            sync.created("1", "A")
            source.set_desired("1", "B")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == "B"
            assert source.shown["1"] == ("B",)

            port.wire["1"] = "A"
            sync.thread_update("1")
            await settle_names(sync)
            assert source.titles["1"] == "A"
            assert source.autos["1"] is None
            assert port.wire["1"] == "A"
            assert [name for _, _, name in port.writes] == ["B"]

    asyncio.run(run())


def test_crash_restart_sweep_idempotent_and_budget_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Crash(BaseException):
        pass

    orig_ledger_save = Ledger.save

    async def run_at(kill_at: int, *, apply_before_crash: bool) -> bool:
        data_dir = tmp_path / f"k{kill_at}_{int(apply_before_crash)}"
        clock = FakeClock(2000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "topic"
        source = FakeSource({"1": "topic"})
        lim = Limits(
            delay=30.0, unblock_delay=60.0, window=600.0, cap=2, pacer_rate=100.0
        )
        ops = [0]
        crashed = [False]
        orig_read, orig_write = port.read, port.write

        async def guarded_read(key: str) -> Any:
            ops[0] += 1
            if ops[0] == kill_at:
                crashed[0] = True
                raise _Crash()
            return await orig_read(key)

        async def guarded_write(
            key: str, name: str, *, is_stale: Callable[[], bool] | None = None
        ) -> Any:
            ops[0] += 1
            if ops[0] == kill_at:
                crashed[0] = True
                if apply_before_crash:
                    await orig_write(key, name, is_stale=is_stale)
                raise _Crash()
            return await orig_write(key, name, is_stale=is_stale)

        def guarded_save(ledger: Ledger, state: Any) -> None:
            ops[0] += 1
            if ops[0] == kill_at:
                crashed[0] = True
                raise _Crash()
            orig_ledger_save(ledger, state)

        monkeypatch.setattr(Ledger, "save", guarded_save)
        monkeypatch.setattr(port, "read", guarded_read)
        monkeypatch.setattr(port, "write", guarded_write)

        sync = NameSync(
            DiscordCodec(), source, limits=lim, data_dir=data_dir, clock=clock
        )
        sync.start(port)
        sync.desire("1", BELL)
        clock.now += 30.0
        sync.wake("1")
        try:
            await settle_names(sync, 40)
        except _Crash:
            pass
        # Simulate sudden process death: stop tasks & release lock without final save.
        monkeypatch.setattr(Ledger, "save", lambda _self, _s: None)
        await sync.stop()
        monkeypatch.setattr(Ledger, "save", orig_ledger_save)

        if not crashed[0]:
            return False

        monkeypatch.setattr(port, "read", orig_read)
        monkeypatch.setattr(port, "write", orig_write)
        async with _running_sync(source, port, clock, data_dir=data_dir) as sync2:
            sync2.desire("1", BELL)
            clock.now += 65.0
            sync2.wake("1")
            await settle_names(sync2, 40)
            assert port.wire["1"] == f"{BELL}topic"
            assert port.budget_429s == 0
            assert len(port.history.get("1", [])) == 1
        return True

    async def sweep() -> None:
        for apply_before in (False, True):
            kills = 0
            for k in range(1, 20):
                if await run_at(k, apply_before_crash=apply_before):
                    kills += 1
                else:
                    break
            assert kills >= 3

    asyncio.run(sweep())


def test_hint_wake_bell_ignores_stale_payload_and_discards_stale_get(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=5, window=600.0)
        port.wire["1"] = "before"
        source = FakeSource({"1": "before"})
        async with _running_sync(source, port, clock, data_dir=tmp_path, cap=5) as sync:
            sync.on_active("1")
            await settle_names(sync)

            async def early_echo(key: str, _name: str) -> None:
                sync.thread_update(key)

            port.on_write_hook = early_echo
            source.set_desired("1", "after")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == "after"

            port.wire["1"] = "before"
            sync.thread_update("1")
            await settle_names(sync)
            assert source.titles["1"] == "before"

            source.set_desired("1", "final")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == "final"
            # Live REST GET still reports "final" on a redundant wake bell.
            sync.thread_update("1")
            await settle_names(sync)
            assert source.titles["1"] == "final" and port.wire["1"] == "final"

            read_gate, read_started = asyncio.Event(), asyncio.Event()
            orig_read = port.read

            async def delayed_read(key: str) -> Any:
                out = await orig_read(key)
                if not read_started.is_set():
                    read_started.set()
                    await read_gate.wait()
                return out

            monkeypatch.setattr(port, "read", delayed_read)
            port.wire["1"] = "H1"
            sync.thread_update("1")
            await asyncio.wait_for(read_started.wait(), 1.0)
            port.wire["1"] = "final"
            sync.thread_update("1")
            read_gate.set()
            await settle_names(sync)
            assert source.titles["1"] == "final"

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["unclear_landed", "unclear_lost"])
def test_unclear_write_waits_u_window_then_settles(tmp_path: Path, mode: str) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "Starter"
        source = FakeSource({"1": "Starter"})
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.created("1", "Starter")
            port.next_write_result.append(mode)
            source.set_desired("1", "Auto")
            sync.title_changed("1")
            await settle_names(sync)
            assert _view(sync).unclear_retry_at == 10_060.0
            assert source.shown["1"] == ("Starter", "Auto")
            reads_mid = len(port.reads)
            clock.now += 30.0
            sync.thread_update("1")
            await settle_names(sync)
            assert len(port.reads) == reads_mid
            assert source.shown["1"] == ("Starter", "Auto")

            clock.now += 31.0
            sync.wake("1")
            await settle_names(sync)
            assert source.shown["1"] == ("Auto",)
            assert port.wire["1"] == "Auto"
            expected_writes = 1 if mode == "unclear_landed" else 2
            assert len(port.writes) == expected_writes

    asyncio.run(run())


def test_archived_rest_read_adopts_and_respects_ready_ts(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["2"] = "Topic"
        source = FakeSource({"2": "Topic"})
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.created("2", "Topic")
            reads_before = len(port.reads)
            port.wire["2"] = "Archived Human"
            port.archived.add("2")
            sync.thread_update("2")
            await settle_names(sync)
            assert source.titles["2"] == "Archived Human"
            assert len(port.reads) == reads_before + 1
            assert _view(sync, "2").park == "archived"
            sync.on_active("2", at=clock.now - 1.0)
            assert _view(sync, "2").park == "archived"
            sync.on_active("2", at=clock.now + 1.0)
            assert _view(sync, "2").park is None

    asyncio.run(run())


def test_stop_waits_for_active_patch_and_persists_slot(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "Old"
        source = FakeSource({"1": "Old"})
        started, release = asyncio.Event(), asyncio.Event()

        async def slow_patch(_key: str, _name: str) -> None:
            started.set()
            await release.wait()

        port.on_write_hook = slow_patch
        sync = NameSync(
            DiscordCodec(),
            source,
            limits=Limits(pacer_burst=100, pacer_rate=1000.0),
            data_dir=tmp_path,
            clock=clock,
        )
        sync.start(port)
        sync.created("1", "Old")
        source.set_desired("1", "New")
        sync.title_changed("1")
        await asyncio.wait_for(started.wait(), 2.0)

        stop_task = asyncio.create_task(sync.stop())
        await asyncio.sleep(0.02)
        assert not stop_task.done()
        release.set()
        await stop_task
        assert port.wire["1"] == "New"
        assert source.shown["1"] == ("New",)
        loaded = Ledger(tmp_path).load(clock.now, sync.limits)
        assert loaded.slots["1"] == [10_002.0]
        assert loaded.unclear_retry_at == {}

    asyncio.run(run())


def test_unclear_write_confirmed_by_get_allows_later_human_revert(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        source = FakeSource({"1": "Starter"})
        port = FakePlatformPort(clock, cap=5, window=600.0)
        port.wire["1"] = "Starter"
        async with _running_sync(source, port, clock, data_dir=tmp_path, cap=5) as sync:
            sync.created("1", "Starter")
            port.next_write_result.append("unclear_landed")
            source.set_desired("1", "BotTitle")
            sync.title_changed("1")
            await settle_names(sync)
            assert _view(sync).unclear_retry_at == 10_060.0
            clock.now += 61.0
            sync.wake("1")
            await settle_names(sync)
            assert port.wire["1"] == "BotTitle"
            assert source.shown["1"] == ("BotTitle",)
            port.wire["1"] = "HumanTitle"
            sync.thread_update("1")
            await settle_names(sync)
            assert source.titles["1"] == "HumanTitle"
            assert source.shown["1"] == ("HumanTitle",)
            port.wire["1"] = "BotTitle"
            sync.thread_update("1")
            await settle_names(sync)
            assert source.titles["1"] == "BotTitle" and port.wire["1"] == "BotTitle"
            assert [name for _, _, name in port.writes] == ["BotTitle"]

    asyncio.run(run())
