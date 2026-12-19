"""Tests for `NameSync` lifecycle, seeding, parking, write-ahead rollback, and errors."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from support.names_fakes import FakeClock, FakePlatformPort, FakeSource, settle_names

from agentkit.chat._discord_names import STATUS_PREFIXES, DiscordCodec
from agentkit.chat._names import Limits, NameSync
from agentkit.chat._names_ledger import Ledger
from agentkit.chat._names_model import Gone, LedgerState

BELL = STATUS_PREFIXES["blocked"]


@asynccontextmanager
async def _running_sync(
    source: FakeSource,
    port: Any,
    clock: FakeClock,
    *,
    data_dir: Path | None = None,
    limits: Limits | None = None,
    sleep: Any = asyncio.sleep,
) -> AsyncGenerator[NameSync]:
    sync = NameSync(
        DiscordCodec(),
        source,
        limits=limits
        or Limits(
            delay=30.0, unblock_delay=60.0, cap=2, pacer_burst=100, pacer_rate=1000.0
        ),
        data_dir=data_dir,
        clock=clock,
        sleep=sleep,
    )
    sync.start(port)
    try:
        yield sync
    finally:
        await sync.stop()


def test_cold_start_seed_active_preserves_pending_auto_title_and_adopts_human(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire.update(
            {"auto": "Starter", "human": "Human", "offline_human": "Renamed Offline"}
        )
        source = FakeSource(
            titles={
                "auto": "Auto Title",
                "human": "Starter",
                "offline_human": "Old Auto Title",
            },
            shown={
                "auto": ("Starter",),
                "human": ("Starter",),
                "offline_human": ("Old Auto Title",),
            },
            autos={"auto": 1, "human": 0, "offline_human": 1},
        )
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            now = sync.now()
            for key in ("auto", "human", "offline_human"):
                sync.on_active(key, at=now)
            await settle_names(sync)
            assert source.titles["auto"] == "Auto Title"
            assert port.wire["auto"] == "Auto Title"
            assert source.titles["human"] == "Human"
            assert port.wire["human"] == "Human"
            assert source.titles["offline_human"] == "Renamed Offline"
            assert port.wire["offline_human"] == "Renamed Offline"
            assert ("human", "Human") in source.adopted
            assert ("offline_human", "Renamed Offline") in source.adopted
            assert all(k != "auto" for k, _ in source.adopted)

    asyncio.run(run())


def test_seed_active_shrinks_multi_entry_shown_when_matching_newest(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        source = FakeSource(
            {"1": "NewTitle"}, shown={"1": ("OldTitle", "NewTitle")}, autos={"1": 1}
        )
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "NewTitle"
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.on_active("1")
            await settle_names(sync)
            assert source.shown["1"] == ("NewTitle",)
            port.wire["1"] = "OldTitle"
            sync.thread_update("1")
            await settle_names(sync)
            assert port.writes == []
            assert source.titles["1"] == "OldTitle"
            assert source.autos["1"] is None

    asyncio.run(run())


def test_case_c_preserves_newer_shown_title_during_unclear_window(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        source = FakeSource({"1": "C"}, shown={"1": ("A", "B")})
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "A"
        Ledger(tmp_path).save(
            LedgerState(
                slots={"1": [clock.now - 1, clock.now + 60.0]},
                unclear_retry_at={"1": clock.now + 60.0},
            )
        )
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.thread_update("1")
            await settle_names(sync)
            assert not port.reads and not port.writes
            assert source.shown["1"] == ("A", "B")
            port.wire["1"] = "B"
            clock.now += 61.0
            sync.thread_update("1")
            await settle_names(sync)
            assert port.reads and not port.writes
            assert source.shown["1"] == ("B",)
            assert source.titles["1"] == "C"
            assert source.adopted == []

    asyncio.run(run())


def test_w3_ledger_error_and_w4_slow_save_rollback_without_killing_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "Starter"
        source = FakeSource({"1": "Starter"})
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.created("1", "Starter")
            orig_save = Ledger.save
            mode = ["fail"]

            def flaky_save(ledger: Ledger, state: Any) -> None:
                if mode[0] == "fail":
                    mode[0] = "slow"
                    raise OSError("disk error")
                if mode[0] == "slow":
                    mode[0] = "ok"
                    clock.now += 2.0
                orig_save(ledger, state)

            monkeypatch.setattr(Ledger, "save", flaky_save)
            source.set_desired("1", "New")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.writes == []
            view = sync.inspect("1")
            assert view is not None and view.slots == ()
            assert source.shown["1"] == ("Starter",)

            clock.now += 35.0
            sync.wake("1")
            await settle_names(sync)
            assert port.writes == []
            view2 = sync.inspect("1")
            assert view2 is not None and view2.slots == ()
            assert source.shown["1"] == ("Starter",)

            clock.now += 70.0
            sync.wake("1")
            await settle_names(sync)
            assert port.wire["1"] == "New"
            assert source.shown["1"] == ("New",)

    asyncio.run(run())


def test_stale_confirm_base_cleared_before_subsequent_write(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)

        class FlakyConfirmSource(FakeSource):
            def __init__(
                self,
                titles: dict[str, str],
                *,
                shown: dict[str, tuple[str, ...]],
                autos: dict[str, int | None],
                fail_once: set[str],
            ) -> None:
                super().__init__(titles, shown=shown, autos=autos)
                self._fail_once = fail_once

            def confirm_title_shown(self, key: str, title: str) -> None:
                if title in self._fail_once:
                    self._fail_once.remove(title)
                    raise OSError(f"transient confirm error for {title}")
                super().confirm_title_shown(key, title)

        for mode in ("unclear_landed", "ok"):
            source = FlakyConfirmSource(
                {"1": "Beta"},
                shown={"1": ("Zero", "Alpha")},
                autos={"1": 1},
                fail_once={"Alpha", "Beta"} if mode == "ok" else {"Alpha"},
            )
            port = FakePlatformPort(clock, cap=2, window=600.0)
            port.wire["1"] = "Alpha"
            if mode == "unclear_landed":
                port.next_write_result.append("unclear_landed")
            async with _running_sync(
                source, port, clock, data_dir=tmp_path / mode
            ) as sync:
                sync.title_changed("1")
                await settle_names(sync)
                clock.now += 61.0
                sync.wake("1")
                await settle_names(sync)
                assert "Beta" in source.shown["1"]
                assert source.titles["1"] == "Beta"
                assert source.autos["1"] == 1

    asyncio.run(run())


def test_adoption_failure_never_clobbers_human(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "human"
        adopt_started, adopt_gate = asyncio.Event(), asyncio.Event()
        fail_once = [True]

        class _FlakySource(FakeSource):
            async def adopt(
                self, key: str, base: str, *, keep_shown: Sequence[str] = ()
            ) -> None:
                adopt_started.set()
                await adopt_gate.wait()
                if fail_once[0]:
                    fail_once[0] = False
                    raise OSError("transient store error")
                await super().adopt(key, base, keep_shown=keep_shown)

        source = _FlakySource({"1": "old"})
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.created("1", "old")
            sync.thread_update("1")
            await asyncio.wait_for(adopt_started.wait(), 1.0)
            adopt_gate.set()
            await settle_names(sync)
            assert port.wire["1"] == "human"
            assert port.writes == []
            assert source.titles["1"] == "old"
            clock.now += 35.0
            sync.wake("1")
            await settle_names(sync)
            assert source.titles["1"] == "human"
            assert port.wire["1"] == "human"
            assert port.writes == []

    asyncio.run(run())


def test_archive_rename_adopts_via_archived_rest_read(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        source = FakeSource({"1": "Starter"}, autos={"1": 0})
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "Starter"
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.created("1", "Starter")
            source.set_desired("1", "Auto", auto=1)
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == "Auto"
            reads_before = len(port.reads)
            port.wire["1"] = "Human while archiving"
            port.archived.add("1")
            sync.thread_update("1")
            await settle_names(sync)
            assert source.titles["1"] == "Human while archiving"
            assert source.autos["1"] is None
            assert len(port.reads) == reads_before + 1
            view = sync.inspect("1")
            assert view is not None and view.park == "archived"

    asyncio.run(run())


def test_shutdown_during_write_ahead_rolls_back_unsent_shown_title(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        put_started, put_gate = threading.Event(), threading.Event()

        class BlockingSource(FakeSource):
            def record_title_shown(self, key: str, title: str) -> bool:
                added = super().record_title_shown(key, title)
                put_started.set()
                assert put_gate.wait(5.0)
                return added

        source = BlockingSource({"1": "Starter"})
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "Starter"
        sync = NameSync(
            DiscordCodec(),
            source,
            limits=Limits(pacer_burst=100, pacer_rate=1000.0),
            data_dir=tmp_path,
            clock=clock,
        )
        sync.start(port)
        try:
            sync.created("1", "Starter")
            source.set_desired("1", "Unsent")
            sync.title_changed("1")
            assert await asyncio.to_thread(put_started.wait, 2.0)
            shutdown = asyncio.create_task(sync.stop())
            await asyncio.sleep(0)
            assert not shutdown.done()
            put_gate.set()
            await shutdown
            assert port.writes == []
            assert source.shown["1"] == ("Starter",)
        finally:
            put_gate.set()

    asyncio.run(run())


def test_stale_gone_read_does_not_park_over_newer_gateway_hint(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        read_started, release = asyncio.Event(), asyncio.Event()

        class SlowGonePort(FakePlatformPort):
            async def read(self, key: str) -> Any:
                if not read_started.is_set():
                    read_started.set()
                    await release.wait()
                    return Gone()
                return await super().read(key)

        source = FakeSource({"1": "Starter"})
        port = SlowGonePort(clock, cap=2, window=600.0)
        port.wire["1"] = "Starter"
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.created("1", "Starter")
            source.set_desired("1", "Pending")
            sync.title_changed("1")
            await asyncio.wait_for(read_started.wait(), 2.0)
            port.wire["1"] = "Human"
            sync.thread_update("1")
            release.set()
            await settle_names(sync)
            assert source.titles["1"] == "Human"
            assert port.wire["1"] == "Human"
            assert len(port.reads) >= 1

    asyncio.run(run())


def test_crash_after_title_write_and_offline_commit_apply_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        lim = Limits(
            delay=30.0, unblock_delay=60.0, hold=600.0, cap=2, pacer_rate=1000.0
        )
        dir_a = tmp_path / "a"
        port_a = FakePlatformPort(clock, cap=2, window=600.0)
        port_a.wire["1"] = "ugly"
        source_a = FakeSource(
            titles={"1": "ugly"}, autos={"1": 0}, created_at={"1": clock.now}
        )
        sync_a1 = NameSync(
            DiscordCodec(), source_a, limits=lim, data_dir=dir_a, clock=clock
        )
        sync_a1.start(port_a)
        sync_a1.created("1", "ugly")

        class _Crash(BaseException):
            pass

        orig_write = port_a.write

        async def crash_after_apply(
            key: str, name: str, *, is_stale: Callable[[], bool] | None = None
        ) -> Any:
            await orig_write(key, name, is_stale=is_stale)
            raise _Crash()

        monkeypatch.setattr(port_a, "write", crash_after_apply)
        source_a.set_desired("1", "Clean", auto=1)
        sync_a1.title_changed("1")
        try:
            await settle_names(sync_a1)
        except _Crash:
            pass
        orig_save = Ledger.save
        monkeypatch.setattr(Ledger, "save", lambda _self, _s: None)
        await sync_a1.stop()
        monkeypatch.setattr(Ledger, "save", orig_save)
        assert port_a.wire["1"] == "Clean"

        monkeypatch.setattr(port_a, "write", orig_write)
        async with _running_sync(
            source_a, port_a, clock, data_dir=dir_a, limits=lim
        ) as sync_a2:
            sync_a2.on_active("1")
            sync_a2.desire("1", BELL)
            clock.now += 61.0
            sync_a2.wake("1")
            await settle_names(sync_a2)
            assert port_a.wire["1"] == f"{BELL}Clean"

        dir_b = tmp_path / "b"
        port_b = FakePlatformPort(clock, cap=2, window=600.0)
        port_b.wire["1"] = "Starter"
        source_b = FakeSource({"1": "Starter"})
        source_b.set_desired("1", "A", auto=1)
        source_b.set_desired("1", "B", auto=5)
        assert source_b.shown["1"] == ("Starter",)
        async with _running_sync(
            source_b, port_b, clock, data_dir=dir_b, limits=lim
        ) as sync_b2:
            sync_b2.on_active("1")
            await settle_names(sync_b2)
            assert source_b.titles["1"] == "B" and port_b.wire["1"] == "B"
            assert source_b.shown["1"] == ("B",)

    asyncio.run(run())


def test_reconcile_status_notifies_new_entry_on_desire_and_desire_if_absent(
    tmp_path: Path,
) -> None:
    """Regression for #531: newly created entries wake even when initial badge is ''."""

    async def run() -> None:
        clock = FakeClock(10_000.0)
        lim = Limits(delay=30.0, unblock_delay=60.0, pacer_burst=100, pacer_rate=1000.0)
        port = FakePlatformPort(clock, cap=4, window=600.0)
        port.wire.update({"1": f"{BELL}Topic 1", "2": f"{BELL}Topic 2", "3": "Topic 3"})
        source = FakeSource({"1": "Topic 1", "2": "Topic 2", "3": "Topic 3"})
        sync = NameSync(
            DiscordCodec(),
            source,
            limits=lim,
            data_dir=tmp_path,
            clock=clock,
            reconcile_status=True,
        )
        sync.start(port)
        try:
            assert sync.desire("1", "") is True
            assert sync.desire_if_absent("2", "") is True
            assert sync.desire_if_absent("3", BELL) is True
            await settle_names(sync)
            assert len(port.reads) == 3
            clock.now += 61.0
            for k in ("1", "2", "3"):
                sync.wake(k)
            await settle_names(sync)
            assert port.wire == {"1": "Topic 1", "2": "Topic 2", "3": f"{BELL}Topic 3"}
        finally:
            await sync.stop()

    asyncio.run(run())
