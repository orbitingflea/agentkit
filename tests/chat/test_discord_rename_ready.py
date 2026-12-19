"""Boundary tests for Discord ready discovery, cold-start cutover, and ledger recovery."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest
from support.chat import chat
from support.discord_title_harness import (
    BELL,
    GUILD_ID,
    PARENT_ID,
    TITLE_PROJECT,
    Clock,
    FakeThread,
    TitleClient,
    TitleHarness,
    make_event,
    running_title,
    set_event,
    wait_until,
)

from agentkit.chat import Core, MockAdapter, MockRuntime
from agentkit.chat._names_ledger import Ledger
from agentkit.chat._names_model import LedgerState
from agentkit.chat._store import ThreadStore
from agentkit.chat.discord import DiscordAdapter


def _auto(tmp_path: Path, thread: FakeThread) -> int | None:
    found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return found.title_auto


def _rename(h: TitleHarness, thread: FakeThread, title: str | None, **kw: Any) -> bool:
    found = h.core.find_thread_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return h.core.set_title(found.id, title, **kw)


def test_ready_discovery_parks_archived_before_reads_and_keeps_new_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running_title(tmp_path, start=False) as h:
        archived = h.thread("offline archive")
        archived.archived = True
        Ledger(tmp_path).save(
            LedgerState(slots={str(archived.id): [h.clock.now - 10.0]})
        )
        discovering = threading.Event()
        ready = asyncio.Event()
        resume_snapshot = asyncio.Event()
        new_thread = FakeThread("Brand New Live Thread", created_at=h.clock.now)
        parent: Any = SimpleNamespace(
            id=PARENT_ID,
            type=discord.ChannelType.text,
            guild=h.client.guild,
        )

        async def create_thread(*, name: str, type: Any) -> FakeThread:
            new_thread.name = name
            h.client.threads[new_thread.id] = new_thread
            return new_thread

        parent.create_thread = create_thread
        h.client.guild.channels = [parent]
        h.client.threads[PARENT_ID] = parent

        async def active_threads() -> list[FakeThread]:
            discovering.set()
            await resume_snapshot.wait()
            return []

        async def wait_until_ready() -> None:
            await ready.wait()

        async def dispatch_ready() -> None:
            ready.set()
            await h.client.on_ready()

        monkeypatch.setattr(h.client.guild, "active_threads", active_threads)
        monkeypatch.setattr(h.client, "wait_until_ready", wait_until_ready)
        h.start()
        assert h.client.loop is not None
        pending = asyncio.run_coroutine_threadsafe(dispatch_ready(), h.client.loop)
        assert discovering.wait(2)
        opened = h.core.open_thread(
            TITLE_PROJECT, "Brand New Live Thread", allow_empty=True
        )
        assert opened.key == str(new_thread.id)
        h.call(set_event(resume_snapshot))
        pending.result(timeout=5)
        assert h.client.fetches == 0
        arch_view = h.adapter.inspect_name(str(archived.id))
        open_view = h.adapter.inspect_name(opened.key)
        assert arch_view is not None and arch_view.park == "archived"
        assert open_view is not None and open_view.park is None


def test_created_avoids_sync_ledger_write_and_derives_hold_from_snowflake(
    tmp_path: Path,
) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        thread = h.mention("fresh starter")
        assert not (tmp_path / "names.json").exists()
        h.status(thread, "blocked")
        h.poke(thread, after=599)
        assert thread.edits == []
        h.poke(thread, after=1)
        assert thread.edits == [f"{BELL}fresh starter"]


def test_i3_2_cutover_on_ready_preserves_pending_auto_title_and_adopts_human(
    tmp_path: Path,
) -> None:
    with running_title(tmp_path, start=False) as h:
        auto_thread = h.thread("Starter A")
        human_thread = h.thread("Starter B")
        assert _rename(
            h, auto_thread, "Auto Title", expected_title="Starter A", auto_stage=1
        )
        human_thread.name = "Human Title"
        assert not (tmp_path / "names.json").exists()
        h.client.guild.active = [auto_thread, human_thread]
        h.start()
        h.call(h.client.on_ready())
        wait_until(lambda: auto_thread.edits == ["Auto Title"])
        wait_until(lambda: h.title(human_thread) == "Human Title")
        assert h.title(auto_thread) == "Auto Title"
        assert _auto(tmp_path, auto_thread) == 1
        assert _auto(tmp_path, human_thread) is None
        assert human_thread.edits == []


def test_offline_human_rename_on_auto_titled_thread_without_ledger_is_adopted(
    tmp_path: Path,
) -> None:
    dir_a = tmp_path / "missing"
    dir_a.mkdir()
    with running_title(dir_a, start=False) as h1:
        thread = h1.thread("Starter")
        assert _rename(h1, thread, "Auto Title", expected_title="Starter", auto_stage=1)
    thread.name = "Human Title"
    with running_title(dir_a, start=False) as h2:
        h2.client.threads[thread.id] = thread
        h2.client.guild.active = [thread]
        h2.start()
        h2.call(h2.client.on_ready())
        wait_until(lambda: h2.title(thread) == "Human Title")
        assert thread.edits == []
        assert thread.name == "Human Title"
        assert _auto(dir_a, thread) is None

    dir_b = tmp_path / "pruned"
    dir_b.mkdir()
    with running_title(dir_b) as h1:
        t2 = h1.mention("Starter")
        assert _rename(h1, t2, "Auto Title", expected_title="Starter", auto_stage=1)
        wait_until(lambda: t2.name == "Auto Title")
        t2.archived = True
        h1.client.guild.active = []
        h1.call(h1.client.on_ready())
        h1.clock.now += 31.0 * 86400.0
        h1.call(h1.client.on_ready())
    t2.archived = False
    t2.name = "Revived Human Title"
    t2.edits.clear()
    with running_title(dir_b, start=False) as h2:
        h2.client.threads[t2.id] = t2
        h2.client.guild.active = [t2]
        h2.start()
        h2.call(h2.client.on_ready())
        wait_until(lambda: h2.title(t2) == "Revived Human Title")
        assert t2.edits == []
        assert _auto(dir_b, t2) is None


def test_cold_ledger_preserves_pending_manual_archived_and_503_titles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dir_m = tmp_path / "manual"
    dir_m.mkdir()
    with running_title(dir_m, start=False) as h1:
        t_man = h1.thread("Starter A")
        assert _rename(h1, t_man, "Manual B")
    assert not (dir_m / "names.json").exists()
    with running_title(dir_m, start=False) as h2:
        h2.client.threads[t_man.id] = t_man
        h2.client.guild.active = [t_man]
        h2.start()
        h2.call(h2.client.on_ready())
        wait_until(lambda: t_man.name == "Manual B")
        assert h2.title(t_man) == "Manual B"

    dir_a = tmp_path / "archived"
    dir_a.mkdir()
    with running_title(dir_a, start=False) as h1:
        t_arch = h1.thread("Starter A")
        assert _rename(
            h1, t_arch, "Pending Auto", expected_title="Starter A", auto_stage=1
        )
    t_arch.archived = True
    with running_title(dir_a, start=False) as h2:
        h2.client.threads[t_arch.id] = t_arch
        h2.client.guild.active = []
        h2.start()
        h2.call(h2.client.on_ready())
        t_arch.archived = False
        h2.poke(t_arch)
        wait_until(lambda: t_arch.name == "Pending Auto")
        assert h2.title(t_arch) == "Pending Auto" and _auto(dir_a, t_arch) == 1

    dir_f = tmp_path / "active_fail"
    dir_f.mkdir()
    with running_title(dir_f, start=False) as h1:
        t_fail = h1.thread("Starter")
        assert _rename(h1, t_fail, "Auto Title", expected_title="Starter", auto_stage=1)
    with running_title(dir_f, start=False) as h2:
        h2.client.threads[t_fail.id] = t_fail

        async def fail_active() -> list[FakeThread]:
            raise RuntimeError("503")

        monkeypatch.setattr(h2.client.guild, "active_threads", fail_active)
        h2.start()
        h2.call(h2.client.on_ready())
        h2.status(t_fail, "blocked")
        h2.poke(t_fail, after=35)
        wait_until(lambda: t_fail.name == f"{BELL}Auto Title")
        assert h2.title(t_fail) == "Auto Title" and _auto(dir_f, t_fail) == 1


def test_pruned_ledger_preserves_pending_auto_title_after_31d(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h1:
        thread = h1.mention("starter")
        h1.client.fetch_gate = h1.call(make_event())
        assert _rename(h1, thread, "Auto Title", expected_title="starter", auto_stage=1)
        thread.archived = True
        payload = SimpleNamespace(
            thread_id=thread.id,
            thread_type=discord.ChannelType.public_thread,
            guild_id=GUILD_ID,
            parent_id=PARENT_ID,
            data={"name": thread.name, "thread_metadata": {"archived": True}},
        )
        h1.call(h1.client.on_raw_thread_update(payload))
        wait_until(
            lambda: (v := h1.adapter.inspect_name(str(thread.id))) is not None
            and v.park == "archived"
        )
        start_now = h1.clock.now
    with running_title(tmp_path, title_hold=600.0, start=False) as h2:
        h2.clock.now = start_now + 31.0 * 86400.0
        h2.client.threads[thread.id] = thread
        h2.client.guild.active = []
        h2.start()
        h2.call(h2.client.on_ready())
        thread.archived = False
        h2.poke(thread)
        wait_until(lambda: thread.name == "Auto Title")
        assert h2.title(thread) == "Auto Title" and _auto(tmp_path, thread) == 1


def test_adopted_human_thread_keeps_core_first_title(tmp_path: Path) -> None:
    with running_title(tmp_path) as h1:
        h1.mention("bot thread")
        adopted = FakeThread("Old Human Topic", created_at=h1.clock.now)
        h1.client.threads[adopted.id] = adopted
        h1.message(adopted, "please help")
        stored = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(adopted.id))
        assert stored is not None and stored.title_shown == ("Old Human Topic",)
    with Core(data_dir=tmp_path, adapter=MockAdapter()) as offline:
        found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(adopted.id))
        assert found is not None
        assert offline.set_title(found.id, "New Manual Title")
    with running_title(tmp_path, start=False) as h2:
        h2.client.threads[adopted.id] = adopted
        h2.client.guild.active = [adopted]
        h2.start()
        h2.call(h2.client.on_ready())
        wait_until(lambda: adopted.name == "New Manual Title")
        assert h2.title(adopted) == "New Manual Title"


def test_keep_title_while_pending_and_hold_recovery_with_badge_diff(
    tmp_path: Path,
) -> None:
    dir_k = tmp_path / "keep_pending"
    dir_k.mkdir()
    with running_title(dir_k, title_hold=600.0) as h:
        thread = h.mention("Starter A")
        h.status(thread, "blocked")
        assert _rename(
            h, thread, "Pending auto B", expected_title="Starter A", auto_stage=1
        )
        assert _rename(
            h,
            thread,
            None,
            expected_title="Pending auto B",
            auto_stage=2,
            keep=True,
        )
        assert _auto(dir_k, thread) == 2
        thread.name = "Pending auto B"
        h.poke(thread)
        h.poke(thread, after=35)
        wait_until(lambda: thread.name == f"{BELL}Pending auto B")

    dir_b = tmp_path / "keep_badge_diff"
    dir_b.mkdir()
    with running_title(dir_b, title_hold=600.0) as h1:
        t2 = h1.mention("Starter")
        store = ThreadStore(dir_b)
        rec = store.find_by_key(TITLE_PROJECT, str(t2.id))
        assert rec is not None
        rec.title_auto = 1
        store.save(TITLE_PROJECT, rec)
    t2.name = "✅ Starter"
    t2.edits.clear()
    with running_title(dir_b, start=False, title_hold=600.0) as h2:
        h2.client.threads[t2.id] = t2
        h2.client.guild.active = [t2]
        h2.start()
        h2.status(t2, "blocked")
        h2.call(h2.client.on_ready())
        h2.poke(t2, after=60)
        wait_until(lambda: t2.name == f"{BELL}Starter")
        assert t2.edits == [f"{BELL}Starter"]


def test_ready_missing_configured_guild_does_not_park_other_guild_threads(
    tmp_path: Path,
) -> None:
    clock = Clock()
    client = TitleClient()
    adapter = DiscordAdapter(
        token="t",
        guild_ids=[GUILD_ID, 99],
        client_factory=lambda: client,
        _clock=clock,
        data_dir=tmp_path,
    )
    with chat(tmp_path, adapter, MockRuntime()) as (_core, router):
        adapter.bind(router)
        other = FakeThread("other", created_at=clock.now)
        other.guild = SimpleNamespace(id=99)
        client.threads[other.id] = other
        other_key = str(other.id)
        adapter.set_status("discord-99-2", other_key, "blocked")
        worker = threading.Thread(target=adapter.run, daemon=True)
        worker.start()
        assert client.started.wait(timeout=5)
        try:
            assert client.loop is not None
            asyncio.run_coroutine_threadsafe(client.on_ready(), client.loop).result(5)
            view = adapter.inspect_name(other_key)
            assert view is not None and view.park is None
        finally:
            adapter.stop()
            worker.join(timeout=5)
            assert not worker.is_alive()


def test_metadata_update_after_restart_keeps_truncated_opening_title(
    tmp_path: Path,
) -> None:
    full = "x" * 99 + "y"
    with running_title(tmp_path, reconcile_status=True) as h:
        thread = h.thread(full)
        thread.name = "⏩ " + "x" * 98
        h.poke(thread)
        h.poke(thread, after=60)
        assert h.title(thread) == full and _auto(tmp_path, thread) == 0


def test_discord_rename_with_archive_update_adopts_via_rest_and_no_on_change(
    tmp_path: Path,
) -> None:
    with running_title(tmp_path) as h:
        assert not hasattr(h.adapter, "on_change")
        thread = h.mention("Starter")
        fetches_before = h.client.fetches
        thread.name = "Archived Human Name"
        thread.archived = True
        payload = SimpleNamespace(
            thread_id=thread.id,
            thread_type=discord.ChannelType.public_thread,
            guild_id=GUILD_ID,
            parent_id=PARENT_ID,
            data={"name": "Archived Human Name", "thread_metadata": {"archived": True}},
        )
        h.call(h.client.on_raw_thread_update(payload))
        wait_until(lambda: h.title(thread) == "Archived Human Name")
        assert _auto(tmp_path, thread) is None
        assert h.client.fetches == fetches_before + 1
        view = h.adapter.inspect_name(str(thread.id))
        assert view is not None and view.park == "archived"


def test_set_title_rejects_disallowed_project(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        other_project = "discord-999-2"
        thread, _ = h.core.ensure_thread(other_project, "99999999", title="Outside")
        assert h.core.set_title(thread.id, "Blocked") is False
        stored = ThreadStore(tmp_path).load(other_project, thread.id)
        assert stored is not None and stored.title == "Outside"
