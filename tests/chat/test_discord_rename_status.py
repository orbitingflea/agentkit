"""Tests for Discord rename races, timeouts, restart recovery, and overlength titles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import discord
import pytest
from support.discord_title_harness import (
    BELL,
    TITLE_PROJECT,
    FakeThread,
    TitleHarness,
    http_error,
    make_event,
    running_title,
    set_event,
    wait_until,
)

import agentkit.chat.discord as discord_mod
from agentkit.chat._store import ThreadStore


def _rename(
    h: TitleHarness, tmp_path: Path, thread: FakeThread, title: str, **kw: Any
) -> bool:
    found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return h.core.set_title(found.id, title, **kw)


def _short_port_timeout(monkeypatch: pytest.MonkeyPatch, timeout: float = 0.05) -> None:
    real = discord_mod.DiscordPort
    monkeypatch.setattr(
        discord_mod,
        "DiscordPort",
        lambda client, place_of, *, io_timeout=timeout: real(
            client, place_of, io_timeout=timeout
        ),
    )


def test_title_during_status_read_replans_from_latest(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        h.status(thread, "in_progress")
        gate = h.client.fetch_gate = h.call(make_event())
        h.poke(thread, after=30)
        wait_until(lambda: h.client.fetches > 0)
        assert _rename(h, tmp_path, thread, "Better", expected_title="Starter")
        h.client.fetch_gate = None
        h.call(set_event(gate))
        wait_until(lambda: thread.edits == ["⏩ Better"])


def test_post_patch_human_rename_is_adopted_and_ignores_stale_payload(
    tmp_path: Path,
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        assert _rename(h, tmp_path, thread, "Bot", expected_title="topic")
        wait_until(lambda: thread.edits == ["Bot"])
        thread.name = "Human"
        h.poke(thread, name="Human")
        wait_until(lambda: h.title(thread) == "Human")
        assert thread.edits == ["Bot"]
        assert thread.name == "Human"
        # Gateway payload is a 1-bit wake bell; live REST truth stays "Human".
        h.poke(thread, name="Bot")
        assert h.title(thread) == "Human" and thread.edits == ["Bot"]


def test_metadata_update_keeps_full_title(tmp_path: Path) -> None:
    full = "x" * 99 + "y"
    with running_title(tmp_path) as h:
        thread = h.thread(full)
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        h.poke(thread)
        h.poke(thread, after=600)
        assert h.title(thread) == full and len(thread.edits) == 1


def test_unclear_patch_spends_slot_and_rereads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_port_timeout(monkeypatch, 0.05)
    with running_title(tmp_path) as h:
        thread = h.thread()
        key = str(thread.id)
        thread.gate = h.call(make_event())
        assert _rename(h, tmp_path, thread, "Slow", expected_title="topic")
        assert thread.edit_started.wait(5)
        wait_until(
            lambda: (v := h.adapter.inspect_name(key)) is not None
            and v.unclear_retry_at > h.clock.now
            and v.need_read
        )
        view = h.adapter.inspect_name(key)
        assert view is not None and view.need_read and len(view.slots) == 1
        thread.gate = None
        h.status(thread, "done")
        h.poke(thread, after=61)
        wait_until(lambda: thread.edits == ["✅ Slow"])
        assert h.title(thread) == "Slow"
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        assert thread.edits == ["✅ Slow"]
        h.poke(thread, after=580)
        assert thread.edits == ["✅ Slow", f"{BELL}Slow"]


def test_stop_and_restart_applies_committed_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        key = str(thread.id)
        loop = h.client.loop
        assert loop is not None
        orig_cst = loop.call_soon_threadsafe
        kicks: list[tuple[Any, tuple[Any, ...]]] = []

        def spy_cst(callback: Any, *args: Any, **kwargs: Any) -> Any:
            if len(args) == 2 and args[0] == key and isinstance(args[1], int):
                kicks.append((callback, args))
            return orig_cst(callback, *args, **kwargs)

        monkeypatch.setattr(loop, "call_soon_threadsafe", spy_cst)
        h.status(thread, "done")
        monkeypatch.setattr(loop, "call_soon_threadsafe", orig_cst)
        assert kicks
        stale_cb, stale_args = kicks[-1]
        h.client.fetch_gate = h.call(make_event())
        assert _rename(h, tmp_path, thread, "New", expected_title="topic")
        wait_until(lambda: h.client.fetches > 0)
        h.adapter.stop()
        assert h.worker is not None
        h.worker.join(5)
        assert thread.edits == [] and h.title(thread) == "New"
        assert h.adapter.name_keys() == frozenset()
        h.client.fetch_gate = None
        h.client.started.clear()
        h.client.guild.active = [thread]
        h.start()
        h.status(thread, "done")
        h.call(h.client.on_ready())
        h.poke(thread, after=30)
        wait_until(lambda: thread.edits == ["✅ New"])
        wait_until(
            lambda: (v := h.adapter.inspect_name(key)) is not None and not v.has_task
        )
        fetches_before = h.client.fetches

        async def replay_stale() -> bool:
            stale_cb(*stale_args)
            view = h.adapter.inspect_name(key)
            return view is not None and view.has_task

        assert h.call(replay_stale()) is False
        h.wait_idle(thread)
        assert h.client.fetches == fetches_before
        assert thread.edits == ["✅ New"]


def test_first_rest_read_forwards_prior_human_rename(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        thread.name = "Human"
        assert _rename(h, tmp_path, thread, "Bot", expected_title="Starter")
        wait_until(lambda: h.title(thread) == "Human")
        assert thread.edits == []
        h.poke(thread)
        assert h.title(thread) == "Human" and thread.edits == []


def test_first_status_sync_forwards_prior_human_rename(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        thread.name = "Human"
        h.status(thread, "in_progress")
        h.poke(thread, after=30)
        wait_until(lambda: h.title(thread) == "Human")
        assert thread.edits == ["⏩ Human"]


def test_archived_park_stays_quiet_until_unarchive_then_applies_title(
    tmp_path: Path,
) -> None:
    with running_title(tmp_path, reconcile_status=False) as h:
        thread = h.thread("Starter")
        key = str(thread.id)
        thread.archived = True
        h.status(thread, "done")
        h.poke(thread, after=30)
        view = h.adapter.inspect_name(key)
        assert view is not None and view.park == "archived"
        fetches_while_parked = h.client.fetches
        assert _rename(h, tmp_path, thread, "Fresh", expected_title="Starter")
        h.wait_idle(thread)
        assert h.client.fetches == fetches_while_parked
        assert thread.edits == [] and h.title(thread) == "Fresh"
        thread.archived = False
        h.poke(thread)
        wait_until(lambda: thread.edits == ["✅ Fresh"])


def test_unarchive_during_archived_fetch_retries(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        thread.archived = True
        h.status(thread, "done")
        gate = h.client.fetch_gate = h.call(make_event())
        h.poke(thread, after=30)
        wait_until(lambda: h.client.fetches > 0)
        thread.archived = False
        h.client.fetch_gate = None
        h.wake(thread)
        h.call(set_event(gate))
        wait_until(lambda: thread.edits == ["✅ Starter"])


def test_human_rename_after_unconditional_set_title_is_adopted(
    tmp_path: Path,
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        assert _rename(h, tmp_path, thread, "Bot")
        wait_until(lambda: thread.edits == ["Bot"])
        thread.name = "Human"
        h.poke(thread, name="Human")
        wait_until(lambda: h.title(thread) == "Human")
        assert thread.edits == ["Bot"]


def test_ambiguous_title_timeout_recognizes_landed_rename_without_resending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_port_timeout(monkeypatch, 0.05)
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        key = str(thread.id)
        thread.gate = h.call(make_event())
        assert _rename(h, tmp_path, thread, "Landed", expected_title="Starter")
        assert thread.edit_started.wait(5)
        wait_until(
            lambda: (v := h.adapter.inspect_name(key)) is not None
            and v.unclear_retry_at > h.clock.now
            and v.need_read
        )
        view = h.adapter.inspect_name(key)
        assert view is not None and view.need_read and view.need_write
        thread.gate = None
        thread.name = "Landed"
        h.poke(thread, after=61)
        wait_until(
            lambda: (v := h.adapter.inspect_name(key)) is not None
            and not v.need_read
            and not v.need_write
        )
        assert h.title(thread) == "Landed"
        assert thread.edits == []


def test_first_status_preserves_overlength_title_base(tmp_path: Path) -> None:
    full = "x" * 120
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        assert _rename(h, tmp_path, thread, full, expected_title="Starter")
        wait_until(lambda: thread.edits == [full[:100]])
        h.status(thread, "done")
        h.poke(thread, after=605)
        h.clock.now += 605
        assert _rename(h, tmp_path, thread, "Short", expected_title=full)
        wait_until(lambda: thread.edits[-1] == "✅ Short")
        assert h.title(thread) == "Short"


def test_baseline_rest_read_keeps_overlength_title_and_skips_unchanged_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = "z" * 120
    renames: list[tuple[Any, ...]] = []
    with running_title(tmp_path) as h:
        real = h.core.on_rename
        monkeypatch.setattr(
            h.core,
            "on_rename",
            lambda *args: (renames.append(args), real(*args))[1],
        )
        thread = h.thread(full)
        thread.name = full[:100]
        h.status(thread, "in_progress")
        h.clock.now += 30
        h.wake(thread)
        wait_until(lambda: thread.edits == ["⏩ " + full[:98]])
        h.wait_idle(thread)
        assert h.title(thread) == full and renames == []
        plain = h.thread("Starter")
        h.status(plain, "done")
        h.clock.now += 30
        h.wake(plain)
        wait_until(lambda: plain.edits == ["✅ Starter"])
        h.wait_idle(plain)
        assert h.title(plain) == "Starter" and renames == []


def test_human_rename_after_timeout_is_adopted_once_unclear_window_elapses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_port_timeout(monkeypatch, 0.05)
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        key = str(thread.id)
        thread.gate = h.call(make_event())
        assert _rename(h, tmp_path, thread, "Bot", expected_title="Starter")
        assert thread.edit_started.wait(5)
        wait_until(
            lambda: (v := h.adapter.inspect_name(key)) is not None
            and v.unclear_retry_at > h.clock.now
            and v.need_read
        )
        thread.gate = None
        thread.name = "Human"
        h.poke(thread, after=61)
        wait_until(lambda: h.title(thread) == "Human")
        assert thread.edits == []
        assert thread.name == "Human"


def test_status_only_overlength_base_accepts_full_expected_title(
    tmp_path: Path,
) -> None:
    full = "x" * 120
    with running_title(tmp_path) as h:
        thread = h.thread(full)
        key = str(thread.id)
        thread.name = full[:100]
        h.status(thread, "in_progress")
        h.clock.now += 30
        h.wake(thread)
        wait_until(lambda: thread.edits == ["⏩ " + "x" * 98])
        h.wait_idle(thread)
        view = h.adapter.inspect_name(key)
        assert view is not None and not view.need_write
        assert thread.name == "⏩ " + "x" * 98
        assert _rename(h, tmp_path, thread, "Short", expected_title=full, auto_stage=1)
        wait_until(lambda: thread.edits[-1] == "⏩ Short")
        h.wait_idle(thread)
        assert h.title(thread) == "Short"
        found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, key)
        view2 = h.adapter.inspect_name(key)
        assert found is not None and found.title_auto == 1
        assert view2 is not None and not view2.need_write
        assert thread.name == "⏩ Short"


def test_stale_permission_error_does_not_park_new_status(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        key = str(thread.id)
        thread.gate = h.call(make_event())
        thread.errors.append(http_error(discord.Forbidden, 403, 50013))
        h.status(thread, "done")
        h.poke(thread, after=30)
        assert thread.edit_started.wait(5)
        h.status(thread, "blocked")
        assert thread.gate is not None
        h.call(set_event(thread.gate))
        wait_until(lambda: not thread.errors)
        h.wait_idle(thread)
        view = h.adapter.inspect_name(key)
        assert view is not None and view.park is None
        h.poke(thread, after=30)
        assert thread.edits == [f"{BELL}topic"]
