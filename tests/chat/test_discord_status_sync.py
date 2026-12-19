"""Tests for Discord status reconciliation errors, adoption, and ready sync."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest
from support.discord_title_harness import (
    BELL,
    FakeThread,
    http_error,
    make_event,
    running_title,
    set_event,
    wait_until,
)


def test_rate_limit_waits_retry_after(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        thread.errors.append(discord.RateLimited(120.0))
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        h.poke(thread, after=100)
        assert thread.edits == []
        h.poke(thread, after=21)
        assert thread.edits == [f"{BELL}topic"]


def test_archived_thread_waits_for_unarchive(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        thread.archived = True
        h.status(thread, "done")
        h.poke(thread, after=60)
        assert thread.edits == []
        thread.archived = False
        thread.errors.append(http_error(discord.HTTPException, 400, 50083))
        h.poke(thread)
        assert thread.edits == []
        h.poke(thread)
        wait_until(lambda: thread.edits == ["✅ topic"])


def test_permission_and_unknown_channel_errors_stop_retries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with running_title(tmp_path) as h:
        denied = h.thread("denied")
        denied.errors.append(http_error(discord.Forbidden, 403, 50013))
        h.status(denied, "done")
        with caplog.at_level(logging.WARNING):
            h.poke(denied, after=60)
        h.poke(denied, after=60)
        h.poke(denied, after=60)
        assert denied.edits == []
        assert "Cannot rename" in caplog.text
        h.status(denied, "blocked")
        h.poke(denied, after=60)
        assert denied.edits == [f"{BELL}denied"]

        gone = h.thread("gone")
        h.client.cached = False
        del h.client.threads[gone.id]
        before = h.client.fetches
        h.status(gone, "done")
        wait_until(
            lambda: (v := h.adapter.inspect_name(str(gone.id))) is not None
            and v.park == "gone"
            and not v.has_task
        )
        h.status(gone, "blocked")
        h.status(gone, "in_progress")
        h.clock.now += 60
        h.wait_idle(gone)
        assert h.client.fetches == before + 1


def test_transient_errors_retry_with_backoff_on_their_own(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    kwargs: dict[str, Any] = {"status_delay": 0.05, "status_max_renames": 3}
    with running_title(tmp_path, start=False, _clock=time.monotonic, **kwargs) as h:
        thread = h.thread()
        thread.errors += [
            http_error(discord.HTTPException, 400, 50035),
            http_error(discord.HTTPException, 400, 50035),
        ]
        h.status(thread, "blocked")
        with caplog.at_level(logging.WARNING):
            began = time.monotonic()
            h.start()
            wait_until(lambda: thread.edits == [f"{BELL}topic"])
        assert time.monotonic() - began >= 0.15
        assert caplog.text.count("Failed to rename thread") == 2


def test_status_flip_during_fetch_waits_from_latest_change(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.client.cached = False
        gate = h.client.fetch_gate = h.call(make_event())
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        wait_until(lambda: h.client.fetches > 0)
        h.clock.now += 10
        h.status(thread, "done")
        h.status(thread, "blocked")
        h.call(set_event(gate))
        h.wait_idle(thread)
        assert thread.edits == []
        h.poke(thread, after=29)
        assert thread.edits == []
        h.poke(thread, after=1)
        assert thread.edits == [f"{BELL}topic"]


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("type", discord.ChannelType.private_thread),
        ("guild", SimpleNamespace(id=9)),
        ("parent_id", 99),
    ],
)
def test_channel_outside_project_is_never_renamed(
    tmp_path: Path, attr: str, value: Any
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        setattr(thread, attr, value)
        h.status(thread, "done")
        h.poke(thread, after=60)
        assert thread.edits == []


def test_truncated_title_survives_echo_and_is_restored(tmp_path: Path) -> None:
    full = "x" * 99 + "y"
    with running_title(tmp_path) as h:
        thread = h.thread(full)
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        assert thread.edits == [BELL + "x" * 98]
        h.poke(thread)
        assert h.title(thread) == full
        h.status(thread, None)
        h.poke(thread, after=605)
        assert thread.edits[-1] == full
        h.poke(thread)
        assert h.title(thread) == full


def test_manual_rename_dropping_prefix_reapplies_it(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Foo")
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        for name in (f"{BELL}Foo", f"{BELL}Bar"):
            thread.name = name
            h.poke(thread, after=600)
        assert thread.edits == [f"{BELL}Foo"] and h.title(thread) == "Bar"
        thread.name = "Bar"
        h.poke(thread, after=1)
        assert thread.edits[1:] == [f"{BELL}Bar"] and h.title(thread) == "Bar"


def test_status_change_during_edit_reschedules(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        thread.gate = h.call(make_event())
        h.status(thread, "in_progress")
        h.poke(thread, after=60)
        assert thread.edit_started.wait(5)
        h.status(thread, "blocked")
        h.poke(thread)
        assert thread.gate is not None
        h.call(set_event(thread.gate))
        wait_until(lambda: thread.edits == ["⏩ topic"])
        h.poke(thread, after=60)
        assert thread.edits == ["⏩ topic", f"{BELL}topic"]


def test_shutdown_waits_for_in_flight_edit_and_cancels_idle(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        gate = thread.gate = h.call(make_event())
        h.status(thread, "done")
        h.poke(thread, after=60)
        assert thread.edit_started.wait(5)
        other = h.thread("other")
        h.status(other, "done")
        h.call(set_event(gate))
        wait_until(lambda: thread.edits == ["✅ topic"])
        assert other.edits == []


@pytest.mark.parametrize("reconcile", [True, False])
def test_inbound_titles_drop_status_prefix_only_with_status(
    tmp_path: Path, reconcile: bool
) -> None:
    with running_title(tmp_path, reconcile_status=reconcile) as h:
        thread = FakeThread("✅ Launch checklist")
        h.client.threads[thread.id] = thread
        h.message(thread, "hi")
        keep = "" if reconcile else "✅ "
        assert h.title(thread) == f"{keep}Launch checklist"
        thread.name = f"{BELL}renamed"
        h.poke(thread)
        wait_until(
            lambda: h.title(thread) == ("renamed" if reconcile else f"{BELL}renamed")
        )
        h.status(thread, "done")
        thread.name = "⏩ again"
        h.poke(thread)
        wait_until(lambda: h.title(thread) == "again")


@pytest.mark.parametrize("reconcile", [True, False])
def test_adoption_reconciles_stale_status_prefix_only_with_status(
    tmp_path: Path, reconcile: bool
) -> None:
    with running_title(tmp_path, reconcile_status=reconcile) as h:
        thread = FakeThread("✅ Launch checklist")
        h.client.threads[thread.id] = thread
        h.message(thread, "hi")
        view = h.adapter.inspect_name(str(thread.id))
        assert (view is not None and view.badge is not None) is reconcile
        h.poke(thread, after=30)
        assert thread.edits == (["Launch checklist"] if reconcile else [])


def test_sync_none_for_unmanaged_thread_does_not_fetch_or_register(
    tmp_path: Path,
) -> None:
    with running_title(
        tmp_path,
        start=False,
        reconcile_status=True,
        status_delay=0.02,
        _clock=time.monotonic,
    ) as h:
        thread = h.thread("historical")
        h.core.sync_display_statuses({})
        assert h.adapter.inspect_name(str(thread.id)) is None
        h.start()
        time.sleep(0.08)
        h.wait_idle(thread)
        assert thread.edits == []
        assert h.client.fetches == 0


@pytest.mark.parametrize("reconcile", [True, False])
def test_ready_strips_prefixes_of_tasks_deleted_offline(
    tmp_path: Path, reconcile: bool
) -> None:
    with running_title(tmp_path, start=False, reconcile_status=reconcile) as h:
        stale = h.thread("✅ stale")
        wanted = h.thread("✅ wanted")
        plain = h.thread("plain")
        h.status(wanted, "done")
        h.client.guild.active = [stale, wanted, plain]
        h.start()
        h.call(h.client.on_ready())
        h.clock.now += 29
        for thread in (stale, wanted, plain):
            h.poke(thread)
        assert stale.edits == []
        h.clock.now += 1
        for thread in (stale, wanted, plain):
            h.poke(thread)
        assert stale.edits == (["stale"] if reconcile else [])
        assert wanted.edits == plain.edits == []
        unarchived = h.thread(f"{BELL}back")
        h.poke(unarchived, after=1)
        h.poke(unarchived, after=60)
        if reconcile:
            wait_until(lambda: unarchived.edits == ["back"])
        else:
            assert unarchived.edits == []


def test_empty_snapshot_clears_stale_prefix_after_ready_listing_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_once() -> list[Any]:
        raise RuntimeError("temporary active_threads failure")

    with running_title(
        tmp_path,
        start=False,
        reconcile_status=True,
        status_delay=0.03,
        _clock=time.monotonic,
    ) as h:
        thread = h.thread("✅ stale")
        h.client.guild.active = [thread]
        assert h.core.sync_display_statuses({}) == 1
        h.start()
        with monkeypatch.context() as mp:
            mp.setattr(h.client.guild, "active_threads", fail_once)
            h.call(h.client.on_ready())
        h.message(thread, "still active")
        assert h.core.sync_display_statuses({}) == 1
        wait_until(lambda: thread.name == "stale", timeout=1.0)
