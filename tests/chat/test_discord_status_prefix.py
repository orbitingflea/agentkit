"""Tests for Discord status prefix helpers, validation, and stillness/budget pacing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast

import discord
import pytest
from support.discord_title_harness import (
    BELL,
    TITLE_PROJECT,
    make_event,
    running_title,
    set_event,
    wait_until,
)

from agentkit.chat._discord_names import (
    format_status_title,
    has_status_prefix,
    status_prefix,
    strip_status_prefix,
)
from agentkit.chat.discord import DiscordAdapter


def test_prefix_mapping_and_title_helpers() -> None:
    statuses = ("blocked", "in_progress", "done", "todo", None, "other")
    prefixes = ["\U0001f514 ", "⏩ ", "✅ ", "", "", ""]
    assert [status_prefix(s) for s in statuses] == prefixes
    assert all(len(prefix) == 2 and "️" not in prefix for prefix in prefixes[:3])
    assert strip_status_prefix("⏩ fix bug") == "fix bug"
    assert strip_status_prefix("✅️  fix bug") == "fix bug"
    assert strip_status_prefix("\U0001f514 ⏩ x") == "x"
    for name in ("⏩ ", "✅", "✅️ ", "✅fix", "plain", ""):
        assert strip_status_prefix(name) == name
        assert not has_status_prefix(name)
    assert has_status_prefix("\U0001f514 ask")
    assert format_status_title("⏩ fix", "✅ ") == "✅ fix"
    assert format_status_title("⏩ fix", "") == "fix"
    assert format_status_title("fix", "") == "fix"
    long = format_status_title("a" * 98 + " b", "⏩ ")
    assert long == "⏩ " + "a" * 98
    assert format_status_title("x" * 100, "\U0001f514 ") == "\U0001f514 " + "x" * 98


def test_set_status_validates_arguments() -> None:
    adapter = DiscordAdapter(token="t", guild_ids=[1])
    with pytest.raises(ValueError, match="allowed guild"):
        adapter.set_status("discord-9-2", "5", "done")
    with pytest.raises(ValueError, match="thread key"):
        adapter.set_status(TITLE_PROJECT, "x", "done")
    with pytest.raises(TypeError):
        adapter.set_status(TITLE_PROJECT, "5", cast(Any, 3))
    with pytest.raises(ValueError, match="non-empty"):
        adapter.set_status(TITLE_PROJECT, "5", "")
    adapter.set_status(TITLE_PROJECT, "5", "done")
    adapter.set_status(TITLE_PROJECT, "6", None)
    v5 = adapter.inspect_name("5")
    assert v5 is not None and v5.badge is not None
    assert adapter.inspect_name("6") is None
    adapter.set_status(TITLE_PROJECT, "005", None)
    v5_after = adapter.inspect_name("5")
    assert v5_after is not None and v5_after.badge is not None
    assert adapter.inspect_name("005") is None


def test_rename_waits_for_still_delay(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "in_progress")
        h.poke(thread, after=15)
        assert thread.edits == []
        h.status(thread, "in_progress")
        h.poke(thread, after=16)
        assert thread.edits == ["⏩ topic"]
        h.poke(thread)
        assert h.title(thread) == "topic"
        h.status(thread, "done")
        h.poke(thread, after=20)
        h.status(thread, "blocked")
        h.poke(thread, after=20)
        assert thread.edits == ["⏩ topic"]
        h.poke(thread, after=11)
        assert thread.edits == ["⏩ topic", f"{BELL}topic"]
        h.status(thread, "todo")
        h.poke(thread, after=605)
        h.poke(thread, after=31)
        assert thread.edits[-1] == "topic" and len(thread.edits) == 3


@pytest.mark.parametrize(
    ("status", "name"),
    [
        ("in_progress", "⏩ topic"),
        ("done", "✅ topic"),
        ("todo", "topic"),
        (None, "topic"),
    ],
)
def test_leaving_blocked_waits_unblock_delay_and_reserve(
    tmp_path: Path, status: str | None, name: str
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=29)
        assert thread.edits == []
        h.poke(thread, after=1)
        assert thread.edits == [f"{BELL}topic"]
        h.status(thread, status)
        h.poke(thread, after=59)
        assert thread.edits == [f"{BELL}topic"]
        h.poke(thread, after=1)
        assert thread.edits == [f"{BELL}topic"]
        h.poke(thread, after=543)
        assert thread.edits == [f"{BELL}topic", name]


def test_leaving_blocked_still_waits_for_rename_budget(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "in_progress")
        h.poke(thread, after=30)
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        assert thread.edits == ["⏩ topic", f"{BELL}topic"]
        h.status(thread, "done")
        h.poke(thread, after=600)
        assert len(thread.edits) == 2
        h.poke(thread, after=3)
        assert thread.edits[-1] == "✅ topic"


def test_leaving_blocked_still_waits_retry_after(tmp_path: Path) -> None:
    with running_title(tmp_path, status_max_renames=3) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        thread.errors.append(discord.RateLimited(120.0))
        h.status(thread, "in_progress")
        h.poke(thread, after=60)
        assert thread.edits == [f"{BELL}topic"] and not thread.errors
        h.poke(thread, after=119)
        assert thread.edits == [f"{BELL}topic"]
        h.poke(thread, after=1)
        assert thread.edits == [f"{BELL}topic", "⏩ topic"]


def test_rapid_changes_after_blocked_drop_stale_fetch(tmp_path: Path) -> None:
    with running_title(tmp_path, status_unblock_delay=0.0, status_max_renames=3) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        before = h.client.fetches
        gate = h.client.fetch_gate = h.call(make_event())
        h.status(thread, "in_progress")
        h.status(thread, "done")
        h.call(set_event(gate))
        wait_until(
            lambda: thread.edits == [f"{BELL}topic", "✅ topic"]
            and (v := h.adapter.inspect_name(str(thread.id))) is not None
            and not v.has_task
            and not h.adapter.is_name_busy(str(thread.id))
        )
        assert thread.edits == [f"{BELL}topic", "✅ topic"]
        assert h.client.fetches == before + 1


def test_returning_to_blocked_cancels_pending_unblock(tmp_path: Path) -> None:
    with running_title(tmp_path, status_unblock_delay=0.0, status_max_renames=3) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        before = h.client.fetches
        gate = h.client.fetch_gate = h.call(make_event())
        h.status(thread, "in_progress")
        h.status(thread, "blocked")
        h.call(set_event(gate))
        h.wait_idle(thread)
        h.poke(thread, after=30)
        assert h.client.fetches == before + 2
        assert thread.edits == [f"{BELL}topic"]


def test_unapplied_blocked_flicker_keeps_still_delay(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=10)
        assert thread.edits == []
        h.status(thread, "in_progress")
        assert thread.edits == []
        h.poke(thread, after=29)
        assert thread.edits == []
        h.poke(thread, after=1)
        assert thread.edits == ["⏩ topic"]


def test_queued_status_applies_on_real_timer_after_connect(tmp_path: Path) -> None:
    with running_title(
        tmp_path, start=False, status_delay=0.05, _clock=time.monotonic
    ) as h:
        thread = h.thread("✅ old")
        h.status(thread, "blocked")
        h.start()
        wait_until(lambda: thread.edits == [f"{BELL}old"])


def test_cooldown_delays_but_never_drops_updates(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "in_progress")
        h.poke(thread, after=60)
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        assert thread.edits == ["⏩ topic", f"{BELL}topic"]
        h.status(thread, "done")
        h.poke(thread, after=300)
        assert len(thread.edits) == 2
        h.poke(thread, after=299)
        assert len(thread.edits) == 2
        h.poke(thread, after=4)
        assert thread.edits[-1] == "✅ topic"


def test_unchanged_title_uses_no_rename_slot(tmp_path: Path) -> None:
    with running_title(tmp_path, status_max_renames=1) as h:
        thread = h.thread("⏩ topic")
        h.status(thread, "in_progress")
        h.poke(thread, after=60)
        h.status(thread, "done")
        h.poke(thread, after=60)
        assert thread.edits == ["✅ topic"]
