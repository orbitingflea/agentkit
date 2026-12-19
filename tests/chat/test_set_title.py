"""Tests for Core-first `Core.set_title` and `DiscordAdapter.title_changed`."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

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

from agentkit.chat import Core, MockAdapter, Thread
from agentkit.chat._store import ThreadStore


class _TitleAdapter(MockAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.pokes: list[tuple[str, str]] = []
        self.fail: Exception | None = None

    def title_changed(self, project: str, key: str) -> None:
        self.pokes.append((project, key))
        if self.fail is not None:
            raise self.fail


def _tid(core: Core, project: str = "p1", key: str = "k1") -> str:
    thread = core.find_thread_by_key(project, key)
    assert thread is not None
    return thread.id


def _title(core: Core, project: str = "p1", key: str = "k1") -> str:
    return next(t.title for t in core.list_threads(project) if t.key == key)


def _core(tmp_path: Path, adapter: Any) -> Core:
    core = Core(data_dir=tmp_path, adapter=adapter)
    core.receive("p1", "k1", "hi", title="Old")
    return core


def _set(h: TitleHarness, thread: FakeThread, title: str, **kw: Any) -> bool:
    found = h.core.find_thread_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return h.core.set_title(found.id, title, **kw)


def _view(h: TitleHarness, thread: FakeThread) -> Any:
    return h.adapter.inspect_name(str(thread.id))


def test_core_without_adapter_hook_persists_normalized_title(tmp_path: Path) -> None:
    with _core(tmp_path, MockAdapter()) as core:
        tid = _tid(core)
        assert core.set_title(tid, "  New \n  title\t") is True
        assert _title(core) == "New title"
        assert core.set_title(tid, "Other", expected_title="Old") is False
        assert core.set_title(tid, "Other", expected_title="New title") is True
        assert _title(core) == "Other"


def test_core_commits_first_and_pokes_key_only(tmp_path: Path) -> None:
    adapter = _TitleAdapter()
    with _core(tmp_path, adapter) as core:
        tid = _tid(core)
        assert core.on_rename("p1", "k1", "k2")
        assert core.set_title(tid, " New ", expected_title="Old") is True
        assert adapter.pokes == [("p1", "k2")]
        assert all(tid not in map(str, poke) for poke in adapter.pokes)
        assert _title(core, "p1", "k2") == "New"
        assert core.set_title(tid, "Other", expected_title="Stale") is False
        assert len(adapter.pokes) == 1


def test_core_title_changed_exception_does_not_revert_commit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = _TitleAdapter()
    adapter.fail = RuntimeError("poke boom")
    with (
        caplog.at_level(logging.WARNING, logger="agentkit-chat"),
        _core(tmp_path, adapter) as core,
    ):
        tid = _tid(core)
        assert core.set_title(tid, "Committed") is True
        assert _title(core) == "Committed"
        assert "title_changed failed" in caplog.text


def test_core_validates_and_resolves_thread_id(tmp_path: Path) -> None:
    adapter = _TitleAdapter()
    with _core(tmp_path, adapter) as core:
        tid = _tid(core)
        for args, kwargs in (
            ((cast(Any, 1), "t"), {}),
            ((tid, cast(Any, None)), {}),
            ((tid, "t"), {"expected_title": cast(Any, 3)}),
            ((tid, "t"), {"keep": cast(Any, "yes")}),
        ):
            with pytest.raises(TypeError):
                core.set_title(*args, **kwargs)
        with pytest.raises(ValueError, match="non-empty"):
            core.set_title(tid, " \n ")
        with pytest.raises(ValueError, match="keep=True"):
            core.set_title(tid, "t", keep=True)
        assert core.set_title("missing", "t") is False
        ThreadStore(tmp_path).save(
            "p2", Thread(id=tid, key="k9", title="x", session_id="s", status="open")
        )
        with pytest.raises(ValueError, match="Ambiguous"):
            core.set_title(tid, "t")
        assert adapter.pokes == []


def test_core_serializes_concurrent_titles(tmp_path: Path) -> None:
    adapter = _TitleAdapter()
    with _core(tmp_path, adapter) as core:
        tid = _tid(core)
        barrier = threading.Barrier(2)
        results: list[bool] = []

        def worker(title: str) -> None:
            barrier.wait()
            results.append(core.set_title(tid, title, expected_title="Old"))

        workers = [threading.Thread(target=worker, args=(t,)) for t in ("A", "B")]
        for w in workers:
            w.start()
        for w in workers:
            w.join(5)
        assert sorted(results) == [False, True]
        assert len(adapter.pokes) == 1
        assert _title(core) in ("A", "B")


def test_discord_commits_core_first_and_reconciles_async(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        assert _set(h, thread, "New name", expected_title="topic")
        assert h.title(thread) == "New name"
        wait_until(lambda: thread.edits == ["New name"])
        h.poke(thread)
        assert h.title(thread) == "New name"
        assert _set(h, thread, "New name")
        h.wait_idle(thread)
        assert thread.edits == ["New name"]


def test_discord_keeps_status_prefix_and_full_title(tmp_path: Path) -> None:
    full = "x" * 99 + "y"
    with running_title(tmp_path, status_max_renames=5) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        assert _set(h, thread, full, expected_title="topic")
        wait_until(lambda: thread.edits == [f"{BELL}topic", BELL + "x" * 98])
        h.poke(thread, after=5)
        assert h.title(thread) == full
        assert _set(h, thread, "short", expected_title=full)
        wait_until(lambda: thread.edits[-1] == f"{BELL}short")
        h.status(thread, None)
        h.poke(thread, after=60)
        wait_until(lambda: thread.edits[-1] == "short")
        assert h.title(thread) == "short"


def test_discord_adopts_live_human_rename_without_overwriting(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "in_progress")
        h.poke(thread, after=60)
        thread.name = "⏩ Human"
        assert _set(h, thread, "Bot", expected_title="topic")
        wait_until(lambda: h.title(thread) == "Human")
        assert thread.edits == ["⏩ topic"]
        h.poke(thread)
        assert h.title(thread) == "Human" and thread.edits == ["⏩ topic"]


def test_discord_strips_stale_prefix_when_reconciling(tmp_path: Path) -> None:
    with running_title(tmp_path, reconcile_status=True) as h:
        thread = h.thread("✅ stale")
        assert _set(h, thread, "fresh", expected_title="stale")
        h.poke(thread, after=35)
        wait_until(lambda: thread.edits == ["fresh"])
        assert h.title(thread) == "fresh"


def test_discord_shares_rename_budget_and_rate_limit(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "in_progress")
        h.poke(thread, after=60)
        assert _set(h, thread, "A", expected_title="topic")
        wait_until(lambda: thread.edits == ["⏩ topic", "⏩ A"])
        h.status(thread, "done")
        assert _set(h, thread, "B", expected_title="A")
        assert h.title(thread) == "B"
        h.poke(thread, after=60)
        assert thread.edits == ["⏩ topic", "⏩ A"]
        h.poke(thread, after=543)
        wait_until(lambda: thread.edits[-1] == "✅ B")
        h.clock.now += 605
        thread.errors.append(discord.RateLimited(120.0))
        assert _set(h, thread, "C", expected_title="B")
        assert h.title(thread) == "C"
        wait_until(lambda: len(thread.errors) == 0)
        h.poke(thread, after=119)
        assert thread.name == "✅ B"
        h.poke(thread, after=2)
        wait_until(lambda: thread.edits[-1] == "✅ C")
        assert h.title(thread) == "C"


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("archived", True),
        ("type", discord.ChannelType.private_thread),
        ("guild", SimpleNamespace(id=9)),
        ("parent_id", 99),
    ],
)
def test_discord_parks_threads_it_must_not_rename(
    tmp_path: Path, attr: str, value: Any
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        setattr(thread, attr, value)
        assert _set(h, thread, "New")
        wait_until(
            lambda: (v := _view(h, thread)) is not None
            and v.park in ("archived", "moved")
        )
        assert thread.edits == []


def test_discord_applies_committed_title_after_start_and_retries_after_forbidden(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with running_title(tmp_path, start=False) as h:
        thread = h.thread()
        assert _set(h, thread, "First")
        assert h.title(thread) == "First"
        h.start()
        h.client.guild.active = [thread]
        h.call(h.client.on_ready())
        wait_until(lambda: thread.name == "First")
        h.clock.now += 5
        thread.errors.append(http_error(discord.Forbidden, 403, 50013))
        with caplog.at_level(logging.WARNING):
            assert _set(h, thread, "New")
            wait_until(
                lambda: (v := _view(h, thread)) is not None and v.park == "forbidden"
            )
        assert "Cannot rename" in caplog.text
        h.clock.now += 5
        thread.errors.append(http_error(discord.HTTPException, 400, 50083))
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _set(h, thread, "Retry")
            wait_until(
                lambda: (v := _view(h, thread)) is not None and v.park == "archived"
            )
        assert "rename" not in caplog.text and len(thread.errors) == 0


def test_discord_title_only_thread_keeps_user_emoji(tmp_path: Path) -> None:
    long = "z" * 120
    with running_title(tmp_path) as h:
        thread = h.thread("plain")
        key = str(thread.id)
        assert _set(h, thread, f"✅ {long}")
        wait_until(lambda: thread.edits == [f"✅ {long}"[:100]])
        view = h.adapter.inspect_name(key)
        assert view is None or view.badge is None
        h.poke(thread)
        assert h.title(thread) == f"✅ {long}"
        thread.name = f"{BELL}mine"
        h.poke(thread)
        h.poke(thread, after=600)
        assert h.title(thread) == f"{BELL}mine" and len(thread.edits) == 1
        h.status(thread, "done")
        h.poke(thread, after=60)
        assert thread.edits[-1] == "✅ mine"
        view = h.adapter.inspect_name(key)
        assert view is not None and view.badge is not None


def test_discord_title_carries_pending_status_in_one_rename(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        thread = h.mention("topic")
        h.client.cached = True
        h.status(thread, "done")
        h.clock.now += 30
        before_fetches = h.client.fetches
        assert _set(h, thread, "Short", expected_title="topic")
        wait_until(lambda: thread.edits == ["✅ Short"])
        assert h.client.fetches == before_fetches + 1
        assert h.title(thread) == "Short"
        h.poke(thread)
        assert h.title(thread) == "Short"
        h.poke(thread, after=600)
        assert h.client.fetches == before_fetches + 3
        assert thread.edits == ["✅ Short"]


def test_discord_title_coalesces_or_skips_unsettled_badge(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        t1 = h.mention("starter")
        h.status(t1, "blocked")
        assert _set(h, t1, "better", expected_title="starter")
        h.wait_idle(t1)
        assert t1.edits == []
        h.poke(t1, after=30)
        assert t1.edits == [f"{BELL}better"] and h.title(t1) == "better"

        t2 = h.mention("work")
        h.status(t2, "blocked")
        h.poke(t2, after=30)
        assert t2.edits == [f"{BELL}work"]
        h.status(t2, "in_progress")
        assert _set(h, t2, "renamed", expected_title="work")
        h.poke(t2, after=30)
        assert t2.edits == [f"{BELL}work", f"{BELL}renamed"]


def test_discord_title_updates_within_98char_prefix_and_keeps_100char_base(
    tmp_path: Path,
) -> None:
    start = "a" * 97 + "X"
    target = "a" * 97 + "Y"
    with running_title(tmp_path) as h:
        thread = h.thread(start)
        assert _set(h, thread, target, expected_title=start)
        wait_until(lambda: thread.edits == [target])
        assert thread.name == target and h.title(thread) == target


def test_discord_title_rearms_for_status_changed_mid_rename(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        thread = h.mention("topic")
        h.status(thread, "done")
        h.clock.now += 30
        thread.gate = h.call(make_event())
        assert _set(h, thread, "Short", expected_title="topic")
        assert thread.edit_started.wait(5)
        h.status(thread, "blocked")
        h.call(set_event(thread.gate))
        wait_until(lambda: thread.edits == ["✅ Short"])
        h.poke(thread, after=29)
        assert thread.edits == ["✅ Short"]
        h.poke(thread, after=1)
        assert thread.edits == ["✅ Short", f"{BELL}Short"]


def test_discord_failed_cas_title_leaves_pending_status_armed(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "done")
        assert not _set(h, thread, "Bot", expected_title="stale")
        assert thread.edits == []
        h.poke(thread, after=30)
        assert thread.edits == ["✅ topic"] and h.title(thread) == "topic"


def test_discord_queued_sync_skips_fetch_after_title_settles(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        thread = h.mention("topic")
        h.status(thread, "done")
        h.clock.now += 30
        before_fetches = h.client.fetches
        thread.gate = h.call(make_event())
        assert _set(h, thread, "Short", expected_title="topic")
        assert thread.edit_started.wait(5)
        h.clock.now += 600
        h.wake(thread)
        h.call(set_event(thread.gate))
        wait_until(lambda: thread.edits == ["✅ Short"])
        wait_until(lambda: (v := _view(h, thread)) is not None and not v.has_task)
        assert h.client.fetches == before_fetches + 2
        assert thread.edits == ["✅ Short"]


def test_discord_noop_title_does_not_apply_pending_status_early(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "done")
        assert _set(h, thread, "topic", expected_title="topic")
        h.wait_idle(thread)
        assert thread.edits == []
        h.poke(thread, after=29)
        assert thread.edits == []
        h.poke(thread, after=1)
        assert thread.edits == ["✅ topic"]


def test_discord_title_clears_suppressed_bell_after_permissions_return(
    tmp_path: Path,
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        thread.errors.append(http_error(discord.Forbidden, 403, 50013))
        h.status(thread, None)
        h.poke(thread, after=605)
        assert thread.edits == [f"{BELL}topic"]
        assert _set(h, thread, "Fresh", expected_title="topic")
        wait_until(lambda: thread.edits == [f"{BELL}topic", "Fresh"])


def test_discord_back_to_back_echoes_preserve_full_title(tmp_path: Path) -> None:
    long_title = "a" * 99 + "z"
    with running_title(tmp_path, status_max_renames=5) as h:
        thread = h.thread()
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        h.clock.now += 2
        assert _set(h, thread, "First", expected_title="topic")
        wait_until(lambda: thread.edits[-1] == f"{BELL}First")
        first_echo = thread.name
        h.clock.now += 2
        assert _set(h, thread, long_title, expected_title="First")
        wait_until(lambda: thread.edits[-1] == BELL + "a" * 98)
        second_echo = thread.name
        h.poke(thread, name=first_echo, after=2)
        h.poke(thread, name=second_echo)
        assert h.title(thread) == long_title
        h.status(thread, None)
        h.poke(thread, after=60)
        assert thread.edits[-1] == long_title
