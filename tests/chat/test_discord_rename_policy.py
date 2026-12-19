"""Tests for Discord rename planning policy, title holds, and C4/J2 hold retention."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from support.discord_title_harness import (
    BELL,
    TITLE_PROJECT,
    FakeThread,
    TitleHarness,
    running_title,
    wait_until,
)

from agentkit.chat._app_config import parse_autotitle
from agentkit.chat._discord_names import DiscordCodec
from agentkit.chat._names_model import EntryState, Limits, plan
from agentkit.chat._store import ThreadStore
from agentkit.chat.autotitle import (
    AutoTitleWatcher,
    KeepTitle,
    NoResult,
    SetTitle,
    TitleOutcome,
)
from agentkit.chat.discord import DiscordAdapter

LIM = Limits(delay=30.0, unblock_delay=60.0, window=600.0, cap=2)
CODEC = DiscordCodec()
NOW = 1000.0


@pytest.mark.parametrize(
    ("state_kw", "base", "hold_until", "target", "due", "reason", "cls"),
    [
        ({}, None, -math.inf, None, math.inf, "unmanaged", ""),
        (
            {"badge": "⏩ ", "badge_since": NOW},
            None,
            -math.inf,
            None,
            NOW,
            "read",
            "",
        ),
        (
            {"wire": "⏩ a", "badge": "⏩ ", "badge_since": NOW},
            "a",
            -math.inf,
            None,
            math.inf,
            "converged",
            "",
        ),
        (
            {"wire": "a", "badge": "⏩ ", "badge_since": NOW},
            "a",
            -math.inf,
            "⏩ a",
            NOW + 30,
            "still",
            "cosmetic",
        ),
        (
            {"wire": f"{BELL}a", "badge": "⏩ ", "badge_since": NOW},
            "a",
            -math.inf,
            "⏩ a",
            NOW + 60,
            "still",
            "bell_off",
        ),
        (
            {"wire": "\U0001f514\ufe0f a", "badge": "", "badge_since": NOW},
            "a",
            -math.inf,
            "a",
            NOW + 60,
            "still",
            "bell_off",
        ),
        (
            {"wire": "⏩ a", "badge": BELL, "badge_since": NOW},
            "a",
            -math.inf,
            f"{BELL}a",
            NOW + 30,
            "still",
            "bell_on",
        ),
        (
            {"wire": f"{BELL}a", "badge": "", "badge_since": NOW},
            "a",
            NOW + 600,
            "a",
            NOW + 600,
            "hold",
            "bell_off",
        ),
        (
            {"wire": "a", "badge": BELL, "badge_since": NOW},
            "a",
            NOW + 600,
            f"{BELL}a",
            NOW + 600,
            "hold",
            "bell_on",
        ),
        (
            {"wire": "✅ " + "x" * 98, "badge": "⏩ ", "badge_since": NOW},
            "x" * 100,
            -math.inf,
            "⏩ " + "x" * 98,
            NOW + 30,
            "still",
            "cosmetic",
        ),
        (
            {"wire": "Bot"},
            "Human",
            NOW + 600,
            "Human",
            NOW,
            "settle",
            "title",
        ),
        (
            {
                "wire": f"{BELL}a",
                "slots": [NOW - 10],
                "badge": "⏩ ",
                "badge_since": NOW - 60,
            },
            "a",
            -math.inf,
            "⏩ a",
            NOW + 590,
            "budget",
            "bell_off",
        ),
        (
            {
                "wire": "⏩ a",
                "slots": [NOW - 10],
                "badge": BELL,
                "badge_since": NOW - 30,
            },
            "a",
            -math.inf,
            f"{BELL}a",
            NOW,
            "still",
            "bell_on",
        ),
        (
            {"wire": "a", "retry_at": NOW + 50, "badge": "⏩ ", "badge_since": NOW},
            "a",
            -math.inf,
            "⏩ a",
            NOW + 50,
            "retry",
            "cosmetic",
        ),
        (
            {
                "wire": "a",
                "slots": [NOW - 10, NOW - 5],
                "badge": BELL,
                "badge_since": NOW - 30,
            },
            "a",
            -math.inf,
            f"{BELL}a",
            NOW + 590,
            "budget",
            "bell_on",
        ),
        (
            {"wire": "a", "park": "forbidden", "badge": "⏩ "},
            "a",
            -math.inf,
            None,
            math.inf,
            "forbidden",
            "",
        ),
        ({"wire": f"{BELL}a"}, f"{BELL}a", -math.inf, None, math.inf, "converged", ""),
    ],
)
def test_plan_table(
    state_kw: dict[str, Any],
    base: str | None,
    hold_until: float,
    target: str | None,
    due: float,
    reason: str,
    cls: str,
) -> None:
    p = plan(EntryState(**state_kw), base, hold_until, NOW, LIM, CODEC)
    assert (p.target, p.due, p.reason, p.cls) == (target, due, reason, cls)


def test_managed_unknown_wire_with_base_reads_immediately() -> None:
    p = plan(
        EntryState(badge="⏩ ", badge_since=NOW),
        "Human",
        -math.inf,
        NOW,
        LIM,
        CODEC,
    )
    assert (p.due, p.reason) == (NOW, "read")


def _rename(
    h: TitleHarness, tmp_path: Path, thread: FakeThread, title: str, **kw: Any
) -> bool:
    found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return h.core.set_title(found.id, title, **kw)


def _watcher(
    h: TitleHarness, tmp_path: Path, gen: Any, *, clock: Any | None = None
) -> AutoTitleWatcher:
    return AutoTitleWatcher(
        h.core,
        tmp_path,
        generate=gen,
        quiet_seconds=0,
        start=False,
        project_filter=h.adapter.owns_project,
        clock=clock or h.clock,
    )


def _reply(tmp_path: Path, thread: FakeThread) -> None:
    store = ThreadStore(tmp_path)
    found = store.find_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    store.append_message(TITLE_PROJECT, found.id, "agent", "done")


def test_hold_coalesces_first_title_with_status(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        thread = h.mention("please fix the login page")
        h.status(thread, "in_progress")
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        h.poke(thread, after=60)
        assert thread.edits == []
        assert _rename(h, tmp_path, thread, "Fix login", expected_title=thread.name)
        wait_until(lambda: thread.edits == [f"{BELL}Fix login"])
        assert h.title(thread) == "Fix login"
        h.status(thread, "done")
        h.poke(thread, after=605)
        assert thread.edits[-1] == "✅ Fix login"


def test_hold_expires_then_late_title_still_applies(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        thread = h.mention("starter")
        h.status(thread, "done")
        h.poke(thread, after=599)
        assert thread.edits == []
        h.poke(thread, after=1)
        assert thread.edits == ["✅ starter"]
        assert _rename(h, tmp_path, thread, "Late", expected_title="starter")
        wait_until(lambda: thread.edits == ["✅ starter", "✅ Late"])


def test_c4_keep_title_ends_hold_and_applies_settled_badge(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        watcher = _watcher(h, tmp_path, lambda _t, _m, _i: KeepTitle())
        thread = h.mention("starter")
        h.status(thread, "in_progress")
        h.poke(thread, after=60)
        assert thread.edits == []
        _reply(tmp_path, thread)
        watcher.poll_once()
        wait_until(lambda: thread.edits == ["⏩ starter"])
        found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(thread.id))
        assert found is not None and found.title_auto == 1
        watcher.close()


@pytest.mark.parametrize("failure", ["empty", "error", "read"])
def test_c4_j2_no_result_and_errors_never_end_hold_until_success_or_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    attempt = [0]

    def generate(title: str, msgs: Any, initial: bool) -> TitleOutcome:
        attempt[0] += 1
        if failure != "read" and attempt[0] == 1:
            if failure == "error":
                raise RuntimeError("model down")
            return NoResult()
        return SetTitle("Clean title")

    with running_title(tmp_path, title_hold=600.0) as h:
        watcher = _watcher(h, tmp_path, generate)
        thread = h.mention("ugly starter")
        h.status(thread, "blocked")
        h.poke(thread, after=60)
        assert thread.edits == []
        if failure == "read":
            core_cls = type(h.core)
            real = core_cls.thread_log
            reads: list[int] = []

            def flaky(core: Any, *args: Any, **kwargs: Any) -> Any:
                reads.append(1)
                if len(reads) == 2:
                    raise OSError("disk")
                return real(core, *args, **kwargs)

            monkeypatch.setattr(core_cls, "thread_log", flaky)
        _reply(tmp_path, thread)
        watcher.poll_once()
        h.poke(thread, after=25)
        assert thread.edits == []
        h.clock.now += 35
        assert watcher.poll_once() == 1
        wait_until(lambda: thread.edits == [f"{BELL}Clean title"])
        assert h.title(thread) == "Clean title"
        watcher.close()


def test_c4_j2_persistent_no_result_waits_for_hold_deadline(tmp_path: Path) -> None:
    with running_title(tmp_path, title_hold=600.0) as h:
        watcher = _watcher(h, tmp_path, lambda _t, _m, _i: NoResult())
        thread = h.mention("ugly starter")
        h.status(thread, "blocked")
        _reply(tmp_path, thread)
        watcher.poll_once()
        h.poke(thread, after=599)
        assert thread.edits == []
        h.poke(thread, after=1)
        assert thread.edits == [f"{BELL}ugly starter"]
        watcher.close()


def test_human_thread_keeps_title_and_gets_status(tmp_path: Path) -> None:
    calls: list[str] = []

    def generate(title: str, msgs: Any, initial: bool) -> TitleOutcome:
        calls.append(title)
        return SetTitle("Auto")

    with running_title(tmp_path, title_hold=600.0) as h:
        watcher = _watcher(h, tmp_path, generate)
        thread = FakeThread("Human title")
        h.client.threads[thread.id] = thread
        h.message(thread, "please help")
        adopted = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(thread.id))
        assert adopted is not None and adopted.title_auto is None
        _reply(tmp_path, thread)
        assert watcher.poll_once() == 0 and calls == []
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        h.status(thread, "done")
        h.poke(thread, after=605)
        assert thread.edits == [f"{BELL}Human title", "✅ Human title"]
        assert h.title(thread) == "Human title"
        watcher.close()


def test_title_hold_validation() -> None:
    with pytest.raises(ValueError, match="title_hold"):
        DiscordAdapter(token="t", guild_ids=[1], title_hold=-1)
    with pytest.raises(ValueError, match="title_hold"):
        parse_autotitle(
            {"command": ["x"], "title_hold": math.inf}, allow_title_hold=True
        )
    assert parse_autotitle(
        {"command": ["x"], "title_hold": 0}, allow_title_hold=True
    ) == {
        "command": ["x"],
        "title_hold": 0,
    }
