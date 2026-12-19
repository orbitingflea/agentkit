"""Tests for `Thread.title_auto` restarts, Discord metadata, and watcher edge cases."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import Any

import pytest
from support.chat import wait_until
from support.discord_title_harness import TITLE_PROJECT, running_title

from agentkit.chat import Core, Message, MockRuntime, Router, Thread
from agentkit.chat._store import ThreadStore
from agentkit.chat.autotitle import (
    AutoTitleWatcher,
    KeepTitle,
    NoResult,
    SetTitle,
    count_agent_blocks,
)
from agentkit.chat.testing import RecordingAdapter

P = "proj"


class _Gen:
    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, int, bool]] = []
        self.hook: Callable[[], object] | None = None

    def __call__(self, title: str, msgs: Sequence[Message], initial: bool) -> Any:
        self.calls.append((title, count_agent_blocks(msgs), initial))
        if self.hook is not None:
            self.hook()
        reply = self.replies.pop(0) if self.replies else KeepTitle()
        if isinstance(reply, Exception):
            raise reply
        return SetTitle(reply) if isinstance(reply, str) else reply


def _t(root: Path, key: str, project: str = P) -> Thread:
    thread = ThreadStore(root).find_by_key(project, key)
    assert thread is not None
    return thread


class _Life:
    """One data dir surviving Core and watcher restarts."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.store = ThreadStore(root)
        self.now = 0.0
        self.errors: list[str] = []
        self.adapter = RecordingAdapter(next_thread_key="opened")
        self.gen = _Gen()
        self.core = Core(data_dir=root, adapter=self.adapter)
        self.router = Router(self.core, runtime=MockRuntime(), data_dir=root)
        self.w = self.watcher(self.gen)

    def watcher(self, gen: Any, **kw: Any) -> AutoTitleWatcher:
        kw.setdefault("start", False)
        return AutoTitleWatcher(
            self.core,
            self.root,
            generate=gen,
            clock=lambda: self.now,
            on_error=lambda ctx, exc: self.errors.append(f"{ctx}: {exc}"),
            **kw,
        )

    def restart(self) -> None:
        self.w.close()
        self.router.close()
        self.core.close()
        self.core = Core(data_dir=self.root, adapter=self.adapter)
        self.router = Router(self.core, runtime=MockRuntime(), data_dir=self.root)
        self.w = self.watcher(self.gen)

    def add(self, tid: str, roles: str = "") -> None:
        if self.store.load(P, tid) is None:
            self.store.save(P, Thread(tid, f"k-{tid}", tid, "", "open", 0))
        for r in roles:
            self.store.append_message(P, tid, "user" if r == "U" else "agent", r)

    def title(self, tid: str) -> str:
        thread = self.store.load(P, tid)
        assert thread is not None
        return thread.title

    def reply(self, key: str, n: int = 1) -> None:
        tid = _t(self.root, key).id
        for _ in range(n):
            self.store.append_message(P, tid, "user", "u")
            self.store.append_message(P, tid, "agent", "a")

    def poll(self, advance: float = 0.0, w: AutoTitleWatcher | None = None) -> int:
        self.now += advance
        return (w or self.w).poll_once()

    def close(self) -> None:
        self.w.close()
        self.router.close()
        self.core.close()
        threads_dir = self.root / P / "threads"
        if threads_dir.exists():
            assert {p.suffix for p in threads_dir.iterdir()} <= {".json", ".jsonl"}


@pytest.fixture
def life(tmp_path: Path) -> Generator[_Life]:
    lf = _Life(tmp_path)
    yield lf
    lf.close()


def _auto(life: _Life, tid: str = "t") -> int | None:
    thread = life.store.load(P, tid)
    assert thread is not None
    return thread.title_auto


def test_restart_before_first_milestone(life: _Life) -> None:
    life.gen.replies = [SetTitle("First")]
    life.router.on_message(P, "k", "hi", "starter")
    life.reply("k")
    assert life.poll(10) == 0
    life.restart()
    assert life.poll(10) == 0 and life.poll(25) == 1
    assert life.gen.calls == [("starter", 1, True)]
    assert _t(life.root, "k").title_auto == 1


def test_restart_between_milestones_preserves_progress(life: _Life) -> None:
    life.gen.replies = [SetTitle("First"), SetTitle("Fifth")]
    life.router.on_message(P, "k", "hi", "starter")
    life.reply("k")
    assert life.poll(0) == 0 and life.poll(30) == 1
    assert (_t(life.root, "k").title, _t(life.root, "k").title_auto) == ("First", 1)
    assert life.adapter.title_changes == [(P, "k")]
    life.reply("k", 3)
    life.restart()
    assert life.poll(30) == 0 and life.poll(30) == 0 and len(life.gen.calls) == 1
    life.reply("k")
    assert life.poll() == 0 and life.poll(30) == 1
    assert life.gen.calls[-1] == ("First", 5, False)
    assert (_t(life.root, "k").title, _t(life.root, "k").title_auto) == ("Fifth", 5)


def test_fixed_titles_stay_untouched_across_restarts(life: _Life) -> None:
    life.gen.replies = [SetTitle("A"), SetTitle("B"), SetTitle("C"), SetTitle("D")]
    ThreadStore(life.root).save(P, Thread("legacy", "legacy", "Legacy", "", "open"))
    life.core.open_thread(P, "Opened", "note")
    life.router.on_message(P, "adopted", "hi", "Adopted", title_fixed=True)
    life.router.on_message(P, "renamed", "hi", "Bot")
    life.core.on_rename(P, "renamed", "renamed", "Human")
    for key in ("legacy", "opened", "adopted", "renamed"):
        life.reply(key)
    assert life.poll(30) == 0
    life.restart()
    for key in ("legacy", "opened", "adopted", "renamed"):
        life.reply(key, 4)
    assert life.poll() == 0 and life.poll(30) == 0 and life.gen.calls == []


def test_discord_metadata_update_after_restart_keeps_owner(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.mention("please fix the login page")
        key = str(thread.id)
        assert _t(tmp_path, key, TITLE_PROJECT).title_auto == 0
    with running_title(tmp_path) as h:
        h.client.threads[thread.id] = thread
        h.poke(thread)
        assert _t(tmp_path, key, TITLE_PROJECT).title_auto == 0
        thread.name = "Human rename"
        h.poke(thread)
        wait_until(lambda: _t(tmp_path, key, TITLE_PROJECT).title_auto is None)


def test_generator_error_backs_off_without_burning(life: _Life) -> None:
    gen = _Gen(RuntimeError("a"), NoResult(), SetTitle("Done"))
    w = life.watcher(gen, quiet_seconds=0)
    life.add("t", "UA")
    assert life.poll(0, w) == 0 and life.poll(29, w) == 0 and len(gen.calls) == 1
    assert life.poll(1, w) == 0 and len(gen.calls) == 2
    assert life.poll(59, w) == 0 and len(gen.calls) == 2
    assert life.poll(1, w) == 1
    assert [c[2] for c in gen.calls] == [True] * 3
    assert (life.title("t"), _auto(life)) == ("Done", 1)


@pytest.mark.parametrize("reply", [RuntimeError("boom"), SetTitle("Auto"), NoResult()])
def test_stop_during_generate_records_nothing(life: _Life, reply: object) -> None:
    gen = _Gen(reply)
    w = life.watcher(gen, quiet_seconds=0)
    gen.hook = w.close
    life.add("t", "UA")
    assert life.poll(0, w) == 0
    assert life.errors == [] and _auto(life) == 0
    assert life.title("t") == "t" and life.adapter.title_changes == []


def test_block_read_errors_retry_and_dedupe(
    life: _Life, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen = _Gen(SetTitle("Auto"))
    w = life.watcher(gen, quiet_seconds=0)
    life.add("t", "UA")
    real = Core.thread_log
    fails = [OSError("flaky")]

    def flaky(core: Core, project: str, tid: str) -> Any:
        if fails:
            raise fails.pop()
        return real(core, project, tid)

    monkeypatch.setattr(Core, "thread_log", flaky)
    assert life.poll(0, w) == 0 and len(life.errors) == 1
    assert life.poll(0, w) == 1 and life.title("t") == "Auto"
    life.add("bad", "UA")
    with life.root.joinpath(P, "threads", "bad.jsonl").open("a") as handle:
        handle.write("{\n")
    for _ in range(3):
        life.poll(30, w)
    assert sum("bad" in e for e in life.errors) == 1 and len(gen.calls) == 1


def test_jump_past_first_milestone_is_initial(life: _Life) -> None:
    gen = _Gen(SetTitle("Auto"))
    w = life.watcher(gen, quiet_seconds=0)
    life.add("t", "UA" * 6)
    assert life.poll(0, w) == 1
    assert gen.calls == [("t", 6, True)] and _auto(life) == 5
