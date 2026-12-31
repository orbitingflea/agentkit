"""The cost of a drain follows open requests, not the number of old bookmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3, thread_page

from agentkit.agent import T3SessionTarget
from agentkit.memory import (
    AgentKitMemoryError,
    OrganizerResult,
    Pool,
    StoreLayout,
    _bookmarks,
    drain_all,
    init_v3_pool,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    iter_bookmarks,
    record_target_trigger,
)
from agentkit.memory._drain import _SWEEP_WINDOW, _drain_transcript
from tests.memory._support import host_config

_THREADS = 3 * _SWEEP_WINDOW
_IDLE_S = 600.0


class _Threads:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.state, self.base = root / "state", root / "t3"
        self.base.mkdir()
        init_v3_pool(root / "synced", Pool.SYNCED)
        self.layout = StoreLayout(synced=root / "synced")
        self.config = host_config(
            self.state,
            synced=root / "synced",
            extractor={"idle_fallback_seconds": _IDLE_S, "max_concurrency": 0},
        )
        self.lengths = {f"thread-{i}": 1 for i in range(_THREADS)}
        self.asked: list[str] = []
        serve_t3(monkeypatch, self._answer)
        self.keys = {name: self.trigger(name, 1.0) for name in self.lengths}
        for name in self.lengths:
            self.extract(name, 1.0 + _IDLE_S)

    def _answer(self, cmd: list[str], **_kw: Any) -> Any:
        name = next(arg for arg in cmd if arg in self.lengths)
        self.asked.append(name)
        after = (
            int(cmd[cmd.index("--after-position") + 1])
            if "--after-position" in cmd
            else -1
        )
        return thread_page(
            name,
            [
                {
                    "position": i,
                    "itemId": f"item-{i}",
                    "kind": "user",
                    "text": f"Message {i}.",
                    "ts": "2026-12-20T04:00:00Z",
                    "status": "completed",
                    "finalized": True,
                }
                for i in range(after + 1, self.lengths[name])
            ],
        )

    def trigger(self, name: str, now: float) -> str:
        target = T3SessionTarget(thread_id=name, base_dir=str(self.base))
        return record_target_trigger(
            self.state, self.layout, target, stop_at=now, now=now
        )

    def extract(self, name: str, now: float) -> None:
        outcome = _drain_transcript(
            self.keys[name],
            state_dir=self.state,
            config=self.config,
            runner_override={"fake": lambda _req: OrganizerResult(reply="[]")},
            now_fn=lambda: now,
        )
        assert outcome.status == "noop"

    def drain(self, now: float) -> list[str]:
        self.asked.clear()
        return drain_all(self.state, spawn=False, now=now)["spawned"]


@pytest.fixture
def threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Threads:
    return _Threads(tmp_path, monkeypatch)


def test_an_idle_drain_asks_about_a_fixed_number_of_threads(threads: _Threads) -> None:
    seen: set[str] = set()
    for tick in range(_THREADS // _SWEEP_WINDOW):
        assert threads.drain(1000.0 + tick) == []
        assert len(threads.asked) == _SWEEP_WINDOW
        seen.update(threads.asked)
    assert seen == set(threads.lengths)


@pytest.mark.parametrize("name", ["thread-0", f"thread-{_THREADS - 1}"])
def test_a_trigger_is_followed_on_every_drain_until_it_is_done(
    threads: _Threads, name: str
) -> None:
    threads.lengths[name] += 1
    threads.trigger(name, 1000.0)
    for now in (1010.0, 1020.0):
        assert threads.drain(now) == []
        assert name in threads.asked
    assert threads.drain(1000.0 + _IDLE_S) == [threads.keys[name]]
    threads.extract(name, 1000.0 + _IDLE_S)
    asked = 0
    for tick in range(_THREADS // _SWEEP_WINDOW):
        assert threads.drain(1700.0 + tick) == []
        asked += threads.asked.count(name)
    assert asked == 1


@pytest.mark.parametrize("triggered", [False, True])
def test_the_sweep_finds_new_text_without_a_marker(
    threads: _Threads, triggered: bool
) -> None:
    name = "thread-0"
    threads.lengths[name] += 1
    if triggered:
        threads.trigger(name, 1000.0)
        bookmark_path(threads.state, threads.keys[name]).with_suffix(
            ".pending"
        ).unlink()
    now = next(
        now
        for now in (1000.0 + tick for tick in range(_THREADS // _SWEEP_WINDOW))
        if threads.drain(now) == [] and name in threads.asked
    )
    assert threads.drain(now + 1.0) == [] and name in threads.asked
    assert threads.drain(now + _IDLE_S) == [threads.keys[name]]


def test_a_damaged_sweep_position_is_replaced(threads: _Threads) -> None:
    (threads.state / "bookmarks" / ".sweep").write_bytes(b"\xff")
    assert threads.drain(1000.0) == []
    assert len(threads.asked) == _SWEEP_WINDOW


@pytest.mark.parametrize("name", [".sweep", "{}.pending"])
def test_progress_files_do_not_follow_links(
    threads: _Threads, tmp_path: Path, name: str
) -> None:
    outside = tmp_path / "outside"
    link = threads.state / "bookmarks" / name.format(threads.keys["thread-0"])
    link.unlink(missing_ok=True)
    link.symlink_to(outside)
    with pytest.raises(AgentKitMemoryError, match="symlink"):
        threads.drain(1000.0)
        threads.trigger("thread-0", 1000.0)
    assert not outside.exists()


def test_sweep_link_to_existing_file_is_rejected_without_reading(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    bdir = state / "bookmarks"
    bdir.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.write_bytes(b"existing")
    outside.chmod(0o000)
    try:
        (bdir / ".sweep").symlink_to(outside)
        with pytest.raises(AgentKitMemoryError, match="symlink"):
            iter_bookmarks(state, sweep=_SWEEP_WINDOW)
    finally:
        outside.chmod(0o600)


def test_waiting_claim_does_not_rewrite_unchanged_bookmark_or_marker(
    threads: _Threads, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "thread-0"
    bm_file = bookmark_path(threads.state, threads.keys[name])
    marker = bm_file.with_suffix(".pending")
    threads.lengths[name] += 1
    threads.trigger(name, 1000.0)

    written: list[Path] = []
    real_write_bytes = _bookmarks.atomic_write_bytes
    real_write_json = _bookmarks.atomic_write_json

    def record_bytes(path: Path, *args: Any, **kwargs: Any) -> None:
        written.append(path)
        real_write_bytes(path, *args, **kwargs)

    def record_json(path: Path, *args: Any, **kwargs: Any) -> None:
        written.append(path)
        real_write_json(path, *args, **kwargs)

    monkeypatch.setattr(_bookmarks, "atomic_write_bytes", record_bytes)
    monkeypatch.setattr(_bookmarks, "atomic_write_json", record_json)

    for now in (1010.0, 1020.0):
        assert threads.drain(now) == []
        assert name in threads.asked
    assert bm_file not in written
    assert marker not in written

    marker.unlink()
    written.clear()
    now = next(
        now
        for now in (1030.0 + tick for tick in range(_THREADS // _SWEEP_WINDOW))
        if threads.drain(now) == [] and name in threads.asked
    )
    assert marker in written
    assert bm_file not in written

    written.clear()
    assert threads.drain(now + 1.0) == []
    assert name in threads.asked
    assert bm_file not in written
    assert marker not in written


def test_a_removed_server_folder_costs_no_t3_call_and_loses_no_request(
    threads: _Threads,
) -> None:
    name = "thread-0"
    threads.lengths[name] += 1
    threads.trigger(name, 1000.0)
    away = threads.base.rename(threads.base.with_name("away"))
    for tick in range(_THREADS // _SWEEP_WINDOW):
        assert threads.drain(1000.0 + _IDLE_S + tick) == []
        assert threads.asked == []
    assert not threads.base.exists()
    away.rename(threads.base)
    assert threads.drain(1100.0 + _IDLE_S) == [threads.keys[name]]
