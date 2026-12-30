"""Tests for the active-root index, its reader, and sweeps that visit only active roots."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import _cli, _config, _root
from agentkit.helper._active import ActiveRoots
from agentkit.helper._root import Root
from agentkit.helper.talks import recent_resume_ids

WINDOW_S = 7200.0


def _talk(resume_id: str, at: Any) -> dict[str, Any]:
    return {"fingerprint": "f", "resume_id": resume_id, "turns": 1, "at": at}


@pytest.fixture
def saved(tree: Any, clock: Any) -> Any:
    def save(sid: str, state: dict[str, Any], *, age: float = 0.0) -> Path:
        """Write state as a release without the index does."""
        root = tree.root_for(sid, "light")
        (root / "queue").mkdir(parents=True, exist_ok=True)
        tree.write_state(root, state)
        at = clock.now - age
        os.utime(root / "state.json", (at, at))
        return root

    return save


@pytest.fixture
def visited(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    seen: list[Path] = []
    real = _root._inspect_path

    def record(path: Path | str, *args: Any) -> Any:
        seen.append(Path(path))
        return real(path, *args)

    monkeypatch.setattr(_root, "_inspect_path", record)
    return seen


def test_prune_archives_root_with_legacy_lock(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    root = saved("legacy", {}, age=_config.IDLE_STATE_PRUNE_S + 10.0)
    (root / ".lock").touch()
    unknown = saved("unknown", {}, age=_config.IDLE_STATE_PRUNE_S + 10.0)
    (unknown / "notes").touch()

    assert _cli.sweep(tree.state_root) == []
    assert not root.parent.exists()
    assert list((tree.state_root / "archive").rglob("state.json"))
    assert (unknown / "notes").exists()


def test_sweep_visits_only_active_roots_between_full_passes(
    tree: Any, clock: Any, saved: Any, spawner: Any, visited: list[Path]
) -> None:
    idle = [saved(f"idle-{i}", {}, age=_config.ACTIVE_S + 60.0) for i in range(5)]
    recent = saved("recent", {}, age=60.0)
    assert _cli.sweep(tree.state_root) == []
    assert set(visited) == {*idle, recent}

    visited.clear()
    clock.advance(60)
    tree.enqueue("idle-3", "light", tree.event())
    assert _cli.sweep(tree.state_root) == [idle[3]]
    assert set(visited) == {idle[3], recent}

    visited.clear()
    clock.advance(_config.FULL_SWEEP_S)
    _cli.sweep(tree.state_root)
    assert set(visited) == {*idle, recent}


def test_full_pass_finds_event_missing_from_index(
    tree: Any, clock: Any, spawner: Any
) -> None:
    _cli.sweep(tree.state_root)
    tree.enqueue("lost", "light", tree.event())
    root = tree.root_for("lost", "light")
    ActiveRoots(tree.state_root).discard(root)
    assert _cli.sweep(tree.state_root) == []
    clock.advance(_config.FULL_SWEEP_S + 1)
    assert _cli.sweep(tree.state_root) == [root]


def test_sweep_retires_idle_and_missing_roots(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    index = ActiveRoots(tree.state_root)
    root = saved("s", {})
    gone = tree.root_for("gone", "light")
    _cli.sweep(tree.state_root)
    index.add(gone)
    assert set(index.roots()) == {root, gone}
    clock.advance(60)
    _cli.sweep(tree.state_root)
    assert index.roots() == [root]
    clock.advance(_config.ACTIVE_S)
    _cli.sweep(tree.state_root)
    clock.advance(60)
    _cli.sweep(tree.state_root)
    assert index.roots() == []


def test_retire_keeps_root_of_running_worker(tree: Any, clock: Any, saved: Any) -> None:
    index = ActiveRoots(tree.state_root)
    root = saved("s", {}, age=_config.ACTIVE_S + 60.0)
    index.add(root)
    with Root(root).lock() as got:
        assert got
        Root(root).retire(clock.now)
    assert index.roots() == [root]


def test_retire_keeps_event_queued_before_discard(
    tree: Any, clock: Any, saved: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = ActiveRoots(tree.state_root)
    root = saved("s", {}, age=_config.ACTIVE_S + 60.0)
    index.add(root)
    real = ActiveRoots.discard

    def queue_then_discard(self: ActiveRoots, path: Path) -> None:
        tree.enqueue("s", "light", tree.event())
        real(self, path)

    monkeypatch.setattr(ActiveRoots, "discard", queue_then_discard)
    Root(root).retire(clock.now)
    assert index.roots() == [root]


def test_save_indexes_root_before_state_is_visible(
    tree: Any, clock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tree.root_for("s", "light")
    root.mkdir(parents=True)
    order: list[bool] = []
    real = _root.atomic_write_json

    def write(path: Path, payload: Any) -> None:
        order.append(root in ActiveRoots(tree.state_root).roots())
        real(path, payload)

    monkeypatch.setattr(_root, "atomic_write_json", write)
    r = Root(root)
    r.save(r.load())
    assert order == [True]


def test_reader_matches_full_scan_and_skips_idle_roots(
    tree: Any, clock: Any, saved: Any, spawner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = clock.now
    saved("old", {"talk": _talk("old", now - 9000)}, age=9000)
    saved("new", {"talk": _talk("new", now - 60)}, age=60)
    saved("part", {"partial_turn": {"talk": _talk("part", now - 60)}}, age=60)
    saved("resaved", {"talk": _talk("resaved", now - 9000)}, age=60)
    saved("undated", {"talk": _talk("undated", None)}, age=60)
    saved("list", {}, age=60).joinpath("state.json").write_text("[]")
    tree.enqueue("queued", "light", tree.event())
    expected = {"new", "part", "undated"}
    assert recent_resume_ids(now - WINDOW_S, state_root=tree.state_root) == expected

    _cli.sweep(tree.state_root)
    monkeypatch.setattr("agentkit.helper.talks.subdirs", None)
    assert recent_resume_ids(now - WINDOW_S, state_root=tree.state_root) == expected


def test_reader_scans_all_roots_when_index_cannot_answer(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    _cli.sweep(tree.state_root)
    now = clock.now
    saved("unindexed", {"talk": _talk("a", now)})
    saved("older", {"talk": _talk("b", now - 30000)}, age=30000)

    def read(since: float) -> set[str]:
        return recent_resume_ids(since, state_root=tree.state_root)

    assert read(now - 40000) == {"a", "b"}
    clock.advance(2 * _config.FULL_SWEEP_S + 1)
    assert read(clock.now - 10000) == {"a"}


@pytest.mark.parametrize("indexed", [False, True])
def test_reader_raises_on_unreadable_state(
    tree: Any, clock: Any, saved: Any, spawner: Any, indexed: bool
) -> None:
    root = saved("bad", {})
    (root / "state.json").write_text("{", "utf-8")
    os.utime(root / "state.json", (clock.now, clock.now))
    if indexed:
        _cli.sweep(tree.state_root)
    with pytest.raises(ValueError):
        recent_resume_ids(clock.now - WINDOW_S, state_root=tree.state_root)


def test_unlisted_session_leaves_index_incomplete(
    tree: Any, clock: Any, saved: Any, spawner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = saved("s", {}).parent
    real = _cli.subdirs

    def fail(parent: Path | str, *args: Any) -> list[str]:
        if Path(parent) == session:
            raise PermissionError(parent)
        return real(parent, *args)

    monkeypatch.setattr(_cli, "subdirs", fail)
    _cli.sweep(tree.state_root)
    assert not ActiveRoots(tree.state_root).is_complete(clock.now, _config.FULL_SWEEP_S)


def test_index_is_invisible_to_a_scan_of_session_folders(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    saved("s", {"talk": _talk("a", clock.now)})
    _cli.sweep(tree.state_root)
    index = tree.state_root / "active"
    assert index.is_dir()
    assert not [p for p in index.iterdir() if p.is_dir()]
    state = json.loads((tree.root_for("s", "light") / "state.json").read_text("utf-8"))
    assert state == {"talk": _talk("a", clock.now)}


def test_sweep_and_reader_visit_every_folder_when_index_is_unusable(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    root = saved("s", {"talk": _talk("a", clock.now)})
    (root / "queue" / "1.json").write_text("{}", "utf-8")
    (tree.state_root / "active").write_text("not a folder", "utf-8")
    assert _cli.sweep(tree.state_root) == [root]
    assert recent_resume_ids(clock.now - WINDOW_S, state_root=tree.state_root) == {"a"}


def test_sweep_and_reader_skip_a_linked_session(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    session = saved("s", {"talk": _talk("a", clock.now)}).parent
    _cli.sweep(tree.state_root)
    outside = tree.tmp / "outside"
    session.rename(outside)
    session.symlink_to(outside)
    (outside / "light" / "queue" / "1.json").write_text("{}", "utf-8")
    before = sorted(outside.rglob("*"))

    assert recent_resume_ids(clock.now - WINDOW_S, state_root=tree.state_root) == set()
    assert _cli.sweep(tree.state_root) == []
    assert sorted(outside.rglob("*")) == before


def test_sweep_ignores_an_index_entry_that_names_an_outside_folder(
    tree: Any, clock: Any, spawner: Any
) -> None:
    _cli.sweep(tree.state_root)
    victim = tree.state_root.parent / "victim"
    (victim / "queue").mkdir(parents=True)
    (victim / "queue" / "1.json").write_text("{}", "utf-8")
    (tree.state_root / "active" / "..:victim").touch()
    assert _cli.sweep(tree.state_root) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_unreadable_session_stays_indexed_and_fails_the_reader(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    session = saved("s", {"talk": _talk("a", clock.now)}).parent
    _cli.sweep(tree.state_root)

    def read() -> set[str]:
        return recent_resume_ids(clock.now - WINDOW_S, state_root=tree.state_root)

    session.chmod(0)
    try:
        clock.advance(60)
        _cli.sweep(tree.state_root)
        with pytest.raises(PermissionError):
            read()
    finally:
        session.chmod(0o700)
    assert read() == {"a"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_sweep_and_reader_visit_every_folder_when_index_cannot_be_listed(
    tree: Any, clock: Any, saved: Any, spawner: Any
) -> None:
    root = saved("s", {"talk": _talk("a", clock.now)})
    _cli.sweep(tree.state_root)
    (root / "queue" / "1.json").write_text("{}", "utf-8")
    index = tree.state_root / "active"
    index.chmod(0o300)
    try:
        assert _cli.sweep(tree.state_root) == [root]
        assert recent_resume_ids(
            clock.now - WINDOW_S, state_root=tree.state_root
        ) == {"a"}
    finally:
        index.chmod(0o700)


def test_longest_folder_names_can_be_saved_and_indexed(
    tree: Any, clock: Any, spawner: Any
) -> None:
    root = tree.root_for("s" * 127, "h" * 255)
    root.mkdir(parents=True)
    _cli.sweep(tree.state_root)
    Root(root).save({**Root(root).load(), "talk": _talk("a", clock.now)})
    assert recent_resume_ids(clock.now - WINDOW_S, state_root=tree.state_root) == {"a"}


@pytest.mark.parametrize("name", [".lock", "worker.log", "state.json"])
def test_prune_keeps_a_root_with_an_unknown_folder(
    tree: Any, clock: Any, spawner: Any, name: str
) -> None:
    root = tree.root_for("s", "light")
    (root / name).mkdir(parents=True)
    (root / name / "data").write_text("keep", "utf-8")
    old = clock.now - _config.IDLE_STATE_PRUNE_S - 10.0
    for path in (root / name, root):
        os.utime(path, (old, old))
    _cli.sweep(tree.state_root)
    assert (root / name / "data").read_text("utf-8") == "keep"
