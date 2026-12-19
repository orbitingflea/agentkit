"""Tests for `Thread.title_auto` ownership, store round-trips, Core transitions, and C9 races."""

from __future__ import annotations

import json
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat

from agentkit.chat import Core, MockAdapter, MockRuntime, Router, Thread
from agentkit.chat._store import ThreadStore
from agentkit.chat.testing import RecordingAdapter

P = "proj"


def _t(root: Path, key: str, project: str = P) -> Thread:
    thread = ThreadStore(root).find_by_key(project, key)
    assert thread is not None
    return thread


def _raw(root: Path, tid: str = "t") -> dict[str, Any]:
    return json.loads((root / P / "threads" / f"{tid}.json").read_text())


def test_store_round_trip_and_legacy(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    store.save(P, Thread("t", "k", "T", "", "open", title_auto=3))
    assert _raw(tmp_path)["title_auto"] == 3
    assert store.load(P, "t") == Thread("t", "k", "T", "", "open", 3, None, ("T",))
    store.save(P, Thread("t", "k", "T", "", "open"))
    assert set(_raw(tmp_path)) == {"id", "key", "title", "session_id", "status"}
    loaded = store.load(P, "t")
    assert loaded is not None and loaded.title_auto is None
    path = tmp_path / P / "threads" / "t.json"
    base = {"id": "t", "key": "k", "title": "T", "session_id": "", "status": "open"}
    for extra, expect in (
        ({"summary": "s", "title_auto": 2}, 2),
        ({"summary": "s"}, None),
    ):
        path.write_text(json.dumps({**base, **extra}))
        loaded = store.load(P, "t")
        assert loaded is not None and loaded.title_auto == expect
    for bad in (True, -1, 1.5, "1"):
        path.write_text(json.dumps({**base, "title_auto": bad}))
        with pytest.raises(ValueError, match="Malformed"):
            store.load(P, "t")
    # Legacy title_prev migrates into title_shown on load and clears on save.
    path.write_text(
        json.dumps({**base, "title": "New", "title_auto": 1, "title_prev": "Old"})
    )
    loaded = store.load(P, "t")
    assert loaded == Thread("t", "k", "New", "", "open", 1, "Old", ("Old", "New"))
    store.save(P, loaded)
    assert "title_prev" not in _raw(tmp_path)
    assert _raw(tmp_path)["title_shown"] == ["Old", "New"]
    assert store.load(P, "t") == Thread(
        "t", "k", "New", "", "open", 1, None, ("Old", "New")
    )
    store.save(P, Thread("t", "k", "New", "", "open", title_shown=("New",)))
    assert "title_shown" not in _raw(tmp_path)
    for patch in (
        {"title_prev": 123},
        {"title_shown": []},
        {"title_shown": "New"},
        {"title_shown": [123]},
    ):
        path.write_text(json.dumps({**base, **patch}))
        with pytest.raises(ValueError, match="Malformed"):
            store.load(P, "t")
    with pytest.raises(TypeError, match="title_prev"):
        store.save(P, Thread("t", "k", "T", "", "open", title_prev=cast(Any, 123)))
    with pytest.raises(TypeError, match="title_shown"):
        store.save(P, Thread("t", "k", "T", "", "open", title_shown=cast(Any, ["T"])))


@pytest.mark.parametrize("bad", [True, -1, 1.5, "1"])
def test_store_rejects_invalid_title_auto_before_writing(
    tmp_path: Path, bad: Any
) -> None:
    with pytest.raises((TypeError, ValueError)):
        ThreadStore(tmp_path).save(P, Thread("t", "k", "T", "", "open", bad))
    assert not (tmp_path / P).exists()


@pytest.fixture
def adapter() -> RecordingAdapter:
    return RecordingAdapter(next_thread_key="opened")


@pytest.fixture
def core(tmp_path: Path, adapter: RecordingAdapter) -> Generator[Core]:
    with Core(data_dir=tmp_path, adapter=adapter) as c:
        yield c


@pytest.fixture
def router(core: Core, tmp_path: Path) -> Generator[Router]:
    with Router(core, runtime=MockRuntime(), data_dir=tmp_path) as r:
        yield r


def test_core_creation_ownership(core: Core, router: Router, tmp_path: Path) -> None:
    router.on_message(P, "bot", "hi", "Bot")
    router.on_message(P, "human", "hi", "Human", title_fixed=True)
    core.receive(P, "core-bot", "hi", "Bot")
    core.receive(P, "core-human", "hi", "Human", title_fixed=True)
    with pytest.raises(TypeError):
        router.on_message(P, "x", "hi", title_fixed=cast(Any, "yes"))
    with pytest.raises(TypeError):
        core.receive(P, "x", "hi", title_fixed=cast(Any, "yes"))
    assert ThreadStore(tmp_path).find_by_key(P, "x") is None
    router.on_message(P, "bot", "again", title_fixed=True)
    router.on_message(P, "human", "again")
    core.receive(P, "core-bot", "again", title_fixed=True)
    core.receive(P, "core-human", "again")
    core.open_thread(P, "Opened", "note")
    router.bind_thread(P, "named", "s-1", title="Named")
    router.bind_thread(P, "plain", "s-2")
    owners = {
        k: _t(tmp_path, k).title_auto
        for k in ("bot", "human", "core-bot", "core-human", "opened")
    }
    assert owners == {
        "bot": 0,
        "human": None,
        "core-bot": 0,
        "core-human": None,
        "opened": None,
    }
    assert (_t(tmp_path, "named").title_auto, _t(tmp_path, "plain").title_auto) == (
        None,
        0,
    )
    store = ThreadStore(tmp_path)
    store.save(P, Thread("r1", "rebind", "rebind", "", "open", 0))
    store.save(P, Thread("r2", "rebind2", "rebind2", "", "open", 0))
    router.bind_thread(P, "rebind", "s-3", title="rebind")
    assert _t(tmp_path, "rebind").title_auto == 0
    router.bind_thread(P, "rebind2", "s-4", title="Other")
    assert _t(tmp_path, "rebind2").title_auto is None


def test_on_rename_only_locks_on_title_change(core: Core, tmp_path: Path) -> None:
    core.receive(P, "k", "hi", "Title")
    core.on_rename(P, "k", "k2")
    core.on_rename(P, "k2", "k2", "Title")
    assert _t(tmp_path, "k2").title_auto == 0
    core.on_rename(P, "k2", "k2", "Human")
    thread = _t(tmp_path, "k2")
    assert (thread.title, thread.title_auto) == ("Human", None)


def test_set_title_manual_locks_and_pokes_adapter(
    core: Core, adapter: RecordingAdapter, tmp_path: Path
) -> None:
    core.receive(P, "k", "hi", "Same")
    tid = _t(tmp_path, "k").id
    assert core.set_title(tid, "Same") is True
    assert adapter.title_changes == [(P, "k")]
    assert _t(tmp_path, "k").title_auto is None
    assert core.set_title(tid, "Auto", auto_stage=1) is False
    assert len(adapter.title_changes) == 1


def test_set_title_auto_stage_and_keep(
    core: Core, adapter: RecordingAdapter, tmp_path: Path
) -> None:
    core.receive(P, "k", "hi", "  Raw  title ")
    tid = _t(tmp_path, "k").id
    for bad, err in ((True, TypeError), ("1", TypeError), (0, ValueError)):
        with pytest.raises(err):
            core.set_title(tid, "x", auto_stage=cast(Any, bad))
    with pytest.raises(TypeError):
        core.set_title(tid, None)
    with pytest.raises(TypeError):
        core.set_title(tid, None, auto_stage=1)
    with pytest.raises(TypeError):
        core.set_title(tid, "x", keep=cast(Any, 1))
    with pytest.raises(ValueError, match="keep=True"):
        core.set_title(tid, "x", auto_stage=1, keep=True)
    assert core.set_title(tid, None, auto_stage=1, keep=True) is True
    thread = _t(tmp_path, "k")
    assert (thread.title, thread.title_auto) == ("  Raw  title ", 1)
    assert adapter.title_changes == [(P, "k")]
    assert core.set_title(tid, None, auto_stage=1, keep=True) is False
    assert core.set_title(tid, "New", auto_stage=5) is True
    assert adapter.title_changes == [(P, "k"), (P, "k")]
    thread = _t(tmp_path, "k")
    assert (thread.title, thread.title_auto) == ("New", 5)
    core.receive(P, "k2", "hi", "Old")
    tid2 = _t(tmp_path, "k2").id
    core.on_close(P, "k2")
    assert core.set_title(tid2, "New", auto_stage=1) is False
    assert len(adapter.title_changes) == 2


def test_set_title_without_adapter_hook(tmp_path: Path) -> None:
    with chat(tmp_path, MockAdapter(), MockRuntime()) as (c, r):
        r.on_message(P, "k", "hi", "Old")
        tid = _t(tmp_path, "k").id
        assert c.set_title(tid, "Auto", auto_stage=1) is True
        assert _t(tmp_path, "k").title_auto == 1
        assert c.set_title(tid, "Auto") is True
        assert _t(tmp_path, "k").title_auto is None


def test_c9_set_title_races_on_rename_1000_rounds(tmp_path: Path) -> None:
    with Core(data_dir=tmp_path, adapter=RecordingAdapter()) as core:
        store = ThreadStore(tmp_path)

        def run_auto(barrier: threading.Barrier, tid: str) -> None:
            barrier.wait()
            core.set_title(tid, "Auto", expected_title="Old", auto_stage=1)

        def run_human(barrier: threading.Barrier, key: str) -> None:
            barrier.wait()
            core.on_rename(P, key, key, "Human")

        for i in range(1000):
            key = f"k-{i}"
            thread, _, _, _ = core.receive(P, key, "hi", "Old")
            barrier = threading.Barrier(2)
            t1 = threading.Thread(target=run_auto, args=(barrier, thread.id))
            t2 = threading.Thread(target=run_human, args=(barrier, key))
            t1.start()
            t2.start()
            t1.join(5)
            t2.join(5)
            final = store.load(P, thread.id)
            assert (
                final is not None
                and final.title == "Human"
                and final.title_auto is None
            )
            assert (
                core.set_title(thread.id, "Auto5", expected_title="Old", auto_stage=5)
                is False
            )
            assert (
                core.set_title(thread.id, "Auto5", expected_title="Human", auto_stage=5)
                is False
            )


def test_core_title_shown_lifecycle_and_ensure_thread_notification(
    core: Core, adapter: RecordingAdapter, tmp_path: Path
) -> None:
    core.receive(P, "k", "hi", "Starter")
    tid = _t(tmp_path, "k").id
    assert _t(tmp_path, "k").title_shown == ("Starter",)
    assert core.set_title(tid, "A", auto_stage=1) is True
    assert core.set_title(tid, "B", auto_stage=5) is True
    assert _t(tmp_path, "k").title_shown == ("Starter",)
    before = len(adapter.title_changes)
    core.ensure_thread(P, "k", title="C", update_title=True)
    assert len(adapter.title_changes) == before + 1
    assert (_t(tmp_path, "k").title, _t(tmp_path, "k").title_shown) == (
        "C",
        ("Starter",),
    )
    assert core.record_title_shown(P, "k", "C") is True
    assert _t(tmp_path, "k").title_shown == ("Starter", "C")
    assert core.record_title_shown(P, "k", "Starter") is False
    assert _t(tmp_path, "k").title_shown == ("C", "Starter")
    core.unrecord_title_shown(P, "k", "Starter")
    assert _t(tmp_path, "k").title_shown == ("C",)
    core.unrecord_title_shown(P, "k", "C")
    assert _t(tmp_path, "k").title_shown == ("C",)
    assert core.record_title_shown(P, "k", "D") is True
    core.confirm_title_shown(P, "k", "D")
    assert _t(tmp_path, "k").title_shown == ("D",)
    core.receive(P, "k2", "hi", "Same")
    assert _t(tmp_path, "k2").title_auto == 0
    assert core.on_rename(
        P, "k2", "k2", "Same", adopt_title=True, keep_shown=("Clobber",)
    )
    t2 = _t(tmp_path, "k2")
    assert (t2.title, t2.title_auto, t2.title_shown) == (
        "Same",
        None,
        ("Clobber", "Same"),
    )
