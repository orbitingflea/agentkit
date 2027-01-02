"""Tests for `RouterStore` and for what a restart keeps."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path

import pytest
from support.chat import RecordingAdapter, chat, is_msg_id, wait_until

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    PostConflict,
    Router,
    SessionInvalidError,
    Thread,
)
from agentkit.chat._router_store import RouterStore, Row
from agentkit.chat._store import ThreadStore


def test_router_store_v2_round_trip_and_malformed_rejection(tmp_path: Path) -> None:
    store = RouterStore(tmp_path)
    assert store.load_v2() == ((), 1)
    rows = (
        Row("t1", "s1", 2, False, "orig-s1", 4),
        Row("t2", None, -1, True, "", 0),
    )
    store.save(rows, 5)
    assert store.load_v2() == (rows, 5)
    raw = json.loads((tmp_path / "router" / "subscriptions.json").read_text())
    assert raw == {
        "version": 2,
        "next_sub_gen": 5,
        "rows": [
            {
                "thread_id": "t1",
                "session_id": "s1",
                "cur": 2,
                "fresh": False,
                "as_id": "orig-s1",
                "sub_gen": 4,
            },
            {
                "thread_id": "t2",
                "session_id": None,
                "cur": -1,
                "fresh": True,
                "as_id": "",
                "sub_gen": 0,
            },
        ],
    }

    path = tmp_path / "router" / "subscriptions.json"
    raw["rows"][0]["replay_until"] = 7
    path.write_text(json.dumps(raw), encoding="utf-8")
    replaced = (Row("t1", "s1", 2, False, "orig-s1", 4, 7), rows[1])
    assert store.load_v2() == (replaced, 5)
    store.save(replaced, 5)
    assert json.loads(path.read_text(encoding="utf-8")) == raw

    for payload in (
        [],
        {"version": 9, "rows": [], "next_sub_gen": 1},
        {"version": 2.0, "rows": [], "next_sub_gen": 1},
        {"version": 2, "next_sub_gen": 0, "rows": []},
        {"version": 2, "next_sub_gen": 1, "rows": [{"thread_id": "t"}]},
        {
            "version": 2,
            "next_sub_gen": 1,
            "rows": [
                {
                    "thread_id": "t",
                    "session_id": "s",
                    "cur": 0,
                    "fresh": False,
                    "as_id": "s",
                    "sub_gen": 0,
                }
            ],
        },
        {"version": 1, "subscriptions": [{"thread_id": "t"}]},
    ):
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Malformed"):
            store.load(True)


def test_a_first_start_sends_no_old_messages(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "A"))
    store.append_message("p1", "t1", "user", "old")
    runtime = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime) as (_, router):
        router.wake("t1", sync=True)
        assert router.subscribers_of("t1") == []
    assert runtime.calls == []


def test_a_start_keeps_the_rows_of_hidden_projects(tmp_path: Path) -> None:
    ThreadStore(tmp_path).save("p2", Thread("t2", "k2", "B"))
    RouterStore(tmp_path).save((Row("t2", "s2", -1, False, "s2", 1),), 2)
    adapter = RecordingAdapter(hidden_projects={"p2"})
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        hidden = router.session("s2")
        assert hidden is not None
        assert "k2" not in hidden.list_threads(all_channels=True)
        with pytest.raises(ValueError):
            hidden.read(target_key="k2")
        hidden.notify("note")
        assert adapter.notices == []
    runtime = MockRuntime()
    with chat(tmp_path, RecordingAdapter(), runtime) as (core, router):
        router.on_message("p2", "k2", "again")
        last = core.list_messages("p2", "k2")[-1].id
    assert runtime.started == []
    assert [call[:2] for call in runtime.calls] == [("s2", f"[{last}] again")]


def test_restart_recovery_repairs_b0_crash_and_delivers_pending_unread(
    tmp_path: Path,
) -> None:
    # Initialize v2 store, then simulate a post-v2 crash where Core persisted a
    # thread + user message before Router wrote a row, plus an already-done thread.
    with chat(tmp_path, MockAdapter(), MockRuntime()):
        pass
    tstore = ThreadStore(tmp_path)
    tstore.save("p1", Thread("t_crash", "k_crash", "Crash", status="open"))
    m_crash = tstore.append_message("p1", "t_crash", "user", "survived crash")
    tstore.save("p1", Thread("t_done_0", "k_done_0", "Done0", status="done"))
    tstore.append_message("p1", "t_done_0", "user", "already done")

    runtime = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime) as (_, router):
        wait_until(lambda: len(runtime.calls) == 1)
        assert runtime.calls[0][:2] == ("sess-1", f"[{m_crash.id}] survived crash")
        assert [s.thread_id for s in router.subscriptions_for("sess-1")] == ["t_crash"]


def test_concurrent_router_stores_serialize_saves(tmp_path: Path) -> None:
    stores = [RouterStore(tmp_path) for _ in range(4)]

    def work(index: int) -> None:
        for n in range(15):
            stores[index].save(
                (Row(f"t{index}", f"s{index}", n, False, f"s{index}", 1),), 2
            )

    workers = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)
    rows, gen = stores[0].load_v2()
    assert len(rows) == 1 and gen == 2


def test_restart_with_v2_subscriptions_tolerates_unreadable_log(tmp_path: Path) -> None:
    ThreadStore(tmp_path).save("p1", Thread("t1", "k1", "A"))
    RouterStore(tmp_path).save((Row("t1", "s1", -1, False, "s1", 1),), 2)
    (tmp_path / "p1" / "threads" / "t1.jsonl").write_text("not json\n")
    with (
        Core(data_dir=tmp_path, adapter=MockAdapter()) as core,
        Router(core, runtime=MockRuntime(), data_dir=tmp_path) as router,
    ):
        (sub,) = router.subscriptions_for("s1")
        assert (sub.thread_id, sub.session_id, sub.cursor_msg_id) == (
            "t1",
            "s1",
            None,
        )
        assert sub.sub_gen >= 1


def test_core_works_without_runtime_and_checks_unread_before_send(
    tmp_path: Path,
) -> None:
    adapter = MockAdapter()
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        thread, created = core.ensure_thread("p1", "k1", title="T")
        assert created and thread.session_id == ""
        assert core.ensure_thread("p1", "k1", title="T") == (thread, False)
        _, msg, text, first = core.receive("p1", "k1", "hi")
        assert is_msg_id(msg.id, 1) and (text, first) == (f"[{msg.id}] hi", True)
        _, msg2, _, first2 = core.receive("p1", "k1", "more")
        assert is_msg_id(msg2.id, 2) and first2 is False

        with pytest.raises(PostConflict) as empty:
            core.post_by_id("p1", thread.id, "x", expected_last_msg_id="")
        assert [m.id for m in empty.value.unread] == [msg.id, msg2.id]
        with pytest.raises(PostConflict) as newer:
            core.post("p1", "k1", "x", expected_last_msg_id=msg.id)
        assert [m.text for m in newer.value.unread] == ["more"]
        with pytest.raises(ValueError, match="Unknown message id") as unknown_exc:
            core.post("p1", "k1", "x", expected_last_msg_id="m-9")
        assert "--after" not in str(unknown_exc.value)
        assert adapter.messages == []

        msg_id = core.post(
            "p1", "k1", "ok", author_id="sess-1", expected_last_msg_id=msg2.id
        )
        assert is_msg_id(msg_id, 3)
        core.edit("p1", "k1", msg_id, "ok!")
        log = core.thread_log("p1", thread.id)
        last = log.live[-1]
        assert (last.id, last.text, last.author_id) == (msg_id, "ok!", "sess-1")
        assert core.list_messages("p1", "k1")[0].author_id is None
        lines = (tmp_path / "p1" / "threads" / f"{thread.id}.jsonl").read_text()
        assert lines.count('"author_id"') == 1


def test_core_post_conflict_skips_own_posts_and_catches_others(
    tmp_path: Path,
) -> None:
    adapter = MockAdapter()
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        _, m1, _, _ = core.receive("p1", "k1", "hi")
        m2_id = core.post("p1", "k1", "self-1", author_id="sess-1")
        assert is_msg_id(m2_id, 2)
        m3_id = core.post(
            "p1", "k1", "self-2", author_id="sess-1", expected_last_msg_id=m1.id
        )
        assert is_msg_id(m3_id, 3)
        with pytest.raises(PostConflict) as unfiltered:
            core.post("p1", "k1", "no-author", expected_last_msg_id=m1.id)
        assert [m.id for m in unfiltered.value.unread] == [m2_id, m3_id]
        m4_id = core.post("p1", "k1", "peer", author_id="sess-2")
        assert is_msg_id(m4_id, 4)
        _, m5, _, _ = core.receive("p1", "k1", "human")
        with pytest.raises(PostConflict) as mixed:
            core.post(
                "p1", "k1", "stale", author_id="sess-1", expected_last_msg_id=m1.id
            )
        assert [(m.id, m.text) for m in mixed.value.unread] == [
            (m4_id, "peer"),
            (m5.id, "human"),
        ]
        assert len(adapter.messages) == 3


def test_open_thread_ignores_subscriptions_in_hidden_channels(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p2", "k1", "hi")
        adapter.hidden_projects.add("p2")
        result = router.dispatch_command(
            "sess-1",
            "open-thread",
            {"title": "T", "text": "x"},
            resolve_open_project=lambda channel: "p1" if channel is None else channel,
        )
        found = core.find_thread_by_id(result["thread_id"])
        assert found is not None and found[0] == "p1"


def test_restart_skips_load_log_reads_for_saved_rows_and_preserves_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tstore = ThreadStore(tmp_path)
    tstore.save("p1", Thread("t_open", "k_open", "Open", status="open"))
    tstore.append_message("p1", "t_open", "user", "old open")
    tstore.save("p1", Thread("t_done", "k_done", "Done", status="done"))
    tstore.append_message("p1", "t_done", "user", "old done")
    tstore.save("p_hidden", Thread("t_hidden", "k_hidden", "Hidden", status="open"))
    tstore.append_message("p_hidden", "t_hidden", "user", "old hidden")

    # First run persists saved rows for all three threads.
    with chat(tmp_path, MockAdapter(), MockRuntime()):
        pass

    # While down: append a new message to the saved done thread, and add two
    # unsaved threads (one open, one done).
    m_done_new = tstore.append_message("p1", "t_done", "user", "new on done")
    tstore.save("p1", Thread("t_new_open", "k_new_open", "NewOpen", status="open"))
    m_new_open = tstore.append_message("p1", "t_new_open", "user", "new open")
    tstore.save("p1", Thread("t_new_done", "k_new_done", "NewDone", status="done"))
    tstore.append_message("p1", "t_new_done", "user", "new done")

    log_reads: list[str] = []
    orig_thread_log = Core.thread_log

    def spy_thread_log(self: Core, project: str, thread_id: str) -> object:
        log_reads.append(thread_id)
        return orig_thread_log(self, project, thread_id)

    monkeypatch.setattr(Core, "thread_log", spy_thread_log)
    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    runtime = MockRuntime()
    with chat(tmp_path, adapter, runtime):
        wait_until(lambda: len(runtime.calls) == 2)
        # Saved hidden thread is never read in _load (saved row) or recovery (hidden).
        assert "t_hidden" not in log_reads
        # Saved caught-up open thread is read once (in start_recovery -> wake), not in _load.
        assert log_reads.count("t_open") == 1
        # Unsaved done thread is read in _load (catch-up) + recovery, starts 0 turns.
        assert log_reads.count("t_new_done") == 2
        prompts = [prompt for _, prompt, _ in runtime.calls]
        assert any(f"[{m_done_new.id}] new on done" in p for p in prompts)
        assert any(f"[{m_new_open.id}] new open" in p for p in prompts)
        assert all("new done" not in p for p in prompts)
        # Hidden thread's saved row is preserved across restart.
        saved_rows, _ = RouterStore(tmp_path).load_v2()
        assert any(row.thread_id == "t_hidden" for row in saved_rows)


def test_restart_recovery_handles_cross_project_ambiguity_and_avoids_duplicate_lookups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tstore = ThreadStore(tmp_path)
    for idx in range(3):
        tstore.save("p1", Thread(f"t_ok_{idx}", f"k_ok_{idx}", f"OK {idx}"))
        tstore.append_message("p1", f"t_ok_{idx}", "user", f"msg ok {idx}")
    for idx in range(2):
        tstore.save("p_hidden", Thread(f"t_hid_{idx}", f"k_hid_{idx}", f"Hid {idx}"))
        tstore.append_message("p_hidden", f"t_hid_{idx}", "user", f"msg hid {idx}")
    tstore.save("p1", Thread("t_dup", "k_dup_a", "Dup A"))
    tstore.append_message("p1", "t_dup", "user", "dup a")
    tstore.save("p_hidden", Thread("t_dup", "k_dup_b", "Dup B"))
    tstore.append_message("p_hidden", "t_dup", "user", "dup b")

    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    with chat(tmp_path, adapter, MockRuntime()):
        pass

    m_new = tstore.append_message("p1", "t_ok_0", "user", "after restart")
    tstore.append_message("p_hidden", "t_hid_0", "user", "hidden after restart")

    find_calls: list[tuple[str, bool]] = []
    log_reads: list[str] = []
    orig_find = Core.find_thread_by_id
    orig_log = Core.thread_log

    def spy_find(self: Core, thread_id: str, *, check_allowed: bool = True) -> object:
        find_calls.append((thread_id, check_allowed))
        return orig_find(self, thread_id, check_allowed=check_allowed)

    def spy_log(self: Core, project: str, thread_id: str) -> object:
        log_reads.append(thread_id)
        return orig_log(self, project, thread_id)

    monkeypatch.setattr(Core, "find_thread_by_id", spy_find)
    monkeypatch.setattr(Core, "thread_log", spy_log)

    runtime = MockRuntime()
    with chat(tmp_path, adapter, runtime):
        wait_until(lambda: len(runtime.calls) == 1)
        assert f"[{m_new.id}] after restart" in runtime.calls[0][1]
        assert "t_hid_0" not in log_reads and "t_hid_1" not in log_reads
        assert "t_dup" not in log_reads
        assert sum(1 for tid, chk in find_calls if tid == "t_ok_1" and not chk) == 1
        assert sum(1 for tid, chk in find_calls if tid == "t_ok_2" and not chk) == 1
        assert sum(1 for tid, chk in find_calls if tid.startswith("t_ok_") and chk) == 0
        assert sum(1 for tid, _ in find_calls if tid == "t_hid_0") == 1
        assert sum(1 for tid, _ in find_calls if tid == "t_hid_1") == 1


def test_restart_recovery_does_not_cache_hidden_project_when_thread_moves_mid_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tstore = ThreadStore(tmp_path)
    tstore.save("p_hidden", Thread("t_move", "k_move", "Move"))
    tstore.append_message("p_hidden", "t_move", "user", "move msg")
    tstore.save("p_hidden", Thread("t_stay", "k_stay", "Stay"))
    tstore.append_message("p_hidden", "t_stay", "user", "stay msg")

    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    with chat(tmp_path, adapter, MockRuntime()):
        pass

    tstore.append_message("p_hidden", "t_stay", "user", "must not wake")

    orig_find = Core.find_thread_by_id
    log_reads: list[str] = []
    orig_log = Core.thread_log
    moved = {"done": False}

    def racing_find(
        self: Core, thread_id: str, *, check_allowed: bool = True
    ) -> object:
        res = orig_find(self, thread_id, check_allowed=check_allowed)
        if not check_allowed and thread_id == "t_move" and not moved["done"]:
            moved["done"] = True
            tstore.save("p_ok", Thread("t_move", "k_move", "Move"))
            (tmp_path / "p_hidden" / "threads" / "t_move.json").unlink()
        return res

    def spy_log(self: Core, project: str, thread_id: str) -> object:
        log_reads.append(thread_id)
        return orig_log(self, project, thread_id)

    monkeypatch.setattr(Core, "find_thread_by_id", racing_find)
    monkeypatch.setattr(Core, "thread_log", spy_log)

    with chat(tmp_path, adapter, MockRuntime()):
        assert "t_stay" not in log_reads


def _move_thread(
    root: Path, store: ThreadStore, src: str, dst: str, thread: Thread
) -> None:
    store.save(dst, thread)
    old_log = root / src / "threads" / f"{thread.id}.jsonl"
    (root / dst / "threads" / f"{thread.id}.jsonl").write_text(
        old_log.read_text("utf-8"), encoding="utf-8"
    )
    (root / src / "threads" / f"{thread.id}.json").unlink()
    old_log.unlink()


def test_load_falls_back_when_thread_moves_after_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tstore = ThreadStore(tmp_path)
    moved_t = Thread("t_moved", "k_moved", "Moved", status="open")
    tstore.save("p1", moved_t)
    tstore.append_message("p1", "t_moved", "user", "old message")

    orig_scan = Core.scan_threads
    moved = {"done": False}

    def racing_scan(self: Core, *, project_filter=None):
        rows = orig_scan(self, project_filter=project_filter)
        if not moved["done"]:
            moved["done"] = True
            _move_thread(tmp_path, tstore, "p1", "p2", moved_t)
        return rows

    monkeypatch.setattr(Core, "scan_threads", racing_scan)
    runtime = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime, recover=False) as (_, router):
        router.wake("t_moved", sync=True)
    assert runtime.calls == []


def test_recovery_wake_falls_back_when_thread_moves_between_allowed_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tstore = ThreadStore(tmp_path)
    tstore.save("p1", Thread("t_anchor", "k_anchor", "Anchor"))
    tstore.append_message("p1", "t_anchor", "user", "anchor")
    shift_t = Thread("t_shift", "k_shift", "Shift")
    tstore.save("p1", shift_t)
    tstore.append_message("p1", "t_shift", "user", "initial")
    with chat(tmp_path, MockAdapter(), MockRuntime()):
        pass

    pending = tstore.append_message("p1", "t_shift", "user", "pending after move")
    orig_find = Core.find_thread_by_id
    moved = {"done": False}

    def racing_find(
        self: Core, thread_id: str, *, check_allowed: bool = True
    ) -> object:
        res = orig_find(self, thread_id, check_allowed=check_allowed)
        if not check_allowed and thread_id == "t_shift" and not moved["done"]:
            moved["done"] = True
            _move_thread(tmp_path, tstore, "p1", "p2", shift_t)
        return res

    monkeypatch.setattr(Core, "find_thread_by_id", racing_find)
    runtime = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime):
        wait_until(lambda: len(runtime.calls) == 1, timeout=1.5)
        assert f"[{pending.id}] pending after move" in runtime.calls[0][1]

    hide_t = Thread("t_hide", "k_hide", "Hide")
    tstore.save("p1", hide_t)
    tstore.append_message("p1", "t_hide", "user", "before hide")
    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    with chat(tmp_path, adapter, MockRuntime()):
        pass
    tstore.append_message("p1", "t_hide", "user", "secret after move")
    hid = {"done": False}

    def racing_hide(
        self: Core, thread_id: str, *, check_allowed: bool = True
    ) -> object:
        res = orig_find(self, thread_id, check_allowed=check_allowed)
        if not check_allowed and thread_id == "t_hide" and not hid["done"]:
            hid["done"] = True
            _move_thread(tmp_path, tstore, "p1", "p_hidden", hide_t)
        return res

    monkeypatch.setattr(Core, "find_thread_by_id", racing_hide)
    hidden_rt = MockRuntime()
    with chat(tmp_path, adapter, hidden_rt) as (_, router):
        wait_until(
            lambda: (
                not (snap := router.snapshot()).active_sessions
                and not snap.spawning_threads
            ),
            timeout=1.5,
        )
    assert hidden_rt.calls == []


def test_recovery_worker_skips_thread_moved_to_hidden_project_before_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tstore = ThreadStore(tmp_path)
    hide_t = Thread("t_hide", "k_hide", "Hide")
    tstore.save("p1", hide_t)
    tstore.append_message("p1", "t_hide", "user", "before hide")
    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    with chat(tmp_path, adapter, MockRuntime()):
        pass

    tstore.append_message("p1", "t_hide", "user", "secret after wake")
    orig_log = Core.thread_log
    moved = {"done": False}

    def racing_log(self: Core, project: str, thread_id: str) -> object:
        res = orig_log(self, project, thread_id)
        if project == "p1" and thread_id == "t_hide" and not moved["done"]:
            moved["done"] = True
            _move_thread(tmp_path, tstore, "p1", "p_hidden", hide_t)
        return res

    monkeypatch.setattr(Core, "thread_log", racing_log)
    hidden_rt = MockRuntime()
    with chat(tmp_path, adapter, hidden_rt) as (_, router):
        wait_until(
            lambda: (
                not (snap := router.snapshot()).active_sessions
                and not snap.spawning_threads
            ),
            timeout=1.5,
        )
    assert moved["done"] is True
    assert hidden_rt.calls == []


def test_recovery_renew_advances_replay_until_for_hidden_project_rows(
    tmp_path: Path,
) -> None:
    tstore = ThreadStore(tmp_path)
    tstore.save("p1", Thread("t_ok", "k_ok", "OK"))
    tstore.append_message("p1", "t_ok", "user", "old ok")
    pending = tstore.append_message("p1", "t_ok", "user", "new ok")
    tstore.save("p_hidden", Thread("t_hid", "k_hid", "Hidden"))
    tstore.append_message("p_hidden", "t_hid", "user", "old hid")
    tstore.append_message("p_hidden", "t_hid", "agent", "old reply", author_id="s_old")
    RouterStore(tmp_path).save(
        (
            Row("t_ok", "s_old", 0, False, "s_old", 1),
            Row("t_hid", "s_old", 1, False, "s_old", 2),
        ),
        3,
    )

    class ExpiringRuntime(MockRuntime):
        def turn(
            self, session_id: str, input_text: str, env: Mapping[str, str]
        ) -> None:
            if session_id == "s_old":
                raise SessionInvalidError("expired")
            super().turn(session_id, input_text, env)

    adapter = RecordingAdapter(hidden_projects={"p_hidden"})
    runtime = ExpiringRuntime()
    with chat(tmp_path, adapter, runtime) as (_, router):
        wait_until(
            lambda: (
                len(runtime.calls) == 1
                and not (snap := router.snapshot()).active_sessions
                and not snap.spawning_threads
            ),
            timeout=1.5,
        )

    assert f"[{pending.id}] new ok" in runtime.calls[0][1]
    assert all("old hid" not in call[1] for call in runtime.calls)
    rows, _ = RouterStore(tmp_path).load_v2()
    hid_row = next(row for row in rows if row.thread_id == "t_hid")
    assert hid_row.session_id == "sess-1"
    assert hid_row.replay_until == 1
