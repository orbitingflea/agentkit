"""Tests for `RouterStore` v2 persistence, v1->v2 migration, and restart recovery."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from support.chat import chat, is_msg_id, wait_until

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    PostConflict,
    Router,
    Thread,
)
from agentkit.chat._router_store import RouterStore, Row
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import LogEntry, Message, ThreadLog
from agentkit.chat.testing import RecordingAdapter


def _log(n: int) -> ThreadLog:
    return ThreadLog(
        tuple(
            LogEntry(Message(f"m-{i}", "user", f"msg-{i}", "2026-01-01T00:00:00Z"))
            for i in range(n)
        )
    )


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
            store.load({}, True)


def test_v1_rows_keep_known_places_and_quiet_done_threads(tmp_path: Path) -> None:
    path = tmp_path / "router" / "subscriptions.json"
    path.parent.mkdir()
    subs = [
        {"thread_id": tid, "session_id": sid, "cursor_msg_id": cursor}
        for tid, sid, cursor in (
            ("t_known", "s1", "m-0"),
            ("t_long", "s2", None),
            ("t_done", "s3", "gone"),
            ("t_deleted", "s4", "m-0"),
        )
    ]
    path.write_text(json.dumps({"version": 1, "subscriptions": subs}))
    rows, number, is_saved = RouterStore(tmp_path).load(
        {
            "t_known": ("open", _log(2)),
            "t_long": ("open", _log(60)),
            "t_done": ("done", _log(2)),
        },
        True,
    )
    assert (number, is_saved) == (4, False)
    assert rows == (
        Row("t_known", "s1", 0, False, "s1", 1),
        Row("t_long", "s2", 9, True, "s2", 2, 59),
        Row("t_done", "s3", 1, False, "s3", 3),
    )


def test_v1_to_v2_migration_backs_up_preserves_unread_and_quiets_done_and_unsub(
    tmp_path: Path,
) -> None:
    store = ThreadStore(tmp_path)
    # 1. Open thread with known cursor and 1 unread message -> delivers unread on upgrade.
    store.save("p1", Thread("t_open", "k_open", "Open"))
    m_seen = store.append_message("p1", "t_open", "user", "seen")
    m_unread = store.append_message("p1", "t_open", "user", "unread")
    # 2. Done thread with unknown/None cursor -> quiet on upgrade.
    store.save("p1", Thread("t_done", "k_done", "Done", status="done"))
    store.append_message("p1", "t_done", "user", "old done msg")
    # 3. Pre-v2 0-row unsubscribed open thread -> caught-up vacant row (no mass spawn).
    store.save("p1", Thread("t_unsub", "k_unsub", "Unsub"))
    store.append_message("p1", "t_unsub", "user", "old unsub msg")

    v1_payload = {
        "version": 1,
        "subscriptions": [
            {"thread_id": "t_open", "session_id": "s-open", "cursor_msg_id": m_seen.id},
            {"thread_id": "t_done", "session_id": "s-done", "cursor_msg_id": None},
            {"thread_id": "t_gone", "session_id": "s-gone", "cursor_msg_id": "m-1"},
        ],
    }
    router_dir = tmp_path / "router"
    router_dir.mkdir(parents=True)
    v1_text = json.dumps(v1_payload, indent=2) + "\n"
    (router_dir / "subscriptions.json").write_text(v1_text, encoding="utf-8")

    runtime = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime) as (_, router):
        wait_until(lambda: len(runtime.calls) == 1)
        assert (router_dir / "subscriptions.v1.json").read_text("utf-8") == v1_text
        assert runtime.started == []
        assert runtime.calls[0][:2] == ("s-open", f"[{m_unread.id}] unread")
        # #474: sub_gen is allocated > 0 and persisted across reloads.
        open_subs = router.subscriptions_for("s-open")
        done_subs = router.subscriptions_for("s-done")
        assert len(open_subs) == 1 and open_subs[0].sub_gen >= 1
        assert len(done_subs) == 1 and done_subs[0].sub_gen >= 1
        assert open_subs[0].sub_gen != done_subs[0].sub_gen
        gen_open = open_subs[0].sub_gen

    # Reload from v2 preserves sub_gen and emits zero duplicate wakes.
    runtime2 = MockRuntime()
    with chat(tmp_path, MockAdapter(), runtime2) as (_, router2):
        assert router2.subscriptions_for("s-open")[0].sub_gen == gen_open
        assert runtime2.calls == []
        assert runtime2.started == []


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


def test_v1_migration_keeps_bindings_of_projects_the_adapter_hides(
    tmp_path: Path,
) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "A"))
    store.save("p2", Thread("t2", "k2", "B"))
    m1 = store.append_message("p2", "t2", "user", "hi")
    v1_dir = tmp_path / "router"
    v1_dir.mkdir(parents=True)
    (v1_dir / "subscriptions.json").write_text(
        json.dumps(
            {
                "version": 1,
                "subscriptions": [
                    {"thread_id": "t1", "session_id": "s1", "cursor_msg_id": None},
                    {"thread_id": "t2", "session_id": "s2", "cursor_msg_id": m1.id},
                ],
            }
        ),
        encoding="utf-8",
    )
    adapter = RecordingAdapter(hidden_projects={"p2"})
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        rows, _ = RouterStore(tmp_path).load_v2()
        assert {(r.thread_id, r.session_id) for r in rows} == {
            ("t1", "s1"),
            ("t2", "s2"),
        }
        assert [s.thread_id for s in router.subscriptions_for("s1")] == ["t1"]
        assert [s.thread_id for s in router.subscriptions_for("s2")] == ["t2"]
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
        m2_id = core.list_messages("p2", "k2")[-1].id
        assert runtime.started == []
        assert [call[:2] for call in runtime.calls] == [("s2", f"[{m2_id}] again")]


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
        (last,) = log.after(msg2.id)
        assert (last.text, last.author_id) == ("ok!", "sess-1")
        assert log.live[-1].id == msg_id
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


def test_router_store_rejects_bool_and_float_versions(tmp_path: Path) -> None:
    from agentkit.chat._router_store import RouterStore

    store_dir = tmp_path / "router"
    store_dir.mkdir(parents=True, exist_ok=True)
    path = store_dir / "subscriptions.json"
    for payload in (
        '{"version": true, "subscriptions": []}\n',
        '{"version": 1.0, "subscriptions": []}\n',
        '{"version": 2.0, "next_sub_gen": 1, "rows": []}\n',
    ):
        path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match="Malformed subscriptions file"):
            RouterStore(tmp_path).load({}, True)
        assert not (store_dir / "subscriptions.v1.json").exists()
