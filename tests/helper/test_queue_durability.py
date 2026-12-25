"""Queue locking, quarantine, backoff, sweep, crash guard, and durability tests."""

from __future__ import annotations

import fcntl
import os
import time
from typing import Any

import pytest

from agentkit.helper import Plugin, _cli, _config
from agentkit.helper._root import Root


def test_a4_corrupt_and_nondict_json_quarantined(
    tree: Any, fake_agent: Any, plugin: Any
) -> None:
    """Corrupt and non-dict JSON files move to .dead while valid events proceed."""
    delivered: list[str] = []
    mod = plugin.register(
        Plugin(
            lambda ctx: "pre",
            lambda ctx: (delivered.extend(ev["id"] for ev in ctx.events), "go")[1],
            lambda ctx, rec: (),
        )
    )
    conf = tree.conf({"p": mod})
    fake_agent.add_turn("ok", context_tokens=10)
    root = tree.root_for("s-a4", "light")
    tree.enqueue_raw("s-a4", "light", "{not valid json", name="1_bad.json")
    tree.enqueue_raw("s-a4", "light", "[1, 2, 3]", name="2_list.json")
    tree.enqueue("s-a4", "light", tree.event(id="v1"), name="3_ok.json")
    tree.enqueue("s-a4", "light", tree.event(id="v2"), name="4_ok.json")

    _cli.run(root, conf)
    assert delivered == ["v1", "v2"]
    assert tree.queue_files(root) == []
    assert tree.dead_files(root) == ["1_bad.dead", "2_list.dead"]


def test_a6_contended_worker_returns_immediately(tree: Any) -> None:
    """A worker whose root is locked by another worker returns immediately."""
    root = tree.root_for("s-a6", "light")
    tree.enqueue("s-a6", "light", tree.event(), name="1.1.aaaaaaaa.json")
    with open(root / "lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        t0 = time.monotonic()
        _cli.run(root, {})
        elapsed = time.monotonic() - t0
    assert elapsed < 0.1


def test_a7_transient_failure_retains_files_and_backs_off(
    tree: Any, fake_agent: Any, clock: Any, spawner: Any, plugin: Any
) -> None:
    """Transient errors set retry_at, clear crashes, retain queue files, and recover after 60s."""
    clock.set(1_000_000.0)
    fake_agent.add_turn("ok", status="error", next_sid="sid-1")
    fake_agent.add_turn(raise_exc=RuntimeError("transient transport boom"))
    fake_agent.add_turn("ok", status="ok", next_sid="sid-1")

    handled: list[str] = []
    mod = plugin.register(
        Plugin(
            lambda ctx: "pre",
            lambda ctx: "go",
            lambda ctx, rec: (handled.append(rec.reply), ())[1],
        )
    )
    conf = tree.conf({"p": mod})

    root = tree.root_for("s-a7", "light")
    tree.enqueue("s-a7", "light", tree.event(session_id="s-a7", id="stop-1"))

    # Run 1: status="error" -> retry_at set, crashes cleared, queue file retained.
    _cli.run(root, conf)
    st1 = tree.read_state(root)
    assert st1["mark"].get("ran_at", 0) == 0
    assert st1["retry_at"] == 1_000_000.0 + _config.RETRY_S
    assert st1["crashes"] == {}
    assert len(tree.queue_files(root)) == 1
    assert handled == []

    # 10s later: hook admits stop-2 without spawning; run exits under backoff.
    clock.advance(10.0)
    tree.enqueue("s-a7", "light", tree.event(session_id="s-a7", id="stop-2"))
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 1
    assert len(tree.queue_files(root)) == 2

    # 61s after failure: exception in turn -> retry_at refreshed, crashes cleared, still retained.
    clock.advance(51.0)
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 2
    st2 = tree.read_state(root)
    assert st2["retry_at"] == clock.now + _config.RETRY_S
    assert st2["crashes"] == {}
    assert len(tree.queue_files(root)) == 2

    # 61s later: turn succeeds -> mark updated, retry_at cleared, queue unlinked.
    clock.advance(61.0)
    tree.enqueue("s-a7", "light", tree.event(session_id="s-a7", id="stop-3"))
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 3
    assert handled == ["ok"]
    st3 = tree.read_state(root)
    assert st3["mark"]["ran_at"] == clock.now
    assert st3["retry_at"] == 0.0
    assert st3["crashes"] == {}
    assert tree.queue_files(root) == []


def test_i1_3_unready_transcript_and_missing_helper_do_not_dead_letter(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    """Missing transcript or missing helper exits loop cleanly without burning crashes."""
    delivered: list[str] = []
    mod = plugin.register(
        Plugin(
            lambda ctx: "pre",
            lambda ctx: (
                (delivered.append(str(ctx.cursor.total_lines)), "go")[1]
                if ctx.cursor is not None
                else None
            ),
            lambda ctx, rec: (),
        )
    )
    conf = tree.conf({"p": mod}, workspace="transcript")
    fake_agent.add_turn("ok", context_tokens=10)
    root = tree.root_for("s-i13", "light")
    tx = tree.tmp / "delayed.jsonl"
    tree.enqueue(
        "s-i13",
        "light",
        tree.event(transcript_path=str(tx)),
        name="1.1.aaaaaaaa.json",
    )

    clock.set(1_000_000.0)
    # Unready transcript: exits cleanly under pre-turn retain, no .dead, queue retained.
    _cli.run(root, conf)
    assert delivered == []
    assert tree.dead_files(root) == []
    assert len(tree.queue_files(root)) == 1

    # Missing helper in config: exits cleanly under pre-turn retain, no .dead, queue retained.
    clock.advance(_config.RETRY_S + 1)
    _cli.run(root, {"helper": {}, "plugin": {}})
    assert tree.dead_files(root) == []
    assert len(tree.queue_files(root)) == 1

    # Once transcript appears and backoff expires, retained event is delivered cleanly.
    tx.write_text("{}\n{}\n", encoding="utf-8")
    clock.advance(_config.RETRY_S + 1)
    _cli.run(root, conf)
    assert delivered == ["2"]
    assert tree.queue_files(root) == []


def test_i0_1_and_i0_2_future_timestamp_clamping_and_fsync(
    tree: Any, spawner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persisted future timestamps clamp on load, and durable writes call os.fsync."""
    root = tree.root_for("s-i0", "light")
    future = time.time() + 7200.0
    tree.write_state(
        root,
        {
            "talk": {
                "fingerprint": "fp",
                "resume_id": "s1",
                "turns": 1,
                "at": future,
            },
            "mark": {
                "ran_at": future,
                "fail_at": future,
                "size_bytes": 5,
                "line": 2,
            },
            "posted": {"p:k": future},
            "first_fail": {"1.json": future},
            "retry_at": future,
            "crashes": {},
        },
    )
    before = time.time()
    st = Root(root).load()
    after = time.time()
    assert st["talk"] is not None and before <= st["talk"]["at"] <= after
    assert st["mark"]["ran_at"] == 0.0
    assert "fail_at" not in st["mark"]
    assert before <= st["posted"]["p:k"] <= after
    assert before <= st["first_fail"]["1.json"] <= after
    assert st["retry_at"] == 0.0

    fsync_calls: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(
        _cli.os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1]
    )
    Root(root).save(st)
    assert len(fsync_calls) == 1


def test_scan_continues_when_dead_letter_rename_fails(tree: Any) -> None:
    root = tree.root_for("s-dead-dir", "light")
    q = root / "queue"
    q.mkdir(parents=True)
    (q / "1.json").write_text("{not-json", encoding="utf-8")
    (q / "1.dead").mkdir()
    tree.enqueue(
        "s-dead-dir", "light", tree.event(session_id="s-dead-dir"), name="2.json"
    )
    scanned = Root(root).scan()
    assert scanned is not None
    _, files, evs = scanned
    assert [f.name for f in files] == ["2.json"]
    assert len(evs) == 1
    assert not (q / "1.json").exists()

    poison = tree.root_for("s-poison-dir", "light")
    tree.enqueue(
        "s-poison-dir", "light", tree.event(session_id="s-poison-dir"), name="1.json"
    )
    (poison / "queue" / "1.dead").mkdir()
    st = Root(poison).load()
    st["crashes"] = {"1.json": _config.MAX_TRIES}
    Root(poison).save(st)
    assert Root(poison).scan() is None
    assert Root(poison).scan() is None
    assert not (poison / "queue" / "1.json").exists()
