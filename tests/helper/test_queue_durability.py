"""Queue locking, quarantine, backoff, sweep, crash guard, and durability tests."""

from __future__ import annotations

import ast
import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, _cli, _config, _fs
from agentkit.helper._root import Root

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_a3_dekker_late_event_barrier(tree: Any, fake_agent: Any, plugin: Any) -> None:
    """An event enqueued after the worker's listing is drained in a second batch."""
    seen: list[list[str]] = []
    root = tree.root_for("s-a3", "light")
    injected = False

    def _prompt(ctx: Any) -> str:
        nonlocal injected
        seen.append([ev["event_id"] for ev in ctx.events])
        if not injected:
            injected = True
            _fs.atomic_write_json(
                root / "queue" / "200.1.cafebabe.json",
                tree.event(session_id="sess-inv", event_id="late-2"),
            )
        return "go"

    mod = plugin.register(Plugin(lambda ctx: "pre", _prompt, lambda ctx, rec: ()))
    conf = tree.conf({"p": mod})
    fake_agent.add_turn("ok", context_tokens=10)
    fake_agent.add_turn("ok", context_tokens=10)
    tree.enqueue(
        "s-a3",
        "light",
        tree.event(session_id="sess-inv", event_id="first-1"),
        name="100.1.deadbeef.json",
    )
    _cli.run(root, conf)
    assert seen == [["first-1"], ["late-2"]]
    assert tree.queue_files(root) == []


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


def test_a6_nonblocking_lock_and_zero_blocking_flock_in_source(tree: Any) -> None:
    """Contended worker returns immediately and src never calls flock without LOCK_NB."""
    root = tree.root_for("s-a6", "light")
    tree.enqueue("s-a6", "light", tree.event(), name="1.1.aaaaaaaa.json")
    with open(root / "lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        t0 = time.monotonic()
        _cli.run(root, {})
        elapsed = time.monotonic() - t0
    assert elapsed < 0.1

    for py_file in (REPO_ROOT / "src" / "agentkit" / "helper").rglob("*.py"):
        parsed = ast.parse(py_file.read_text("utf-8"), filename=str(py_file))
        for node in ast.walk(parsed):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "flock"
            ):
                src_seg = ast.unparse(node)
                assert "LOCK_NB" in src_seg, f"blocking flock in {py_file}: {src_seg}"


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

    _cli.hook(tree.event(session_id="s-a7", id="stop-1"), conf)
    assert len(spawner.roots) == 1
    root = spawner.roots[0]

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
    _cli.hook(tree.event(session_id="s-a7", id="stop-2"), conf)
    assert len(spawner.roots) == 1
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
    _cli.hook(tree.event(session_id="s-a7", id="stop-3"), conf)
    assert len(spawner.roots) == 2
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 3
    assert handled == ["ok"]
    st3 = tree.read_state(root)
    assert st3["mark"]["ran_at"] == clock.now
    assert st3["retry_at"] == 0.0
    assert st3["crashes"] == {}
    assert tree.queue_files(root) == []


def test_a8_orphan_sweep_heals_other_roots(
    tree: Any, fake_agent: Any, spawner: Any, plugin: Any
) -> None:
    """`agentkit helper run` stays scoped to one root; `agentkit helper sweep` heals orphaned roots."""
    seen: list[str] = []
    mod = plugin.register(
        Plugin(
            lambda ctx: "pre",
            lambda ctx: (seen.extend(ev["session_id"] for ev in ctx.events), "go")[1],
            lambda ctx, rec: (),
        )
    )
    tree.write_config(
        '[helper.light]\nworkspace = "empty"\nlaunch = { model = "m" }\n'
        'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        f'[plugin.p]\nentry = "{mod}"\nhelper = "light"\n'
    )
    fake_agent.add_turn("ok", context_tokens=10)
    fake_agent.add_turn("ok", context_tokens=10)

    root_a = tree.state_root / "aaaa" / "light"
    root_b = tree.state_root / "bbbb" / "light"
    (root_a / "queue").mkdir(parents=True)
    (root_b / "queue").mkdir(parents=True)
    (root_b / "queue" / "1.1.aaaaaaaa.json").write_text(
        json.dumps(tree.event(session_id="orphan-b")), encoding="utf-8"
    )

    # `agentkit helper run` does not trigger a post-run cross-root sweep.
    assert _cli.entrypoint(["run", str(root_a)]) == 0
    assert spawner.roots == []

    # `agentkit helper sweep` is the sole cross-root sweeper.
    assert _cli.entrypoint(["sweep"]) == 0
    assert spawner.roots == [root_b]
    target_b = spawner.calls.pop()[0]
    assert _cli.entrypoint(["run", str(target_b)]) == 0
    assert seen == ["orphan-b"]
    assert tree.queue_files(root_b) == []

    root_c = tree.state_root / "cccc" / "light"
    (root_c / "queue").mkdir(parents=True)
    (root_c / "queue" / "2.1.bbbbbbbb.json").write_text(
        json.dumps(tree.event(session_id="orphan-c")), encoding="utf-8"
    )
    assert _cli.entrypoint(["sweep"]) == 0
    assert spawner.roots == [root_c]
    target_c = spawner.calls.pop()[0]
    assert _cli.entrypoint(["run", str(target_c)]) == 0
    assert seen == ["orphan-b", "orphan-c"]
    assert tree.queue_files(root_c) == []


def test_g3_surviving_child_guard_drops_talk_and_resets_cursor(
    tree: Any, fake_agent: Any, plugin: Any
) -> None:
    """If crashes >= 1 before incrementing, drop talk resume_id and reset mark.line=0."""
    seen_last_lines: list[int] = []
    mod = plugin.register(
        Plugin(
            lambda ctx: "pre",
            lambda ctx: (
                (seen_last_lines.append(ctx.cursor.last_seen_line), "go")[1]
                if ctx.cursor is not None
                else None
            ),
            lambda ctx, rec: (),
        )
    )
    conf = tree.conf({"p": mod}, workspace="transcript")
    fake_agent.add_turn("ok", context_tokens=10)
    root = tree.root_for("s-g3", "light")
    tx = tree.tmp / "tx.jsonl"
    tx.write_text("{}\n" * 10, encoding="utf-8")
    tree.enqueue(
        "s-g3",
        "light",
        tree.event(transcript_path=str(tx)),
        name="1.1.deadbeef.json",
    )
    tree.write_state(
        root,
        {
            "talk": {
                "fingerprint": "any",
                "resume_id": "surviving-child-sid",
                "turns": 2,
                "at": time.time(),
            },
            "mark": {"ran_at": 0.0, "fail_at": 0.0, "size_bytes": 0, "line": 7},
            "posted": {},
            "crashes": {"1.1.deadbeef.json": 1},
        },
    )

    _cli.run(root, conf)
    assert [t["resume_id"] for t in fake_agent.session_turns] == [None]
    assert seen_last_lines == [0]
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
    conf = tree.conf({"p": "unused"})
    _cli.hook(tree.event(session_id="fsync-sess"), conf)
    assert len(fsync_calls) == 1
    Root(root).save(st)
    assert len(fsync_calls) == 2
