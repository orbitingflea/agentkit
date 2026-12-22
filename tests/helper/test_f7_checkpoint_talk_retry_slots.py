"""Tests for PR F7: checkpoint-first admit, commit-only talk, bounded partial retry, and fail-closed slots."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _batch, _cli, _config, _slots
from agentkit.helper._root import Root


class _SimulatedKill(BaseException):
    """Uncaught BaseException simulating SIGKILL mid-admit."""


def test_checkpoint_first_admit_retains_missing_workspace_and_persists_crash_before_config(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock.set(1_000_000.0)
    mod = plugin.register(Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()))

    # 1. Missing or invalid workspace retains cleanly with backoff (never raises KeyError).
    for bad_helper in (
        {"launch": {"model": "m"}, "launches": ["t3-thread"], "when": []},
        {
            "workspace": "bogus",
            "launch": {"model": "m"},
            "launches": ["t3-thread"],
            "when": [],
        },
    ):
        sid = f"s-ws-{bad_helper.get('workspace', 'missing')}"
        conf = {
            "helper": {"light": bad_helper},
            "plugin": {"p": {"entry": mod, "helper": "light"}},
        }
        root = tree.root_for(sid, "light")
        tree.enqueue(sid, "light", tree.event(session_id=sid), name="1.json")
        assert _cli.batch(root, conf) is False
        st = tree.read_state(root)
        assert st is not None
        assert st["retry_at"] == clock.now + _config.RETRY_S
        assert st["crashes"] == {}
        assert "1.json" in st["first_fail"]
        assert tree.queue_files(root) == ["1.json"]
        assert fake_agent.session_turns == []

    # 2. SIGKILL during config parsing / transcript reading already has crashes[f] += 1 on disk.
    root_k = tree.root_for("s-chk", "light")
    tx = tree.write_transcript("tx.jsonl", ["hello"])
    tree.enqueue(
        "s-chk",
        "light",
        tree.event(session_id="s-chk", transcript_path=str(tx)),
        name="1.json",
    )
    conf_ok = tree.conf({"p": mod}, workspace="transcript")

    def _kill_read(*args: Any) -> Any:
        raise _SimulatedKill("sigkill during read_snapshot")

    monkeypatch.setattr(_batch, "read_snapshot", _kill_read)
    for expected in range(1, _config.MAX_TRIES + 1):
        with pytest.raises(_SimulatedKill):
            _cli.batch(root_k, conf_ok)
        st_k = tree.read_state(root_k)
        assert st_k is not None
        assert st_k["crashes"] == {"1.json": expected}

    # Next scan dead-letters the poison file cleanly.
    assert _cli.batch(root_k, conf_ok) is False
    assert tree.queue_files(root_k) == []
    assert tree.dead_files(root_k) == ["1.dead"]


def test_d4a_turn1_failure_leaves_talk_unset_and_prior_crash_retain_drops_talk_and_line(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
) -> None:
    clock.set(1_000_000.0)
    seen_lines: list[int] = []
    mod = plugin.register(
        Plugin(
            preamble=lambda c: "PRE_D4A",
            prompt=lambda c: (
                (seen_lines.append(c.cursor.last_seen_line), "go")[1]
                if c.cursor is not None
                else "go"
            ),
            handle=lambda c, r: (),
        )
    )
    conf = tree.conf({"p": mod}, workspace="transcript")
    tx = tree.write_transcript("d4a.jsonl", ["L1", "L2"])
    root = tree.root_for("s-d4a", "light")

    # 1. Fresh Turn 1 fails with status='error' even though session assigned next_sid='broken-1'.
    fake_agent.add_turn("", status="error", next_sid="broken-1", context_tokens=50)
    fake_agent.add_turn("ok", status="ok", next_sid="good-1", context_tokens=100)
    tree.enqueue(
        "s-d4a",
        "light",
        tree.event(session_id="s-d4a", transcript_path=str(tx)),
        name="1.json",
    )
    assert _cli.batch(root, conf) is False
    st1 = tree.read_state(root)
    assert st1 is not None
    assert st1["talk"] is None
    assert st1["mark"].get("line", 0) == 0

    # Retry starts fresh (resume_id=None) and resends preamble.
    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is True
    assert fake_agent.session_turns[-1]["resume_id"] is None
    assert "PRE_D4A" in fake_agent.session_turns[-1]["prompt"]
    st2 = tree.read_state(root)
    assert st2 is not None
    assert st2["talk"] is not None
    assert st2["talk"]["resume_id"] == "good-1"
    assert st2["talk"]["turns"] == 1
    assert st2["mark"]["line"] == 2

    # 2. Prior crash + transient turn_not_ok retain (clear_crashes=True) drops talk and mark.line together.
    tree.append_transcript(tx, ["L3"])
    tree.enqueue(
        "s-d4a",
        "light",
        tree.event(session_id="s-d4a", transcript_path=str(tx)),
        name="2.json",
    )
    st_seed = Root(root).load()
    st_seed["crashes"] = {"2.json": 1}
    Root(root).save(st_seed)

    fake_agent.add_turn("", status="error", next_sid="crash-retry-sid")
    assert _cli.batch(root, conf) is False
    st_after = tree.read_state(root)
    assert st_after is not None
    assert st_after["crashes"] == {}
    assert st_after["talk"] is None
    assert st_after["mark"]["line"] == 0

    # Subsequent retry sees line=0 and starts fresh without resuming 'good-1'.
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn("recovered", status="ok", next_sid="fresh-after-crash")
    assert _cli.batch(root, conf) is True
    assert fake_agent.session_turns[-1]["resume_id"] is None
    assert seen_lines[-1] == 0
    assert "PRE_D4A" in fake_agent.session_turns[-1]["prompt"]


def test_no_answer_about_the_bookmark_keeps_the_batch(
    tree: Any, clock: Any, plugin: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock.set(1_000_000.0)
    mod = plugin.register(Plugin(lambda _c: "pre", lambda _c: "", lambda _c, _r: ()))
    conf = tree.conf({"p": mod}, workspace="empty")
    root = tree.root_for("s-rule", "light")
    tree.enqueue("s-rule", "light", tree.event(session_id="s-rule"), name="1.json")
    with monkeypatch.context() as patch:
        patch.setenv("AGENTKIT_SESSION_READER_BIN", "/missing/reader")
        assert _cli.batch(root, conf) is False
    assert tree.queue_files(root) == ["1.json"]

    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is True
    assert tree.queue_files(root) == []


@pytest.mark.parametrize(
    "fault", ["partial_load", "partial_prompt", "partial_handle", "omitted_key"]
)
def test_d4b_partial_sibling_recovery_skips_handled_and_commits_on_retry(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    inbox: Any,
    plugin: Any,
    fault: str,
) -> None:
    clock.set(1_000_000.0)
    p1_broken = [False]
    p2_prompts = [0]

    def _p1_pre(_c: Any) -> str:
        if p1_broken[0] and fault == "partial_load":
            raise RuntimeError("p1 load boom")
        return "PRE1"

    def _p1_prompt(c: Any) -> str:
        if p1_broken[0] and fault == "partial_prompt":
            raise RuntimeError("p1 prompt boom")
        return f"p1:{c.cursor.delta if c.cursor else ''}"

    def _p1_handle(_c: Any, rec: Any) -> tuple[Post, ...]:
        if p1_broken[0] and fault == "partial_handle":
            raise RuntimeError("p1 handle boom")
        return (Post(f"p1:{rec.reply}", key="k1"),)

    def _p2_prompt(c: Any) -> str:
        p2_prompts[0] += 1
        return f"p2:{c.cursor.delta if c.cursor else ''}"

    m1 = plugin.register(Plugin(_p1_pre, _p1_prompt, _p1_handle))
    m2 = plugin.register(
        Plugin(
            lambda _c: "PRE2",
            _p2_prompt,
            lambda _c, rec: (Post(f"p2:{rec.reply}", key="k2"),),
        )
    )
    conf = tree.conf({"p1": m1, "p2": m2}, workspace="transcript", inbox_cmd=inbox.cmd)
    tx = tree.write_transcript("d4b.jsonl", ["L1"])
    root = tree.root_for(f"s-d4b-rec-{fault}", "light")

    # Baseline Turn 1 commits cleanly.
    fake_agent.add_turn(json.dumps({"p1": "t1a", "p2": "t1b"}), next_sid="sid-1")
    tree.enqueue(
        f"s-d4b-rec-{fault}",
        "light",
        tree.event(session_id="s-rec", transcript_path=str(tx)),
        name="1.json",
    )
    assert _cli.batch(root, conf) is True
    assert inbox.texts() == ["p1:t1a", "p2:t1b"]
    p2_prompts[0] = 0

    # Turn 2 Attempt 1: p1 fails, p2 succeeds -> retains without advancing cursor or talk.
    tree.append_transcript(tx, ["L2"])
    tree.enqueue(
        f"s-d4b-rec-{fault}",
        "light",
        tree.event(session_id="s-rec", transcript_path=str(tx)),
        name="2.json",
    )
    p1_broken[0] = True
    if fault in ("partial_load", "partial_prompt"):
        fake_agent.add_turn("t2b-only")
    elif fault == "omitted_key":
        fake_agent.add_turn(json.dumps({"p2": "t2b-only"}))
    else:
        fake_agent.add_turn(json.dumps({"p1": "t2a", "p2": "t2b-only"}))

    assert _cli.batch(root, conf) is False
    st1 = tree.read_state(root)
    assert st1 is not None
    assert st1["mark"]["committed_line"] == 1
    assert st1["talk"]["turns"] == 1
    assert st1["handled_plugins"] == ["p2"]
    assert st1["partial_tries"] == 1
    assert tree.queue_files(root) == ["2.json"]
    assert inbox.texts() == ["p1:t1a", "p2:t1b", "p2:t2b-only"]
    assert p2_prompts[0] == 1

    # Turn 2 Attempt 2: p1 recovers -> p2 is SKIPPED, only p1 runs, batch commits and clears handled_plugins.
    p1_broken[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn("t2a-recovered")
    assert _cli.batch(root, conf) is True
    assert p2_prompts[0] == 1
    assert inbox.texts() == ["p1:t1a", "p2:t1b", "p2:t2b-only", "p1:t2a-recovered"]
    assert tree.queue_files(root) == []
    st2 = tree.read_state(root)
    assert st2 is not None
    assert st2["mark"]["committed_line"] == 2
    assert "handled_plugins" not in st2
    assert "partial_tries" not in st2
    assert "handled_for" not in st2


@pytest.mark.parametrize("stateless", [False, True])
def test_d4b_permanent_partial_failure_exhausts_at_max_tries_and_logs_skipped(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    inbox: Any,
    plugin: Any,
    caplog: pytest.LogCaptureFixture,
    stateless: bool,
) -> None:
    clock.set(1_000_000.0)
    p2_prompts = [0]
    p2_handles = [0]

    m1 = plugin.register(
        Plugin(
            lambda _c: "PRE1",
            lambda _c: (_ for _ in ()).throw(RuntimeError("p1 permanent")),
            lambda _c, _r: (),
        )
    )
    m2 = plugin.register(
        Plugin(
            lambda _c: "PRE2",
            lambda _c: (p2_prompts.__setitem__(0, p2_prompts[0] + 1), "p2-go")[1],
            lambda _c, r: (
                p2_handles.__setitem__(0, p2_handles[0] + 1),
                (Post(f"p2:{r.reply}", key="k2"),),
            )[1],
        )
    )
    conf = tree.conf(
        {"p1": m1, "p2": m2},
        workspace="transcript",
        inbox_cmd=inbox.cmd,
    )
    if stateless:
        conf["helper"]["light"]["stateless"] = True
    tx = tree.write_transcript("d4b_exh.jsonl", ["L1", "L2"])
    sid = f"s-d4b-exh-{stateless}"
    root = tree.root_for(sid, "light")
    tree.enqueue(
        sid,
        "light",
        tree.event(session_id=sid, transcript_path=str(tx)),
        name="1.json",
    )
    if stateless:
        fake_agent.add_run("p2-once")
    else:
        fake_agent.add_turn("p2-once", next_sid="sid-1")

    # Attempts 1 and 2 retain; p2 only ran on Attempt 1.
    assert _cli.batch(root, conf) is False
    assert p2_prompts[0] == 1 and p2_handles[0] == 1
    assert inbox.texts() == ["p2:p2-once"]

    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is False
    assert p2_prompts[0] == 1 and p2_handles[0] == 1
    st2 = tree.read_state(root)
    assert st2 is not None
    assert st2["partial_tries"] == 2
    assert st2["handled_plugins"] == ["p2"]

    # Attempt 3 == MAX_TRIES exhausts, logs skipped p1, commits cursor, clears handled_plugins.
    clock.advance(_config.RETRY_S + 1.0)
    with caplog.at_level(logging.WARNING):
        assert _cli.batch(root, conf) is True
    assert p2_prompts[0] == 1 and p2_handles[0] == 1
    assert any(
        "p1" in r.getMessage() and "skipping" in r.getMessage() for r in caplog.records
    )
    assert tree.queue_files(root) == []
    st3 = tree.read_state(root)
    assert st3 is not None
    assert st3["mark"]["committed_line"] == 2
    assert "handled_plugins" not in st3
    assert "partial_tries" not in st3
    assert "handled_for" not in st3


def test_d5c_slots_skip_bad_slot_file_and_fail_closed_with_backoff_when_corrupt(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
) -> None:
    clock.set(1_000_000.0)
    # 1. Individual corrupt slot-0.lock (symlink, FIFO, or dir) is skipped in favor of slot-1.lock.
    for kind in ("symlink", "fifo", "dir"):
        sdir = tree.tmp / f"slots_{kind}"
        sdir.mkdir(mode=0o700)
        bad = sdir / "slot-0.lock"
        if kind == "symlink":
            target = tree.tmp / "target.lock"
            target.write_text("", encoding="utf-8")
            bad.symlink_to(target)
        elif kind == "fifo":
            os.mkfifo(bad)
        else:
            bad.mkdir()
        lease = _slots.acquire_slot_blocking(sdir, 2, poll_interval=0.01)
        try:
            assert lease.error is None
            assert lease.slot == 1
            assert lease.cap == 2
        finally:
            lease.release()

    # 2. Corrupt slot-0.lock + busy slot-1.lock still waits for slot-1.lock (does not fail early).
    sdir_wait = tree.tmp / "slots_wait"
    sdir_wait.mkdir(mode=0o700)
    os.mkfifo(sdir_wait / "slot-0.lock")
    held = _slots.acquire_slot_blocking(sdir_wait, 2, poll_interval=0.01)
    assert held.slot == 1
    timer = threading.Timer(0.05, held.release)
    timer.start()
    try:
        waited = _slots.acquire_slot_blocking(sdir_wait, 2, poll_interval=0.01)
        try:
            assert waited.error is None
            assert waited.slot == 1
        finally:
            waited.release()
    finally:
        timer.cancel()
        held.release()

    # 3. Corrupt slots/ directory (regular file) fails closed and batch retains with backoff.
    mod = plugin.register(Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()))
    conf = tree.conf({"p": mod})
    conf["max_concurrency"] = 2
    root = tree.root_for("s-slot-dir", "light")
    tree.enqueue(
        "s-slot-dir", "light", tree.event(session_id="s-slot-dir"), name="1.json"
    )
    slots_path = tree.state_root / "slots"
    slots_path.parent.mkdir(parents=True, exist_ok=True)
    slots_path.write_text("corrupt", encoding="utf-8")

    assert _cli.batch(root, conf, slot_poll_interval=0.01) is False
    st = tree.read_state(root)
    assert st is not None
    assert st["retry_at"] == clock.now + _config.RETRY_S
    assert tree.queue_files(root) == ["1.json"]
    assert fake_agent.session_turns == []
    assert tree.read_telemetry() == []

    # 4. All slot files corrupt (FIFOs) fails closed without blocking and retains with backoff.
    slots_path.unlink()
    slots_path.mkdir(mode=0o700)
    os.mkfifo(slots_path / "slot-0.lock")
    os.mkfifo(slots_path / "slot-1.lock")
    clock.advance(_config.RETRY_S + 1.0)
    t0 = time.monotonic()
    assert _cli.batch(root, conf, slot_poll_interval=0.01) is False
    assert time.monotonic() - t0 < 0.3
    st2 = tree.read_state(root)
    assert st2 is not None
    assert st2["retry_at"] == clock.now + _config.RETRY_S
    assert tree.queue_files(root) == ["1.json"]
    assert fake_agent.session_turns == []
