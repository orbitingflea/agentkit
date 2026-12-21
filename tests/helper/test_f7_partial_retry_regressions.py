"""Regression tests for F7 review findings (I01-I06, I08)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _batch, _cli, _config
from agentkit.helper._root import Root


class _SimulatedKill(BaseException):
    """Uncaught BaseException simulating SIGKILL after checkpoint."""


def _enq(tree: Any, sid: str, name: str, tx: Path | None = None, **extra: Any) -> None:
    kw: dict[str, Any] = {"session_id": sid, **extra}
    if tx is not None:
        kw["transcript_path"] = str(tx)
    tree.enqueue(sid, "light", tree.event(**kw), name=name)


def test_i01_root_load_roundtrips_partial_fields_and_scan_cleans_empty_queue(
    tree: Any, clock: Any
) -> None:
    clock.set(1_000_000.0)
    root = tree.root_for("s-i01", "light")
    r = Root(root)
    checkpoint = {
        "path": "/tmp/tx.jsonl",
        "ino": 7,
        "committed_line": 2,
        "size_bytes": 20,
    }
    seeded: dict[str, Any] = {
        "talk": None,
        "mark": {"committed_line": 1, "line": 1},
        "posted": {},
        "delivered": [],
        "delivered_for": [],
        "handled_plugins": ["p2"],
        "partial_tries": 2,
        "handled_for": ["1.json"],
        "handled_tx": checkpoint,
        "partial_turn": {
            "ran_at": 999_900.0,
            "talk": {
                "fingerprint": "fp",
                "resume_id": "sid-1",
                "turns": 2,
                "at": 999_900.0,
                "context_tokens": 120,
            },
            "seen": checkpoint,
        },
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }
    tree.write_state(root, seeded)

    loaded = r.load()
    assert loaded["handled_plugins"] == ["p2"]
    assert loaded["partial_tries"] == 2
    assert loaded["handled_for"] == ["1.json"]
    assert loaded["handled_tx"] == seeded["handled_tx"]
    pt = loaded["partial_turn"]
    assert pt["ran_at"] == 999_900.0
    assert pt["talk"] is not None and pt["talk"]["resume_id"] == "sid-1"
    r.save(loaded)
    reloaded = tree.read_state(root)
    assert reloaded is not None
    assert reloaded["handled_plugins"] == ["p2"]
    assert reloaded["partial_tries"] == 2
    assert reloaded["handled_for"] == ["1.json"]
    assert reloaded["handled_tx"] == seeded["handled_tx"]
    assert reloaded["partial_turn"]["seen"] == seeded["handled_tx"]

    # Empty queue with no other transient fields still cleans all partial fields.
    assert r.scan() is None
    cleaned = tree.read_state(root)
    assert cleaned is not None
    for key in (
        "handled_plugins",
        "partial_tries",
        "handled_for",
        "handled_tx",
        "partial_turn",
    ):
        assert key not in cleaned


def test_i02_coalesced_new_file_and_transcript_lines_not_dropped_during_partial_retry(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    p1_fail = [False]
    p2_seen: list[tuple[list[str], str]] = []

    def _p1_prompt(c: Any) -> str:
        if p1_fail[0]:
            raise RuntimeError("p1 boom")
        return f"p1:{c.cursor.delta if c.cursor else ''}"

    def _p2_prompt(c: Any) -> str:
        ids = [e.get("id", "") for e in c.events]
        p2_seen.append((ids, c.cursor.delta if c.cursor else ""))
        return f"p2:{ids}"

    m1 = plugin.register(
        Plugin(lambda _c: "P1", _p1_prompt, lambda _c, r: (Post(f"p1:{r.reply}"),))
    )
    m2 = plugin.register(
        Plugin(lambda _c: "P2", _p2_prompt, lambda _c, r: (Post(f"p2:{r.reply}"),))
    )
    conf = tree.conf({"p1": m1, "p2": m2}, workspace="transcript", inbox_cmd=inbox.cmd)

    # 1. Coalesced new queue file during backoff resets handled_plugins so p2 sees it.
    tx = tree.write_transcript("i02a.jsonl", ["L1"])
    root = tree.root_for("s-i02a", "light")
    fake_agent.add_turn(json.dumps({"p1": "a1", "p2": "b1"}), next_sid="sid-a")
    _enq(tree, "s-i02a", "1.json", tx, id="e1")
    assert _cli.batch(root, conf) is True
    p2_seen.clear()

    tree.append_transcript(tx, ["L2"])
    _enq(tree, "s-i02a", "2.json", tx, id="e2")
    p1_fail[0] = True
    fake_agent.add_turn("b2")
    assert _cli.batch(root, conf) is False
    assert len(p2_seen) == 1 and p2_seen[-1][0] == ["e2"]

    tree.append_transcript(tx, ["L3"])
    _enq(tree, "s-i02a", "3.json", tx, id="e3")
    p1_fail[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn(json.dumps({"p1": "a23", "p2": "b23"}))
    assert _cli.batch(root, conf) is True
    assert len(p2_seen) == 2
    assert p2_seen[-1][0] == ["e2", "e3"] and "L3" in p2_seen[-1][1]

    # 2. New transcript lines WITHOUT a new queue file also re-run p2.
    tx2 = tree.write_transcript("i02b.jsonl", ["A1"])
    root2 = tree.root_for("s-i02b", "light")
    p2_seen.clear()
    _enq(tree, "s-i02b", "1.json", tx2, id="f1")
    p1_fail[0] = True
    fake_agent.add_turn("b-a1")
    assert _cli.batch(root2, conf) is False
    assert len(p2_seen) == 1

    tree.append_transcript(tx2, ["A2"])
    p1_fail[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn(json.dumps({"p1": "a12", "p2": "b12"}))
    assert _cli.batch(root2, conf) is True
    assert len(p2_seen) == 2 and "A2" in p2_seen[-1][1]

    # 3. If old file expires TTL while newly coalesced file remains, handled_plugins clears.
    tx3 = tree.write_transcript("i02c.jsonl", ["C1"])
    root3 = tree.root_for("s-i02c", "light")
    p2_seen.clear()
    _enq(tree, "s-i02c", "1.json", tx3, id="g1")
    p1_fail[0] = True
    fake_agent.add_turn("b-c1")
    assert _cli.batch(root3, conf) is False
    assert len(p2_seen) == 1

    clock.advance(_config.BATCH_TTL_S + 1.0)
    tree.append_transcript(tx3, ["C2"])
    _enq(tree, "s-i02c", "2.json", tx3, id="g2")
    fake_agent.add_turn("", status="error")
    assert _cli.batch(root3, conf) is False
    assert tree.dead_files(root3) == ["1.dead"]
    assert tree.queue_files(root3) == ["2.json"]
    st3 = tree.read_state(root3)
    assert st3 is not None
    assert "handled_plugins" not in st3 and "handled_for" not in st3

    p1_fail[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn(json.dumps({"p1": "a-g2", "p2": "b-g2"}))
    assert _cli.batch(root3, conf) is True
    assert p2_seen[-1][0] == ["g2"]


def test_i03_not_loaded_on_partial_exhaustion_preserves_mark_line_and_load_reason(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock.set(1_000_000.0)
    fail_load = [False]
    p1_prompt_fail = [False]
    p2_empty = [False]

    def _pre(_c: Any) -> str:
        if fail_load[0]:
            raise RuntimeError("load boom")
        return "PRE"

    m1 = plugin.register(
        Plugin(
            _pre,
            lambda _c: (
                (_ for _ in ()).throw(RuntimeError("p1 prompt boom"))
                if p1_prompt_fail[0]
                else "p1"
            ),
            lambda _c, _r: (),
        )
    )
    m2 = plugin.register(
        Plugin(_pre, lambda _c: None if p2_empty[0] else "p2", lambda _c, _r: ())
    )
    conf = tree.conf({"p1": m1, "p2": m2}, workspace="transcript")
    tx = tree.write_transcript("i03.jsonl", ["L1"])
    root = tree.root_for("s-i03", "light")

    fake_agent.add_turn(json.dumps({"p1": "a", "p2": "b"}), next_sid="sid-i03")
    _enq(tree, "s-i03", "1.json", tx)
    assert _cli.batch(root, conf) is True
    st1 = tree.read_state(root)
    assert st1 is not None and st1["mark"]["line"] == 1

    # Turn 2 Attempt 1: p2 returns empty prompt (no model turn), p1 fails prompt.
    tree.append_transcript(tx, ["L2"])
    _enq(tree, "s-i03", "2.json", tx)
    p1_prompt_fail[0] = True
    p2_empty[0] = True
    assert _cli.batch(root, conf) is False

    # Attempts 2 and 3: every plugin fails to load -> exhausts without zeroing mark.line.
    fail_load[0] = True
    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is False
    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is True
    st3 = tree.read_state(root)
    assert st3 is not None and st3["talk"] is not None
    assert st3["talk"]["resume_id"] == "sid-i03"
    assert st3["mark"]["line"] == 1 and st3["mark"]["committed_line"] == 2

    # When handled_plugins is empty and all plugins fail to load, retain logs load failure.
    root_all = tree.root_for("s-i03-all", "light")
    _enq(tree, "s-i03-all", "1.json", tx)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _cli.batch(root_all, conf) is False
    assert any("all plugins failed to load" in r.getMessage() for r in caplog.records)


def test_i04_partial_retry_preserves_talk_ran_at_and_mark_line_on_exhaustion_and_empty_recovery(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock.set(1_000_000.0)
    p1_mode = ["ok"]
    seen_lines: list[int] = []

    def _p1_prompt(_c: Any) -> str | None:
        if p1_mode[0] == "fail":
            raise RuntimeError("p1 fail")
        return None if p1_mode[0] == "empty" else "p1"

    def _p2_prompt(c: Any) -> str:
        if c.cursor is not None:
            seen_lines.append(c.cursor.last_seen_line)
        return "p2"

    m1 = plugin.register(Plugin(lambda _c: "P1", _p1_prompt, lambda _c, _r: ()))
    m2 = plugin.register(Plugin(lambda _c: "P2", _p2_prompt, lambda _c, _r: ()))
    conf = tree.conf({"p1": m1, "p2": m2}, workspace="transcript")

    # 1. Exhaustion preserves Attempt 1's ran_at, talk (turns/at/context_tokens), and mark.line.
    tx = tree.write_transcript("i04a.jsonl", ["L1"])
    root = tree.root_for("s-i04a", "light")
    fake_agent.add_turn(
        json.dumps({"p1": "ok", "p2": "ok"}), next_sid="sid-i04", context_tokens=100
    )
    _enq(tree, "s-i04a", "1.json", tx)
    assert _cli.batch(root, conf) is True
    t0 = clock.now

    clock.advance(100.0)
    t1 = clock.now
    tree.append_transcript(tx, ["L2"])
    _enq(tree, "s-i04a", "2.json", tx)
    p1_mode[0] = "fail"
    fake_agent.add_turn("p2-turn2", next_sid="sid-i04", context_tokens=250)
    assert _cli.batch(root, conf) is False
    st_ret = tree.read_state(root)
    assert st_ret is not None
    assert st_ret["talk"]["turns"] == 1
    assert st_ret["mark"]["ran_at"] == t0 and st_ret["mark"]["line"] == 1

    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is False
    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is True
    st_exh = tree.read_state(root)
    assert st_exh is not None and st_exh["talk"] is not None
    assert st_exh["mark"]["ran_at"] == t1
    assert st_exh["mark"]["line"] == 2 and st_exh["mark"]["committed_line"] == 2
    assert st_exh["talk"]["turns"] == 2 and st_exh["talk"]["at"] == t1
    assert st_exh["talk"]["context_tokens"] == 250
    assert "partial_turn" not in st_exh

    # Turn 3 resumes with last_seen_line == 2 (does not replay L2).
    tree.append_transcript(tx, ["L3"])
    _enq(tree, "s-i04a", "3.json", tx)
    p1_mode[0] = "ok"
    fake_agent.add_turn(json.dumps({"p1": "ok", "p2": "ok"}), context_tokens=300)
    assert _cli.batch(root, conf) is True
    assert seen_lines[-1] == 2

    # 2. Empty-prompt recovery of failed plugin commits Attempt 1's talk/ran_at/line.
    clock.advance(100.0)
    t_rec = clock.now
    tree.append_transcript(tx, ["L4"])
    _enq(tree, "s-i04a", "4.json", tx)
    p1_mode[0] = "fail"
    fake_agent.add_turn("p2-turn4", context_tokens=380)
    assert _cli.batch(root, conf) is False

    p1_mode[0] = "empty"
    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is True
    st_rec = tree.read_state(root)
    assert st_rec is not None
    assert st_rec["mark"]["ran_at"] == t_rec and st_rec["mark"]["line"] == 4
    assert st_rec["talk"]["turns"] == 4 and st_rec["talk"]["context_tokens"] == 380

    # 3. MAX_TURNS rotation triggered on Attempt 1 is preserved on exhaustion.
    monkeypatch.setattr(_config, "MAX_TURNS", 2)
    tx_rot = tree.write_transcript("i04rot.jsonl", ["R1"])
    root_rot = tree.root_for("s-i04rot", "light")
    p1_mode[0] = "ok"
    fake_agent.add_turn(json.dumps({"p1": "a", "p2": "b"}), next_sid="sid-rot")
    _enq(tree, "s-i04rot", "1.json", tx_rot)
    assert _cli.batch(root_rot, conf) is True

    clock.advance(50.0)
    t_rot = clock.now
    tree.append_transcript(tx_rot, ["R2"])
    _enq(tree, "s-i04rot", "2.json", tx_rot)
    p1_mode[0] = "fail"
    fake_agent.add_turn("p2-rot")
    assert _cli.batch(root_rot, conf) is False
    for _ in range(_config.MAX_TRIES - 1):
        clock.advance(_config.RETRY_S + 1.0)
        _cli.batch(root_rot, conf)
    st_rot = tree.read_state(root_rot)
    assert st_rot is not None
    assert st_rot["talk"] is None and st_rot["mark"]["line"] == 0
    assert st_rot["mark"]["ran_at"] == t_rot

    # 4. Stateless mode preserves Attempt 1's ran_at on exhaustion.
    conf_sl = tree.conf({"p1": m1, "p2": m2}, workspace="transcript")
    conf_sl["helper"]["light"]["stateless"] = True
    tx_sl = tree.write_transcript("i04sl.jsonl", ["S1"])
    root_sl = tree.root_for("s-i04sl", "light")
    clock.advance(50.0)
    t_sl = clock.now
    _enq(tree, "s-i04sl", "1.json", tx_sl)
    fake_agent.add_run("p2-sl")
    assert _cli.batch(root_sl, conf_sl) is False
    for _ in range(_config.MAX_TRIES - 1):
        clock.advance(_config.RETRY_S + 1.0)
        _cli.batch(root_sl, conf_sl)
    st_sl = tree.read_state(root_sl)
    assert st_sl is not None
    assert st_sl["mark"]["ran_at"] == t_sl and st_sl["talk"] is None


def test_i05_stateless_rebuilt_empty_with_only_handled_plugins_commits_immediately(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    fail_pre = [False]

    def _req_pre(_c: Any) -> str:
        if fail_pre[0]:
            raise RuntimeError("req preamble boom")
        return "REQ_PRE"

    m_bad = plugin.register(
        Plugin(
            lambda _c: "BAD",
            lambda _c: (_ for _ in ()).throw(RuntimeError("bad prompt")),
            lambda _c, _r: (),
        )
    )
    m_p2 = plugin.register(
        Plugin(_req_pre, lambda _c: "p2", lambda _c, _r: (), requests=lambda _c: ())
    )
    m_p3 = plugin.register(
        Plugin(_req_pre, lambda _c: "p3", lambda _c, _r: (), requests=lambda _c: ())
    )
    conf = tree.conf({"bad": m_bad, "p2": m_p2, "p3": m_p3})
    conf["helper"]["light"]["stateless"] = True
    root = tree.root_for("s-i05", "light")
    _enq(tree, "s-i05", "1.json")

    fake_agent.add_run(json.dumps({"p2": "ok", "p3": "ok"}))
    assert _cli.batch(root, conf) is False
    st1 = tree.read_state(root)
    assert st1 is not None and set(st1["handled_plugins"]) == {"p2", "p3"}

    conf2 = tree.conf({"p2": m_p2, "p3": m_p3})
    conf2["helper"]["light"]["stateless"] = True
    fail_pre[0] = True
    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf2) is True
    assert tree.queue_files(root) == []


def test_i06_empty_prompt_sibling_does_not_leak_into_state_on_non_partial_retain(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    p1_fail = [True]
    p3_fail = [True]

    m1 = plugin.register(
        Plugin(
            lambda _c: "P1",
            lambda _c: (
                (_ for _ in ()).throw(RuntimeError("p1 boom")) if p1_fail[0] else "p1"
            ),
            lambda _c, _r: (),
        )
    )
    m2 = plugin.register(Plugin(lambda _c: "P2", lambda _c: "p2", lambda _c, _r: ()))
    m3 = plugin.register(
        Plugin(
            lambda _c: "P3",
            lambda _c: (
                (_ for _ in ()).throw(RuntimeError("p3 boom")) if p3_fail[0] else None
            ),
            lambda _c, _r: (),
        )
    )
    conf = tree.conf({"p1": m1, "p2": m2, "p3": m3})
    root = tree.root_for("s-i06", "light")
    _enq(tree, "s-i06", "1.json")

    fake_agent.add_turn("p2-ok")
    assert _cli.batch(root, conf) is False
    st1 = tree.read_state(root)
    assert st1 is not None and st1["handled_plugins"] == ["p2"]

    p1_fail[0] = False
    p3_fail[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn("", status="error")
    assert _cli.batch(root, conf) is False
    st2 = tree.read_state(root)
    assert st2 is not None and st2["handled_plugins"] == ["p2"]


def test_i08_prior_crash_resets_talk_and_mark_line_at_checkpoint_before_dead_letter(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock.set(1_000_000.0)
    seen_lines: list[int] = []
    mod = plugin.register(
        Plugin(
            lambda _c: "PRE_I08",
            lambda c: (
                (seen_lines.append(c.cursor.last_seen_line), "go")[1]
                if c.cursor is not None
                else "go"
            ),
            lambda _c, _r: (),
        )
    )
    conf = tree.conf({"p": mod}, workspace="transcript")
    tx = tree.write_transcript("i08.jsonl", ["L1", "L2"])
    root = tree.root_for("s-i08", "light")

    fake_agent.add_turn("ok1", next_sid="crashed-sid")
    _enq(tree, "s-i08", "1.json", tx)
    assert _cli.batch(root, conf) is True
    st1 = tree.read_state(root)
    assert st1 is not None and st1["talk"]["resume_id"] == "crashed-sid"
    assert st1["mark"]["line"] == 2

    tree.append_transcript(tx, ["L3"])
    _enq(tree, "s-i08", "2.json", tx)
    real_read = _batch.read_transcript
    kill_active = [True]

    def _maybe_kill(p: Path) -> Any:
        if kill_active[0]:
            raise _SimulatedKill("hard crash after checkpoint")
        return real_read(p)

    monkeypatch.setattr(_batch, "read_transcript", _maybe_kill)

    with pytest.raises(_SimulatedKill):
        _cli.batch(root, conf)
    st_k1 = tree.read_state(root)
    assert st_k1 is not None and st_k1["crashes"] == {"2.json": 1}

    # Attempt 2 sees prior_crash and resets talk + mark.line right at the checkpoint.
    with pytest.raises(_SimulatedKill):
        _cli.batch(root, conf)
    st_k2 = tree.read_state(root)
    assert st_k2 is not None and st_k2["crashes"] == {"2.json": 2}
    assert st_k2["talk"] is None and st_k2["mark"]["line"] == 0

    with pytest.raises(_SimulatedKill):
        _cli.batch(root, conf)

    kill_active[0] = False
    assert _cli.batch(root, conf) is False
    assert tree.dead_files(root) == ["2.dead"]
    st_dead = tree.read_state(root)
    assert st_dead is not None and st_dead["crashes"] == {}
    assert st_dead["talk"] is None and st_dead["mark"]["line"] == 0

    _enq(tree, "s-i08", "3.json", tx)
    fake_agent.add_turn("fresh-ok", next_sid="fresh-sid")
    assert _cli.batch(root, conf) is True
    assert fake_agent.session_turns[-1]["resume_id"] is None
    assert seen_lines[-1] == 0 and "PRE_I08" in fake_agent.session_turns[-1]["prompt"]


@pytest.mark.parametrize("partial", ["absent", "dropped", "other"])
def test_idle_commit_keeps_seen_only_without_a_partial_turn(
    tree: Any, clock: Any, plugin: Any, fake_agent: Any, partial: str
) -> None:
    prompts = iter(["go", None])
    mod = plugin.register(
        Plugin(lambda c: "pre", lambda c: next(prompts), lambda c, r: ())
    )
    conf = tree.conf({"p": mod}, workspace="transcript")
    tx = tree.write_transcript("partial.jsonl", ["first"])
    root = tree.root_for("partial", "light")
    _enq(tree, "partial", "1.json", tx)
    fake_agent.add_turn("ok", next_sid="sid")
    assert _cli.batch(root, conf)
    saved = tree.read_state(root)
    assert saved["mark"]["line"] == 1
    assert saved["talk"] is not None
    clock.advance(10)
    tree.append_transcript(tx, ["second"])
    _enq(tree, "partial", "2.json", tx)
    if partial != "absent":
        saved["handled_for"] = ["2.json"]
        saved["partial_tries"] = 1
        saved["partial_turn"] = {
            "ran_at": clock.now,
            "talk": None if partial == "dropped" else saved["talk"],
            "seen": {**saved["mark"], "path": "another.jsonl"},
        }
        tree.write_state(root, saved)
    assert _cli.batch(root, conf)
    state = Root(root).load()
    assert state["mark"]["committed_line"] == 2
    assert state["mark"]["line"] == (1 if partial == "absent" else 0)
    assert (state["talk"] is None) == (partial == "dropped")
    assert "partial_turn" not in state
