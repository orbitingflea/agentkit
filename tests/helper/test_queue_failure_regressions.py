"""Regression tests for locking, crash preservation, plugin errors, and dead-lettering."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _cli, _config
from agentkit.helper._root import Root


def test_dekker_lost_wakeup_when_hook_arrives_before_unlock(
    tree: Any,
    fake_agent: Any,
    spawner: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hook arriving after batch() defers but before Root.lock releases is still drained."""
    handled: list[list[str]] = []
    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: (handled.append([e["id"] for e in c.events]), "go")[1],
            lambda c, r: (),
        )
    )
    conf = tree.conf({"p": mod}, workspace="transcript")
    fake_agent.add_turn("ok", context_tokens=10)
    fake_agent.add_turn("ok", context_tokens=10)

    tx = tree.tmp / "tx.jsonl"
    tx.write_text("{}\n", encoding="utf-8")
    root = tree.root_for("sess-reg", "light")
    tree.enqueue(
        "sess-reg",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx), id="first-ready"),
        name="100.1.aaaaaaaa.json",
    )

    real_lock = Root.lock
    armed = True

    @contextmanager
    def _lock_inject(self: Root) -> Any:
        nonlocal armed
        with real_lock(self) as got:
            yield got
            if got and armed:
                armed = False
                _cli.hook(
                    tree.event(
                        session_id="sess-reg", transcript_path=str(tx), id="late-ready"
                    ),
                    conf,
                )

    monkeypatch.setattr(Root, "lock", _lock_inject)
    _cli.run(root, conf)

    assert spawner.roots == []
    assert handled == [["first-ready"], ["late-ready"]]
    assert tree.queue_files(root) == []


def test_defer_preserves_crashes_for_g3_and_max_tries(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    """Deferred runs keep prior crash counts so G3 and MAX_TRIES still trigger."""
    clock.set(1_000_000.0)
    seen_lines: list[int] = []
    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: (
                (seen_lines.append(c.cursor.last_seen_line), "go")[1]
                if c.cursor is not None
                else None
            ),
            lambda c, r: (),
        )
    )
    conf = tree.conf(
        {"p": mod},
        workspace="transcript",
        when=[{"events": ["Stop"]}, {"events": ["PromptSubmit"]}],
    )
    fake_agent.add_turn("ok", context_tokens=10)

    root = tree.root_for("s-defer", "light")
    tx = tree.tmp / "tx.jsonl"
    fp = hashlib.sha256(
        json.dumps(
            [conf["helper"]["light"], {}, str(tx.parent), [], "pre"], sort_keys=True
        ).encode()
    ).hexdigest()
    tree.enqueue(
        "s-defer",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="100.1.aaaaaaaa.json",
    )
    tree.write_state(
        root,
        {
            "talk": {
                "fingerprint": fp,
                "resume_id": "surviving-sid",
                "turns": 2,
                "at": clock.now,
            },
            "mark": {"ran_at": 0.0, "fail_at": 0.0, "size_bytes": 0, "line": 7},
            "posted": {},
            "crashes": {"100.1.aaaaaaaa.json": 1},
        },
    )

    # Missing transcript retains WITHOUT clearing prior crashes.
    _cli.run(root, conf)
    st_mid = tree.read_state(root)
    assert st_mid["crashes"] == {"100.1.aaaaaaaa.json": 1}
    assert st_mid["retry_at"] == clock.now + _config.RETRY_S
    assert fake_agent.session_turns == []

    # Trailing PromptSubmit without transcript_path does not mask earlier transcript_path.
    tx.write_text("{}\n" * 10, encoding="utf-8")
    tree.enqueue(
        "s-defer",
        "light",
        tree.event(session_id="sess-reg", event="PromptSubmit", prompt="hi"),
        name="200.1.bbbbbbbb.json",
    )
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, conf)
    assert [t["resume_id"] for t in fake_agent.session_turns] == [None]
    assert seen_lines == [0]
    assert tree.queue_files(root) == []


@pytest.mark.parametrize("failure", ["import", "preamble", "prompt"])
def test_plugin_load_preamble_and_prompt_errors_retain_batch_and_cursor(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Plugin import/preamble/prompt errors back off and retain queue instead of skipping."""
    clock.set(1_000_000.0)
    broken = [False]
    seen: list[int] = []

    def _preamble(ctx: Any) -> str:
        if broken[0] and failure == "preamble":
            raise OSError("transient preamble error")
        return "pre"

    def _prompt(ctx: Any) -> str:
        if broken[0] and failure == "prompt":
            raise OSError("transient prompt error")
        seen.append(ctx.cursor.last_seen_line)
        return "go"

    mod_name = plugin.register(
        Plugin(_preamble, _prompt, lambda c, r: ()), name=f"reg_err_{failure}"
    )
    fake_agent.add_turn("ok", next_sid="sid-1", context_tokens=10)
    fake_agent.add_turn("ok", context_tokens=10)
    conf = tree.conf({"p": mod_name}, workspace="transcript")
    root = tree.root_for("s-err", "light")
    tx = tree.tmp / "t.jsonl"

    tx.write_text("{}\n" * 10, encoding="utf-8")
    tree.enqueue(
        "s-err",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="1.1.aaaaaaaa.json",
    )
    _cli.run(root, conf)

    tx.write_text("{}\n" * 20, encoding="utf-8")
    tree.enqueue(
        "s-err",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="2.1.bbbbbbbb.json",
    )
    clock.advance(120.0)
    broken[0] = True
    if failure == "import":
        monkeypatch.setitem(sys.modules, mod_name, None)
    _cli.run(root, conf)

    st = tree.read_state(root)
    assert len(tree.queue_files(root)) == 1
    assert st["mark"]["line"] == 10
    assert st["retry_at"] == clock.now + _config.RETRY_S

    broken[0] = False
    plugin.register(Plugin(_preamble, _prompt, lambda c, r: ()), name=mod_name)
    tx.write_text("{}\n" * 25, encoding="utf-8")
    tree.enqueue(
        "s-err",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="3.1.cccccccc.json",
    )
    clock.advance(120.0)
    _cli.run(root, conf)

    assert seen == [0, 10]
    assert [t["resume_id"] for t in fake_agent.session_turns] == [None, "sid-1"]
    assert tree.queue_files(root) == []


def test_long_failing_turn_stamps_completion_time_backoff(
    tree: Any, fake_agent: Any, clock: Any, spawner: Any, plugin: Any
) -> None:
    """A failing turn lasting > RETRY_S gets a full 60s backoff from completion time."""
    clock.set(1_000_000.0)
    mod = plugin.register(Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()))
    conf = tree.conf({"p": mod})

    def _mid_turn() -> None:
        clock.advance(40.0)
        _cli.hook(tree.event(session_id="sess-reg", id="mid-turn"), conf)
        clock.advance(35.0)

    fake_agent.add_turn("", status="timeout", context_tokens=10, on_turn=_mid_turn)
    _cli.hook(tree.event(session_id="sess-reg", id="e-1"), conf)
    assert len(spawner.roots) == 1
    root = spawner.calls.pop()[0]

    _cli.run(root, conf)
    st = tree.read_state(root)
    assert len(fake_agent.session_turns) == 1
    assert st["retry_at"] == 1_000_075.0 + _config.RETRY_S

    # Immediate hook after completion admits without spawning during backoff.
    _cli.hook(tree.event(session_id="sess-reg", id="e-2"), conf)
    assert spawner.roots == []


@pytest.mark.parametrize(
    "mode", ["unreadable_transcript", "non_string_transcript_path"]
)
def test_poison_root_dead_letters_and_does_not_abort_orphan_sweep(
    tree: Any, fake_agent: Any, clock: Any, spawner: Any, plugin: Any, mode: str
) -> None:
    """Poison transcript paths never abort cross-root orphan sweep and dead-letter cleanly."""
    clock.set(1_000_000.0)
    delivered: list[str] = []
    mod_name = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: (delivered.extend(e["session_id"] for e in c.events), "go")[1],
            lambda c, r: (),
        ),
        name=f"reg_sweep_{mode}",
    )
    tree.write_config(
        '[helper.light]\nworkspace = "transcript"\nlaunch = { model = "m" }\n'
        'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        f'[plugin.p]\nentry = "{mod_name}"\nhelper = "light"\n'
    )
    fake_agent.add_turn("ok", context_tokens=10)

    root_a, root_b, root_c = (
        tree.state_root / k / "light" for k in ("aaaa", "bbbb", "cccc")
    )
    for r in (root_a, root_b, root_c):
        (r / "queue").mkdir(parents=True)

    tx_ok = tree.tmp / "ok.jsonl"
    tx_ok.write_text("{}\n", encoding="utf-8")
    tx_bad: Path | None = None
    if mode == "unreadable_transcript":
        bad_path = Path(tree.tmp) / "bad.jsonl"
        bad_path.write_text("{}\n", encoding="utf-8")
        bad_path.chmod(0o000)
        tx_bad = bad_path
        bad_tp: Any = str(bad_path)
    else:
        bad_tp = 123

    (root_b / "queue" / "1.1.bbbbbbbb.json").write_text(
        json.dumps(tree.event(session_id="orphan-b", transcript_path=bad_tp)),
        encoding="utf-8",
    )
    (root_c / "queue" / "1.1.cccccccc.json").write_text(
        json.dumps(tree.event(session_id="orphan-c", transcript_path=str(tx_ok))),
        encoding="utf-8",
    )

    try:
        assert _cli.entrypoint(["run", str(root_a)]) == 0
        assert spawner.roots == []
        assert _cli.entrypoint(["sweep"]) == 0
        assert spawner.roots == [root_b, root_c]
        while spawner.calls:
            assert _cli.entrypoint(["run", str(spawner.calls.pop(0)[0])]) == 0
        if mode == "unreadable_transcript":
            # Retained under TTL until BATCH_TTL_S elapses, then dead-lettered cleanly.
            assert tree.dead_files(root_b) == []
            clock.advance(_config.BATCH_TTL_S + 1.0)
            assert _cli.entrypoint(["run", str(root_b)]) == 0
    finally:
        if tx_bad is not None:
            tx_bad.chmod(0o600)

    assert delivered == ["orphan-c"]
    assert tree.queue_files(root_c) == []
    assert tree.dead_files(root_b) == ["1.1.bbbbbbbb.dead"]
    assert tree.queue_files(root_b) == []


def test_deterministic_failure_dead_letters_and_no_transcript_path_does_not_grow(
    tree: Any, fake_agent: Any, clock: Any, spawner: Any, plugin: Any
) -> None:
    """Handled failures dead-letter after TTL; missing transcript_path does not pile up."""
    clock.set(1_800_000_000.0)
    turns_by_sid: list[str] = []

    def _prompt(ctx: Any) -> str:
        turns_by_sid.append(ctx.events[-1]["session_id"])
        return "go"

    def _handle(ctx: Any, rec: Any) -> tuple[Post, ...]:
        if ctx.events[-1]["session_id"] == "sess-A":
            raise ValueError("deterministic failure")
        return ()

    mod = plugin.register(Plugin(lambda c: "pre", _prompt, _handle))
    tree.write_config(
        '[helper.light]\nworkspace = "empty"\nlaunch = { model = "m" }\n'
        'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        f'[plugin.p]\nentry = "{mod}"\nhelper = "light"\n'
    )
    conf = tree.conf({"p": mod})
    root_a = tree.root_for("sess-A", "light")
    q_file = tree.enqueue(
        "sess-A", "light", tree.event(session_id="sess-A"), name="1.1.aaaaaaaa.json"
    )
    os.utime(q_file, (clock.now, clock.now))

    # Step 1: initial failure records first_fail; sess-B still runs unblocked.
    clock.advance(61.0)
    _cli.hook(tree.event(session_id="sess-B", id="b-0"), conf)
    assert _cli.entrypoint(["sweep"]) == 0
    while spawner.calls:
        _cli.entrypoint(["run", str(spawner.calls.pop(0)[0])])
    assert turns_by_sid.count("sess-B") == 1
    assert turns_by_sid.count("sess-A") == 1
    assert tree.dead_files(root_a) == []

    # After BATCH_TTL_S, sess-A expires on next failure and stops retrying.
    clock.advance(_config.BATCH_TTL_S + 1.0)
    for i in range(1, 5):
        clock.advance(61.0)
        _cli.hook(tree.event(session_id="sess-B", id=f"b-{i}"), conf)
        assert _cli.entrypoint(["sweep"]) == 0
        while spawner.calls:
            _cli.entrypoint(["run", str(spawner.calls.pop(0)[0])])

    assert turns_by_sid.count("sess-B") == 5
    assert turns_by_sid.count("sess-A") == 2
    assert tree.dead_files(root_a) == ["1.1.aaaaaaaa.dead"]

    # workspace="transcript" receiving repeated events without transcript_path stays bounded at 0.
    tx_conf = tree.conf({"p": mod}, workspace="transcript", helper="tx")
    root_tx = tree.root_for("sess-no-tx", "tx")
    for i in range(20):
        _cli.hook(tree.event(session_id="sess-no-tx", id=f"e-{i}"), tx_conf)
        while spawner.calls:
            _cli.run(spawner.calls.pop()[0], tx_conf)
    assert tree.queue_files(root_tx) == []
