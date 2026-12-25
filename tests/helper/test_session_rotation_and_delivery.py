"""Session rotation, usage limits, per-plugin fault isolation, and delivery tests."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, State, _batch, _cli, _config


def test_cursor_resets_on_fresh_idle_and_fingerprint_rotation(
    tree: Any, fake_agent: Any, plugin: Any
) -> None:
    seen_cursors: list[tuple[int, int, int]] = []
    preamble_ver = ["v1"]
    plugin_rot = Plugin(
        preamble=lambda ctx: preamble_ver[0],
        prompt=lambda ctx: (
            (
                seen_cursors.append(
                    (
                        ctx.cursor.total_lines,
                        ctx.cursor.size_bytes,
                        ctx.cursor.last_seen_line,
                    )
                ),
                "check",
            )[1]
            if ctx.cursor
            else None
        ),
        handle=lambda ctx, rec: (),
        mcp_tools=("srv/a",),
    )
    mod = plugin.register(plugin_rot)
    conf = tree.conf({"p": mod}, workspace="transcript")
    root = tree.root_for("s-rot", "light")

    dir_a, dir_b = tree.tmp / "dir_a", tree.tmp / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    tx_a = dir_a / "s.jsonl"
    tx_a.write_text("{}\n{}\n{}", encoding="utf-8")

    def enqueue_and_run(tx: Path) -> None:
        tree.enqueue(
            "s-rot",
            "light",
            tree.event(transcript_path=str(tx)),
            name=f"{len(seen_cursors)}.json",
        )
        _cli.run(root, conf)

    def last_turn() -> tuple[str | None, str]:
        t = fake_agent.session_turns[-1]
        return t["resume_id"], t["prompt"]

    enqueue_and_run(tx_a)
    assert seen_cursors[-1] == (2, len("{}\n{}\n{}"), 0)
    assert last_turn() == (None, "v1\n\ncheck")

    tx_a.write_text("{}\n" * 10, encoding="utf-8")
    enqueue_and_run(tx_a)
    assert seen_cursors[-1] == (10, 30, 2)
    assert last_turn() == ("native-1", "check")

    st = tree.read_state(root)
    assert st is not None
    st["talk"]["at"] -= _config.IDLE_S + 10
    tree.write_state(root, st)
    enqueue_and_run(tx_a)
    assert seen_cursors[-1] == (10, 30, 0)
    assert last_turn() == (None, "v1\n\ncheck")

    preamble_ver[0] = "v2"
    enqueue_and_run(tx_a)
    assert seen_cursors[-1] == (10, 30, 0)
    assert last_turn() == (None, "v2\n\ncheck")

    tx_b = dir_b / "s.jsonl"
    tx_b.write_text("{}\n" * 12, encoding="utf-8")
    enqueue_and_run(tx_b)
    assert seen_cursors[-1] == (12, 36, 0)
    assert last_turn() == (None, "v2\n\ncheck")

    plugin.register(plugin_rot._replace(mcp_tools=("srv/b",)), name=mod)
    enqueue_and_run(tx_b)
    assert seen_cursors[-1] == (12, 36, 0)
    assert last_turn() == (None, "v2\n\ncheck")


def test_codex_none_context_tokens_error_and_session_invalid_rotation(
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
            preamble=lambda ctx: "pre",
            prompt=lambda ctx: (
                (seen_lines.append(ctx.cursor.last_seen_line), "go")[1]
                if ctx.cursor
                else None
            ),
            handle=lambda ctx, rec: (),
        )
    )
    conf = tree.conf({"p": mod}, workspace="transcript")
    fake_agent.add_turn(
        status="ok",
        context_tokens=None,
        cache_read_tokens=_config.MAX_CONTEXT + 1,
        next_sid="codex-1",
    )
    fake_agent.add_turn(status="ok", context_tokens=5_000, next_sid="codex-2")
    fake_agent.add_turn(
        status="error",
        context_tokens=None,
        cache_read_tokens=None,
        next_sid="codex-2",
    )
    fake_agent.add_turn(
        status="error", context_tokens=None, cache_read_tokens=None, next_sid=None
    )
    fake_agent.add_turn(status="ok", context_tokens=5_000, next_sid="codex-3")
    fake_agent.add_turn(status="ok", context_tokens=10_000)
    fake_agent.add_turn(status="ok", context_tokens=10_000)

    root = tree.root_for("s-usage", "light")
    tx = tree.tmp / "t.jsonl"
    tx.write_text("{}\n" * 5, encoding="utf-8")

    def step(n: int) -> dict[str, Any]:
        tree.enqueue(
            "s-usage", "light", tree.event(transcript_path=str(tx)), name=f"{n}.json"
        )
        _cli.run(root, conf)
        st = tree.read_state(root)
        assert st is not None
        return st

    st1 = step(1)
    assert st1["talk"] is None and st1["mark"]["size_bytes"] == 15

    tx.write_text("{}\n" * 8, encoding="utf-8")
    st2 = step(2)
    assert seen_lines[-1] == 0 and st2["talk"]["resume_id"] == "codex-2"
    assert st2["mark"]["line"] == 8

    tx.write_text("{}\n" * 11, encoding="utf-8")
    st3 = step(3)
    assert seen_lines[-1] == 8 and st3["talk"]["resume_id"] == "codex-2"
    assert st3["mark"]["line"] == 8
    assert st3["retry_at"] == clock.now + _config.RETRY_S
    assert "fail_at" not in st3["mark"]
    assert len(tree.queue_files(root)) == 1

    clock.advance(_config.RETRY_S + 1)
    st4 = step(4)
    assert st4["talk"] is None
    assert len(tree.queue_files(root)) == 2

    clock.advance(_config.RETRY_S + 1)
    st5 = step(5)
    last = fake_agent.session_turns[-1]
    assert seen_lines[-1] == 0 and (last["resume_id"], last["prompt"]) == (
        None,
        "pre\n\ngo",
    )
    assert st5["talk"]["resume_id"] == "codex-3"
    assert st5["retry_at"] == 0.0
    assert tree.queue_files(root) == []

    monkeypatch.setattr(_config, "MAX_TURNS", 2)
    assert step(6)["talk"] is None
    st7 = step(7)
    assert seen_lines[-1] == 0 and st7["talk"]["turns"] == 1


def test_per_plugin_fault_isolation_preserves_siblings_and_state(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)

    def boom(msg: str) -> Any:
        raise RuntimeError(msg)

    bad_pre = plugin.register(
        Plugin(lambda ctx: boom("pre"), lambda ctx: "x", lambda ctx, rec: ())
    )
    bad_run = plugin.register(
        Plugin(lambda ctx: "pre", lambda ctx: boom("prompt"), lambda ctx, rec: ())
    )
    good = plugin.register(
        Plugin(
            lambda ctx: "good-pre",
            lambda ctx: "good-turn",
            lambda ctx, rec: (Post("hello-good", "k1", 60.0),),
        )
    )
    conf = tree.conf(
        {
            "missing": "no_such_module_xyz",
            "bad_pre": bad_pre,
            "bad_run": bad_run,
            "good": good,
        },
        inbox_cmd=inbox.cmd,
    )
    root = tree.root_for("s-iso", "light")
    tree.enqueue("s-iso", "light", tree.event(), name="1.json")

    _cli.run(root, conf)

    assert inbox.texts() == ["hello-good"]
    st = tree.read_state(root)
    assert st is not None
    assert st["talk"] is None and "good:k1" in st["posted"]
    assert st["handled_plugins"] == ["good"]
    for _ in range(_config.MAX_TRIES - 1):
        clock.advance(_config.RETRY_S + 1.0)
        _cli.run(root, conf)
    assert inbox.texts() == ["hello-good"]
    assert tree.queue_files(root) == []


def test_failed_delivery_repeats_the_same_turn_of_a_conversation(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    mod = plugin.register(
        Plugin(lambda ctx: "pre", lambda ctx: "go", lambda ctx, rec: (Post(rec.reply),))
    )
    conf = tree.conf({"p": mod}, workspace="transcript", inbox_cmd=inbox.cmd)
    tx = tree.write_transcript("tx-fail.jsonl", ["L1"])
    ev = tree.event(session_id="s-fail", transcript_path=str(tx))
    root = tree.root_for("s-fail", "light")
    for reply in ("first", "second", "second again"):
        fake_agent.add_turn(reply, next_sid="sid-1")

    tree.enqueue("s-fail", "light", ev, name="1.json")
    _cli.run(root, conf)
    before = tree.read_state(root)

    clock.advance(5.0)
    tree.append_transcript(tx, ["L2"])
    tree.enqueue("s-fail", "light", ev, name="2.json")
    inbox.fail_next(1)
    _cli.run(root, conf)
    failed = tree.read_state(root)
    assert failed["mark"] == before["mark"] and failed["talk"] == before["talk"]
    assert "partial_turn" not in failed
    assert tree.queue_files(root) == ["2.json"]

    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, conf)
    _, second, again = fake_agent.session_turns
    assert again == second and second["resume_id"] == "sid-1"
    assert inbox.texts() == ["first", "second again"]
    after = tree.read_state(root)
    assert after["mark"]["ran_at"] == clock.now and after["talk"]["turns"] == 2


def test_deliver_wake_flag_cooldown_and_failed_inbox_retry(
    tree: Any, inbox: Any
) -> None:
    inbox.fail_next(1)
    conf = {"inbox_cmd": inbox.cmd}
    state: State = {
        "talk": None,
        "mark": {},
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }
    ev = tree.event(launch="headless-cli", session_id="s-del")
    delivered_cb: list[str] = []
    post = Post(
        "ping",
        "k",
        cooldown_s=600.0,
        wake_after_s=120.0,
        on_delivered=lambda: delivered_cb.append("ok"),
    )

    with pytest.raises(subprocess.CalledProcessError):
        _batch.deliver_post(post, "p:k", ev, state, conf)
    assert "p:k" not in state["posted"] and inbox.records() == []
    assert delivered_cb == []

    _batch.deliver_post(post, "p:k", ev, state, conf)
    assert "p:k" in state["posted"]
    assert delivered_cb == ["ok"]

    _batch.deliver_post(post, "p:k", ev, state, conf)
    assert delivered_cb == ["ok"]

    _batch.deliver_post(Post("zero", "k0", wake_after_s=0.0), "p:k0", ev, state, conf)
    _batch.deliver_post(Post("plain", "k2", wake_after_s=None), "p:k2", ev, state, conf)

    assert inbox.records() == [
        {"args": ["--wake-after-seconds", "120.0", "s-del", "-"], "text": "ping"},
        {"args": ["--wake-after-seconds", "0.0", "s-del", "-"], "text": "zero"},
        {"args": ["s-del", "-"], "text": "plain"},
    ]
