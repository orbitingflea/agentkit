"""Regression tests for shared session rotation, delivery dedup, cadence, and reply parsing."""

from __future__ import annotations

import json
from typing import Any

from agentkit.helper import Plugin, Post, _cli, _config


def test_multi_plugin_shared_session_resumes_across_subsets_and_rotates_pre_prompt(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    """Multi-plugin helper resumes one session across subset toggles and rotates before prompt()."""
    clock.set(1_000_000.0)
    ver = ["v1"]
    cursors: list[tuple[str, int, int]] = []

    def _p_a(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        cursors.append(("a", ctx.cursor.last_seen_line, ctx.cursor.total_lines))
        return "a-go" if ctx.cursor.total_lines > ctx.cursor.last_seen_line else None

    def _p_b(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        if ctx.events[-1]["event"] != "Stop":
            return None
        cursors.append(("b", ctx.cursor.last_seen_line, ctx.cursor.total_lines))
        return "b-go" if ctx.cursor.total_lines > ctx.cursor.last_seen_line else None

    ma = plugin.register(Plugin(lambda c: f"pre-a-{ver[0]}", _p_a, lambda c, r: ()))
    mb = plugin.register(Plugin(lambda c: f"pre-b-{ver[0]}", _p_b, lambda c, r: ()))
    for _ in range(6):
        fake_agent.add_turn(json.dumps({"a": "ok", "b": "ok"}), context_tokens=10)
    conf = tree.conf(
        {"a": ma, "b": mb},
        workspace="transcript",
        when=[{"events": ["PostTool", "Stop"]}],
    )
    root = tree.root_for("s-mp", "light")
    dir_a, dir_b = tree.tmp / "dir_a", tree.tmp / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    tx_a = dir_a / "s.jsonl"

    for i, ev_name in enumerate(["PostTool", "Stop", "PostTool", "Stop"], start=1):
        tx_a.write_text("{}\n" * (10 * i), encoding="utf-8")
        tree.enqueue(
            "s-mp",
            "light",
            tree.event(session_id="sess-reg", event=ev_name, transcript_path=str(tx_a)),
            name=f"{i}.1.aaaaaaa{i}.json",
        )
        clock.advance(61.0)
        _cli.run(root, conf)

    assert [t["resume_id"] for t in fake_agent.session_turns] == [
        None,
        "native-1",
        "native-1",
        "native-1",
    ]
    assert ["pre-a-v1" in t["prompt"] for t in fake_agent.session_turns] == [
        True,
        False,
        False,
        False,
    ]

    # Preamble change on same 40-line transcript rotates BEFORE prompt(), so delta plugins run.
    ver[0] = "v2"
    tree.enqueue(
        "s-mp",
        "light",
        tree.event(session_id="sess-reg", event="Stop", transcript_path=str(tx_a)),
        name="5.1.aaaaaaa5.json",
    )
    clock.advance(61.0)
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 5
    assert fake_agent.session_turns[-1]["resume_id"] is None
    assert cursors[-2:] == [("a", 0, 40), ("b", 0, 40)]

    # Transcript moved to dir_b with fewer lines (6 < 40) still rotates and runs.
    tx_b = dir_b / "s.jsonl"
    tx_b.write_text('{"msg":"hello"}\n' * 6, encoding="utf-8")
    tree.enqueue(
        "s-mp",
        "light",
        tree.event(session_id="sess-reg", event="Stop", transcript_path=str(tx_b)),
        name="6.1.aaaaaaa6.json",
    )
    clock.advance(61.0)
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 6
    assert fake_agent.session_turns[-1]["resume_id"] is None
    assert cursors[-2:] == [("a", 0, 6), ("b", 0, 6)]


def test_rotated_session_transient_failure_resets_stale_mark_line(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    """Transient failure on Turn 1 of a rotated session does not pair new talk with old mark.line."""
    clock.set(1_000_000.0)
    seen: list[tuple[int, int]] = []
    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: (
                (
                    seen.append((c.cursor.last_seen_line, c.cursor.total_lines)),
                    "go",
                )[1]
                if c.cursor and c.cursor.total_lines > c.cursor.last_seen_line
                else None
            ),
            lambda c, r: (Post("sent", "k1", 60.0),),
        )
    )
    conf = tree.conf({"p": mod}, workspace="transcript", inbox_cmd=inbox.cmd)
    root = tree.root_for("s-rot", "light")
    tx = tree.tmp / "tx.jsonl"
    tx.write_text("{}\n" * 10, encoding="utf-8")

    tree.enqueue(
        "s-rot",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="1.1.aaaaaaaa.json",
    )
    _cli.run(root, conf)

    clock.advance(_config.IDLE_S + 10.0)
    inbox.fail_next(1)
    tree.enqueue(
        "s-rot",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="2.1.bbbbbbbb.json",
    )
    _cli.run(root, conf)
    st_fail = tree.read_state(root)
    assert st_fail["mark"]["line"] == 0

    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, conf)
    assert seen == [(0, 10), (0, 10), (0, 10)]
    assert inbox.texts() == ["sent", "sent"]
    assert tree.queue_files(root) == []


def test_due_fires_when_transcript_shrinks_without_growth_bytes(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    """Rules without growth_bytes stay due when transcript shrinks (e.g. retry after compaction)."""
    clock.set(1_000_000.0)
    fake_agent.add_turn("ok", status="ok", context_tokens=1)
    fake_agent.add_turn("ok", status="error", context_tokens=1)
    fake_agent.add_turn("ok", status="ok", context_tokens=1)
    mod = plugin.register(Plugin(lambda c: "pre", lambda c: "go", lambda c, r: ()))
    conf = tree.conf({"p": mod}, workspace="transcript")
    root = tree.root_for("s-shrink", "light")
    tx = tree.tmp / "tx.jsonl"
    tx.write_text("{}\n" * 6, encoding="utf-8")
    tree.enqueue(
        "s-shrink",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="1.1.aaaaaaaa.json",
    )
    _cli.run(root, conf)

    tx.write_text("{}\n" * 8, encoding="utf-8")
    tree.enqueue(
        "s-shrink",
        "light",
        tree.event(session_id="sess-reg", transcript_path=str(tx)),
        name="2.1.bbbbbbbb.json",
    )
    _cli.run(root, conf)

    tx.write_text("{}\n" * 3, encoding="utf-8")
    clock.advance(61.0)
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 3
    assert tree.queue_files(root) == []
