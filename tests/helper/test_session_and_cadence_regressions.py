"""Regression tests for shared session rotation, delivery dedup, cadence, and reply parsing."""

from __future__ import annotations

import json
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _cli, _config, _reply
from agentkit.helper._root import Root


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


@pytest.mark.parametrize("cooldown_s", [0.0, 60.0])
def test_partial_delivery_dedups_keyed_posts_with_zero_or_short_cooldown(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any, cooldown_s: float
) -> None:
    """Keyed posts already sent in a failed batch are not re-delivered on retry."""
    clock.set(1_000_000.0)
    inbox_log = tree.tmp / "inbox.log"
    fail_second = tree.tmp / "fail_second"
    fail_second.write_text("1", encoding="utf-8")
    inbox_script = tree.make_script(
        "inbox.py",
        f"import pathlib, sys\nb = sys.stdin.read()\n"
        f"if b == 'msg-2' and pathlib.Path({str(fail_second)!r}).exists(): sys.exit(1)\n"
        f"open({str(inbox_log)!r}, 'a').write(b + '\\n')\nprint('/g/' + b)\n",
    )
    callbacks: list[str] = []
    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: "go",
            lambda c, r: (
                Post("msg-1", "k1", cooldown_s, 30.0, lambda: callbacks.append("c1")),
                Post("msg-2", "k2", cooldown_s, None, lambda: callbacks.append("c2")),
            ),
        )
    )
    conf = tree.conf({"p": mod}, inbox_cmd=[str(inbox_script)])
    root = tree.root_for("s-pd", "light")
    tree.enqueue(
        "s-pd", "light", tree.event(session_id="sess-reg"), name="1.1.aaaaaaaa.json"
    )

    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["msg-1"]
    assert callbacks == ["c1"]

    fail_second.unlink()
    clock.advance(61.0)
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["msg-1", "msg-2"]
    assert callbacks == ["c1", "c2"]
    assert tree.queue_files(root) == []

    # A subsequent fresh batch delivers normally once the prior batch committed.
    clock.advance(61.0)
    tree.enqueue(
        "s-pd", "light", tree.event(session_id="sess-reg"), name="2.1.bbbbbbbb.json"
    )
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == [
        "msg-1",
        "msg-2",
        "msg-1",
        "msg-2",
    ]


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
    cfg = {
        "launches": ["t3-thread"],
        "when": [{"events": ["Stop"]}, {"events": ["PostTool"], "growth_bytes": 100}],
    }
    assert _cli.due(cfg, tree.event(event="Stop"), {"size_bytes": 5000}, 100) is True
    assert _cli.due(cfg, tree.event(event="Stop"), {"size_bytes": 5000}, 0) is True
    assert (
        _cli.due(cfg, tree.event(event="PostTool"), {"size_bytes": 5000}, 5050) is False
    )
    assert (
        _cli.due(cfg, tree.event(event="PostTool"), {"size_bytes": 5000}, 5100) is True
    )

    # Retained failed Stop event still retries after transcript shrinks during backoff.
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


def test_parse_merged_reply_handles_inner_backticks_quad_fences_and_trailing_prose() -> (
    None
):
    """Merged reply parser decodes nested backticks, 4-backtick fences, and trailing prose."""
    obj = {
        "alpha": "Run this:\n```bash\nagentkit-task update t-1 --state done\n```",
        "beta": "OK",
    }
    raw = json.dumps(obj)
    assert _reply._parse_merged_reply(raw) == obj
    assert _reply._parse_merged_reply(f"```json\n{raw}\n```") == obj
    assert (
        _reply._parse_merged_reply(f"```json\n{json.dumps(obj, indent=2)}\n```") == obj
    )
    assert _reply._parse_merged_reply(f"````json\n{raw}\n````") == obj
    assert _reply._parse_merged_reply(f"{raw}\n\nBoth plugins are covered.") == obj
    assert (
        _reply._parse_merged_reply(f"Note {{not json}} then:\n```json\n{raw}\n```")
        == obj
    )
    assert _reply._parse_merged_reply("not json") is None
    assert _reply._parse_merged_reply("[1, 2]") is None
    assert _reply._parse_merged_reply('[{"alpha": "a", "beta": "b"}]') is None
    assert (
        _reply._parse_merged_reply('```json\n[{"alpha": "a", "beta": "b"}]\n```')
        is None
    )
    assert _reply._parse_merged_reply(
        'Here is the result: {"alpha": "a", "beta": "b"}'
    ) == {"alpha": "a", "beta": "b"}
    assert _reply._parse_merged_reply('Prose {"alpha": "a"} prose') == {"alpha": "a"}
    assert _reply._parse_merged_reply('{"alpha": "only"}') == {"alpha": "only"}
    assert _reply._parse_merged_reply(
        '{"alpha": "partial"}\nFinal: {"alpha": "a", "beta": "b"}', ("alpha", "beta")
    ) == {"alpha": "a", "beta": "b"}
    assert _reply._parse_merged_reply(
        '{"alpha": "partial"}\n```json\n{"alpha": "a", "beta": "b"}\n```',
        ("alpha", "beta"),
    ) == {"alpha": "a", "beta": "b"}
    assert _reply._parse_merged_reply('{"other": "x"}', ("alpha", "beta")) is None
    assert _reply._parse_merged_reply('{"alpha": "only"}', ("alpha", "beta")) == {
        "alpha": "only"
    }


def test_future_timestamp_clamp_does_not_slide_with_clock(
    tree: Any, clock: Any, spawner: Any
) -> None:
    """A persisted future retry_at resets to 0.0 instead of sliding forward on every load."""
    clock.set(1_800_000_000.0)
    conf = tree.conf({"p": "unused"})
    root = tree.root_for("sess-reg", "light")
    tree.write_state(root, {"retry_at": clock.now + 3600.0})

    clock.advance(61.0)
    assert Root(root).load()["retry_at"] == 0.0
    _cli.hook(tree.event(session_id="sess-reg", id="after-step-back"), conf)
    assert spawner.roots == [root]
