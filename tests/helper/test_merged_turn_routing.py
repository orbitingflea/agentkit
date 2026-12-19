"""Partial delivery receipt and multi-plugin merged-turn routing tests."""

from __future__ import annotations

from typing import Any

from agentkit.helper import Plugin, Post, _cli, _config


def test_g4_partial_delivery_commits_posted_per_delivery_and_calls_on_delivered(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    """Partial delivery failure commits already-sent keyed posts and skips double-delivery."""
    clock.set(1_000_000.0)
    inbox_log = tree.tmp / "inbox.log"
    fail_second = tree.tmp / "fail_second"
    fail_second.write_text("1", encoding="utf-8")
    inbox_script = tree.make_script(
        "inbox.py",
        f"import pathlib, sys\n"
        f"body = sys.stdin.read()\n"
        f"if body == 'msg-2' and pathlib.Path({str(fail_second)!r}).exists():\n"
        f"    sys.exit(1)\n"
        f"with open({str(inbox_log)!r}, 'a', encoding='utf-8') as f:\n"
        f"    f.write(body + '\\n')\n"
        f"print('/guard/' + body)\n",
    )
    callbacks: list[str] = []
    mod = plugin.register(
        Plugin(
            lambda ctx: "pre",
            lambda ctx: "go",
            lambda ctx, rec: (
                Post("msg-1", "k1", 3600.0, None, lambda: callbacks.append("cb-1")),
                Post("msg-2", "k2", 3600.0, None, lambda: callbacks.append("cb-2")),
            ),
        )
    )
    conf = tree.conf({"p": mod}, inbox_cmd=[str(inbox_script)])
    fake_agent.add_turn("ok", context_tokens=10)
    fake_agent.add_turn("ok", context_tokens=10)
    root = tree.root_for("s-g4", "light")
    tree.enqueue("s-g4", "light", tree.event(), name="1.1.aaaaaaaa.json")

    # Attempt 1: msg-1 succeeds and commits posted["p:k1"]; msg-2 fails.
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["msg-1"]
    assert callbacks == ["cb-1"]
    st1 = tree.read_state(root)
    assert "p:k1" in st1["posted"] and "p:k2" not in st1["posted"]
    assert st1["retry_at"] == clock.now + _config.RETRY_S
    assert len(tree.queue_files(root)) == 1

    # Attempt 2 after 61s with msg-2 fixed: msg-1 suppressed by cooldown, msg-2 delivered.
    fail_second.unlink()
    clock.advance(61.0)
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["msg-1", "msg-2"]
    assert callbacks == ["cb-1", "cb-2"]
    assert tree.queue_files(root) == []


def test_merged_turn_zero_one_and_multi_plugin_routing(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    """0 prompts skip free; 1 prompt passes raw; >=2 merge into one JSON-routed turn."""
    clock.set(1_000_000.0)
    mode: dict[str, str | None] = {"alpha": None, "beta": None}
    got_alpha: list[tuple[str, Any, Any]] = []
    got_beta: list[tuple[str, Any, Any]] = []
    seen_last_lines: list[tuple[str, int]] = []

    alpha = plugin.register(
        Plugin(
            preamble=lambda ctx: "ALPHA_RULES",
            prompt=lambda ctx: (
                (
                    seen_last_lines.append(("alpha", ctx.cursor.last_seen_line)),
                    mode["alpha"],
                )[1]
                if ctx.cursor is not None
                else None
            ),
            handle=lambda ctx, rec: (
                got_alpha.append(
                    (rec.reply, rec.status, getattr(rec, "duration_ms", None))
                ),
                (Post(f"a:{rec.reply}", "ka", 60.0),) if rec.reply else (),
            )[1],
            mcp_tools=("srv/b", "srv/a"),
        )
    )
    beta = plugin.register(
        Plugin(
            preamble=lambda ctx: "BETA_RULES",
            prompt=lambda ctx: (
                (
                    seen_last_lines.append(("beta", ctx.cursor.last_seen_line)),
                    mode["beta"],
                )[1]
                if ctx.cursor is not None
                else None
            ),
            handle=lambda ctx, rec: (
                got_beta.append(
                    (rec.reply, rec.status, getattr(rec, "duration_ms", None))
                ),
                (Post(f"b:{rec.reply}", "kb", 60.0),) if rec.reply else (),
            )[1],
            mcp_tools=("srv/c", "srv/a"),
        )
    )
    conf = tree.conf(
        {"alpha": alpha, "beta": beta},
        workspace="transcript",
        when=[{"events": ["Stop"], "every_s": 300}],
        inbox_cmd=inbox.cmd,
    )
    root = tree.root_for("s-merged", "light")
    tx = tree.tmp / "tx.jsonl"
    tx.write_text("{}\n{}\n{}\n", encoding="utf-8")

    # 1) Zero active prompts -> clean zero-cost skip!
    tree.enqueue(
        "s-merged",
        "light",
        tree.event(transcript_path=str(tx)),
        name="1.1.aaaaaaaa.json",
    )
    _cli.run(root, conf)
    assert fake_agent.session_turns == []
    st0 = tree.read_state(root)
    assert st0["mark"]["size_bytes"] == 9
    assert st0["mark"]["line"] == 0
    assert st0["mark"]["committed_line"] == 3
    assert st0["mark"].get("ran_at", 0) == 0 and st0["retry_at"] == 0.0
    assert tree.queue_files(root) == []

    # 2) One active prompt on a 2-plugin helper -> shared session opens with all bound
    # preambles, sends alpha's prompt, passes raw rec, and unions mcp_tools.
    mode["alpha"] = "check alpha"
    fake_agent.add_turn(
        "RAW_ALPHA", next_sid="sid-1", context_tokens=50, duration_ms=42
    )
    tree.enqueue(
        "s-merged",
        "light",
        tree.event(transcript_path=str(tx)),
        name="2.1.bbbbbbbb.json",
    )
    _cli.run(root, conf)
    t1 = fake_agent.session_turns[-1]
    assert t1["tools"] == ["srv/a", "srv/b", "srv/c"]
    assert t1["resume_id"] is None
    assert "[plugin:alpha]\nALPHA_RULES" in t1["prompt"]
    assert "[plugin:beta]\nBETA_RULES" in t1["prompt"]
    assert "[plugin:alpha]\ncheck alpha" in t1["prompt"]
    assert got_alpha == [("RAW_ALPHA", "ok", 42)]
    assert got_beta == []

    # 3) Two active prompts -> RESUMES same shared session (no thrash), ONE merged turn, fenced JSON.
    clock.advance(301.0)
    tx.write_text("{}\n" * 6, encoding="utf-8")
    mode["alpha"] = "check alpha 2"
    mode["beta"] = "check beta 2"
    fake_agent.add_turn(
        '```json\n{"alpha": {"nudge": "sync"}, "beta": "BETA_STR"}\n```',
        context_tokens=50,
        duration_ms=42,
    )
    tree.enqueue(
        "s-merged",
        "light",
        tree.event(transcript_path=str(tx)),
        name="3.1.cccccccc.json",
    )
    _cli.run(root, conf)
    assert len(fake_agent.session_turns) == 2
    t2 = fake_agent.session_turns[-1]
    assert t2["resume_id"] == "sid-1"
    assert seen_last_lines[-2:] == [("alpha", 3), ("beta", 3)]
    merged = t2["prompt"]
    assert "ALPHA_RULES" not in merged and "BETA_RULES" not in merged
    assert "[plugin:alpha]\ncheck alpha 2" in merged
    assert "[plugin:beta]\ncheck beta 2" in merged
    assert got_alpha[-1] == ('{"nudge": "sync"}', "ok", 42)
    assert got_beta[-1] == ("BETA_STR", "ok", 42)
    assert inbox.texts() == [
        "a:RAW_ALPHA",
        'a:{"nudge": "sync"}',
        "b:BETA_STR",
    ]

    # 3b) Resumed two-plugin turn reuses session without resending preamble.
    clock.advance(301.0)
    tx.write_text("{}\n" * 9, encoding="utf-8")
    fake_agent.add_turn(
        '{"alpha": "A3", "beta": ["b3"]}', context_tokens=50, duration_ms=42
    )
    tree.enqueue(
        "s-merged",
        "light",
        tree.event(transcript_path=str(tx)),
        name="3b.1.cdcdcdcd.json",
    )
    _cli.run(root, conf)
    t3 = fake_agent.session_turns[-1]
    assert t3["resume_id"] == "sid-1"
    assert seen_last_lines[-2:] == [("alpha", 6), ("beta", 6)]
    assert "ALPHA_RULES" not in t3["prompt"]
    assert "[plugin:alpha]\ncheck alpha 2" in t3["prompt"]
    assert got_alpha[-1] == ("A3", "ok", 42)
    assert got_beta[-1] == ('["b3"]', "ok", 42)

    # 4) Unparseable or zero-matched merged JSON -> transient retain; partial key commits handled plugin.
    for bad_reply in ("not json at all", "[1, 2]", '{"other": "none"}'):
        clock.advance(301.0)
        fake_agent.add_turn(bad_reply, context_tokens=50, duration_ms=42)
        tree.enqueue(
            "s-merged",
            "light",
            tree.event(transcript_path=str(tx)),
            name="4.1.dddddddd.json",
        )
        prev_alpha, prev_beta = len(got_alpha), len(got_beta)
        _cli.run(root, conf)
        assert len(got_alpha) == prev_alpha and len(got_beta) == prev_beta
        st_bad = tree.read_state(root)
        assert st_bad["retry_at"] == clock.now + _config.RETRY_S
        assert st_bad["crashes"] == {}
        assert len(tree.queue_files(root)) == 1

    clock.advance(301.0)
    fake_agent.add_turn('{"alpha": "only-alpha"}', context_tokens=50, duration_ms=42)
    prev_alpha, prev_beta = len(got_alpha), len(got_beta)
    _cli.run(root, conf)
    assert len(got_alpha) == prev_alpha + 1 and len(got_beta) == prev_beta
    assert got_alpha[-1] == ("only-alpha", "ok", 42)
    assert tree.queue_files(root) == ["4.1.dddddddd.json"]
    clock.advance(301.0)
    fake_agent.add_turn("beta-recovered", context_tokens=50, duration_ms=42)
    _cli.run(root, conf)
    assert len(got_alpha) == prev_alpha + 1 and len(got_beta) == prev_beta + 1
    assert got_beta[-1] == ("beta-recovered", "ok", 42)
    assert tree.queue_files(root) == []
