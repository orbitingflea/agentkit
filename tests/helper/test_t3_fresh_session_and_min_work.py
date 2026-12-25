"""T3 session-rotation bookmark sharing, scheduled_fresh isolation, and min_work_tokens."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

from agentkit.agent import FileSessionTarget
from agentkit.agent._proc import ProcOutcome
from agentkit.helper import Plugin, Post, _cli
from agentkit.helper._transcript import read_snapshot

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _helper_hook_bin() -> str:
    built = _REPO_ROOT / "hooks-rs/target/release/agentkit-hooks-runner"
    hook_bin = str(built) if built.is_file() else shutil.which("agentkit-hooks-runner")
    assert hook_bin is not None
    return hook_bin


def test_t3_session_rotation_reuses_thread_cursor_without_replay(
    tree: Any,
    plugin: Any,
    clock: Any,
    spawner: Any,
    fake_agent: Any,
    inbox: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook_bin = _helper_hook_bin()
    real_t3 = tree.tmp / "t3-real"
    real_t3.mkdir()
    link_t3 = tree.tmp / "t3-link"
    link_t3.symlink_to(real_t3)
    monkeypatch.setenv("T3CODE_BASE_DIR", str(link_t3))

    thread_id = "mcp:launch:session-rotation-replay-test"
    items: list[dict[str, Any]] = [
        {
            "position": 0,
            "itemId": "i0",
            "kind": "user",
            "text": "tick-1 " + ("x" * 120000),
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 1,
            "itemId": "i1",
            "kind": "assistant",
            "text": "tick-1-reply " + ("y" * 120000),
            "status": "completed",
            "finalized": True,
        },
    ]
    after_positions: list[int] = []

    def show(command: list[str], **_kw: Any) -> ProcOutcome:
        after = int(command[command.index("--after-position") + 1])
        after_positions.append(after)
        page = {
            "thread": {"threadId": thread_id},
            "hasMore": False,
            "items": [it for it in items if it["position"] > after],
        }
        return ProcOutcome(0, json.dumps(page).encode(), b"", False, False)

    serve_t3(monkeypatch, show)

    seen: list[tuple[int, int, str]] = []

    def prompt(ctx: Any) -> str:
        cur = ctx.cursor
        assert cur is not None
        seen.append((cur.committed_line, cur.total_lines, cur.delta))
        return "review " + cur.delta

    def handle(ctx: Any, _rec: Any) -> tuple[Post, ...]:
        return (Post(f"nudge-{ctx.events[-1]['session_id']}", key=f"k-{len(seen)}"),)

    mod = plugin.register(Plugin(lambda _: "setup", prompt, handle))
    tree.write_config(f"""
inbox_cmd = {json.dumps(inbox.cmd)}
[helper.watch]
workspace = "transcript"
launch = {{ model = "m" }}
launches = ["t3-thread"]
when = [{{ events = ["PostTool", "Stop"] }}]
work_tokens = 30000
idle_s = 600
[plugin.p]
entry = "{mod}"
helper = "watch"
""")

    hook_env = {
        "HOME": str(tree.home),
        "XDG_CONFIG_HOME": str(tree.config_home),
        "XDG_STATE_HOME": str(tree.state_home),
        "XDG_DATA_HOME": str(tree.data_home),
        "T3CODE_BASE_DIR": str(link_t3),
        "PATH": "/nonexistent",
    }

    def fire_hook(ev: dict[str, Any]) -> None:
        res = subprocess.run(
            [hook_bin, "agentkit-helper-hook"],
            input=json.dumps(ev),
            capture_output=True,
            text=True,
            env=hook_env,
            check=False,
        )
        assert res.returncode == 0 and res.stdout == ""
        for queued in tree.state_root.glob("*/watch/queue/*.json"):
            os.utime(queued, (clock.now, clock.now))

    def drain() -> None:
        assert _cli.entrypoint(["sweep"]) == 0
        roots = list(spawner.roots)
        spawner.calls.clear()
        assert len(roots) == 1
        assert _cli.entrypoint(["run", str(roots[0])]) == 0

    raw_tok_link = json.dumps(
        {"b": str(link_t3), "t": thread_id}, separators=(",", ":")
    ).encode()
    tok_link = "agentkit:t3:v1:" + base64.urlsafe_b64encode(raw_tok_link).decode(
        "ascii"
    ).rstrip("=")
    raw_tok_real = json.dumps(
        {"b": str(real_t3.resolve()), "t": thread_id}, separators=(",", ":")
    ).encode()
    tok_real = "agentkit:t3:v1:" + base64.urlsafe_b64encode(raw_tok_real).decode(
        "ascii"
    ).rstrip("=")

    fire_hook(
        tree.event(
            session_id="provider-sid-1",
            launch="t3-thread",
            t3_thread_id=thread_id,
            inbox_target=tok_link,
            event="Stop",
        )
    )
    clock.advance(601)
    drain()
    assert len(fake_agent.session_turns) == 2
    assert [(c, t) for c, t, _ in seen] == [(0, 1), (1, 2)]

    items.append(
        {
            "position": 2,
            "itemId": "i2",
            "kind": "user",
            "text": "tick-2-only",
            "status": "completed",
            "finalized": True,
        }
    )
    after_positions.clear()
    fire_hook(
        tree.event(
            session_id="provider-sid-2",
            launch="t3-thread",
            t3_thread_id=thread_id,
            inbox_target=tok_real,
            event="Stop",
        )
    )
    clock.advance(601)
    drain()
    assert len(fake_agent.session_turns) == 3
    assert seen[-1][:2] == (2, 3)
    assert "tick-2-only" in seen[-1][2]
    assert "tick-1" not in seen[-1][2]
    assert after_positions and min(after_positions) >= 1
    assert inbox.records()[-1]["args"] == [tok_real, "-"]
    t3_roots = [
        p / "watch"
        for p in tree.state_root.iterdir()
        if p.name.startswith("t3-") and (p / "watch").is_dir()
    ]
    assert len(t3_roots) == 1
    assert tree.read_state(t3_roots[0])["mark"]["size_session"] == "provider-sid-2"


def test_min_work_tokens_and_t3_fresh_session_isolation(
    tree: Any,
    plugin: Any,
    clock: Any,
    spawner: Any,
    fake_agent: Any,
    inbox: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hook_bin = _helper_hook_bin()
    t3_base = tree.tmp / "t3-fresh-base"
    t3_base.mkdir()
    monkeypatch.setenv("T3CODE_BASE_DIR", str(t3_base))

    thread_id = "thr-watch"
    runs_items: dict[str, list[dict[str, Any]]] = {
        "run:prior": [
            {
                "position": 0,
                "itemId": "prior-0",
                "kind": "assistant",
                "text": "prior-run " + ("z" * 160000),
                "status": "completed",
                "finalized": True,
            }
        ],
    }
    seen_run_ids: list[str] = []

    def show_run(command: list[str], **_kw: Any) -> ProcOutcome:
        assert "--run-id" in command, f"scheduled_fresh must pass --run-id: {command}"
        run_id = command[command.index("--run-id") + 1]
        seen_run_ids.append(run_id)
        after = int(command[command.index("--after-position") + 1])
        page = {
            "thread": {"threadId": thread_id},
            "hasMore": False,
            "items": [
                it for it in runs_items.get(run_id, []) if it["position"] > after
            ],
        }
        return ProcOutcome(0, json.dumps(page).encode(), b"", False, False)

    serve_t3(monkeypatch, show_run)

    seen: list[tuple[str, int, int, str]] = []

    def prompt(ctx: Any) -> str:
        cur = ctx.cursor
        assert cur is not None
        seen.append(
            (
                ctx.events[-1]["session_id"],
                cur.committed_line,
                cur.total_lines,
                cur.delta,
            )
        )
        return "review " + cur.delta

    def handle(_ctx: Any, _rec: Any) -> tuple[Post, ...]:
        return (Post("nudge", key=f"k-{len(seen)}"),)

    mod = plugin.register(Plugin(lambda _: "setup", prompt, handle))
    tree.write_config(f"""
inbox_cmd = {json.dumps(inbox.cmd)}
[helper.watch]
workspace = "transcript"
launch = {{ model = "m" }}
launches = ["interactive-cli", "t3-thread"]
when = [{{ events = ["PostTool", "Stop"] }}]
work_tokens = 30000
min_work_tokens = 10000
idle_s = 600
[plugin.p]
entry = "{mod}"
helper = "watch"
""")

    hook_env = {
        "HOME": str(tree.home),
        "XDG_CONFIG_HOME": str(tree.config_home),
        "XDG_STATE_HOME": str(tree.state_home),
        "XDG_DATA_HOME": str(tree.data_home),
        "T3CODE_BASE_DIR": str(t3_base),
        "PATH": "/nonexistent",
    }

    def fire_hook(ev: dict[str, Any], tx_path: Path | None = None) -> None:
        res = subprocess.run(
            [hook_bin, "agentkit-helper-hook"],
            input=json.dumps(ev),
            capture_output=True,
            text=True,
            env=hook_env,
            check=False,
        )
        assert res.returncode == 0 and res.stdout == ""
        if tx_path is not None:
            os.utime(tx_path, (clock.now, clock.now))
        for queued in tree.state_root.glob("*/watch/queue/*.json"):
            os.utime(queued, (clock.now, clock.now))

    def sweep_all() -> None:
        assert _cli.entrypoint(["sweep"]) == 0
        roots = list(spawner.roots)
        spawner.calls.clear()
        for root in roots:
            assert _cli.entrypoint(["run", str(root)]) == 0

    cont_tx = tree.write_transcript("cont.jsonl", ["a" * 16000])
    cont_ev = tree.event(
        session_id="cont-1",
        launch="interactive-cli",
        transcript_path=str(cont_tx),
        event="Stop",
    )
    fire_hook(cont_ev, cont_tx)
    clock.advance(601)
    sweep_all()
    assert not fake_agent.session_turns
    assert not tree.queue_files(tree.root_for("cont-1", "watch"))

    tree.append_transcript(cont_tx, ["b" * 28000])
    fire_hook(cont_ev, cont_tx)
    clock.advance(601)
    sweep_all()
    assert len(fake_agent.session_turns) == 1
    assert seen[-1][:3] == ("cont-1", 0, 2)

    tree.append_transcript(cont_tx, ["tail-short"])
    fire_hook(cont_ev, cont_tx)
    clock.advance(601)
    sweep_all()
    assert len(fake_agent.session_turns) == 2
    assert seen[-1][:3] == ("cont-1", 2, 3)

    for i in range(1, 4):
        run_id = f"run:fresh-{i}"
        runs_items[run_id] = [
            {
                "position": 0,
                "itemId": f"f{i}-prompt",
                "kind": "control",
                "text": "scheduled prompt " + ("p" * 20000),
                "status": "completed",
                "finalized": True,
            },
            {
                "position": 1,
                "itemId": f"f{i}-tool",
                "kind": "tool_call",
                "toolName": "bash",
                "args": {"command": "echo " + ("c" * 12000)},
                "status": "completed",
                "finalized": True,
            },
        ]
        tx_i = tree.write_transcript(
            f"fresh-{i}.jsonl", [f"short-{i} " + ("x" * 200000)]
        )
        ev_i = tree.event(
            session_id=f"fresh-{i}",
            launch="t3-thread",
            t3_thread_id=thread_id,
            t3_base_dir=str(t3_base),
            t3_run_id=run_id,
            scheduled_fresh=True,
            transcript_path=str(tx_i),
            event="Stop",
        )
        fire_hook(ev_i, tx_i)
        clock.advance(601)
        sweep_all()
        assert not tree.queue_files(tree.root_for(f"fresh-{i}", "watch"))
    assert len(fake_agent.session_turns) == 2
    assert set(seen_run_ids) == {"run:fresh-1", "run:fresh-2", "run:fresh-3"}

    runs_items["run:fresh-long"] = [
        {
            "position": 0,
            "itemId": "fl-0",
            "kind": "assistant",
            "text": "long-fresh " + ("d" * 44000),
            "status": "completed",
            "finalized": True,
        }
    ]
    long_ev = tree.event(
        session_id="fresh-long",
        launch="t3-thread",
        t3_thread_id=thread_id,
        t3_base_dir=str(t3_base),
        t3_run_id="run:fresh-long",
        scheduled_fresh=True,
        event="Stop",
    )
    fire_hook(long_ev)
    clock.advance(601)
    sweep_all()
    assert len(fake_agent.session_turns) == 3
    assert seen[-1][:3] == ("fresh-long", 0, 1)
    assert "long-fresh" in seen[-1][3]
    assert "prior-run" not in seen[-1][3]
    assert inbox.records()[-1]["args"] == ["fresh-long", "-"]

    runs_items["run:pending-short"] = [
        {
            "position": 0,
            "itemId": "ps-0",
            "kind": "assistant",
            "text": "short " + ("e" * 12000),
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 1,
            "itemId": "ps-1",
            "kind": "assistant",
            "text": "unfinished",
            "status": "in_progress",
            "finalized": False,
        },
    ]
    ev_pending = tree.event(
        session_id="pending-short",
        launch="t3-thread",
        t3_thread_id=thread_id,
        t3_base_dir=str(t3_base),
        t3_run_id="run:pending-short",
        scheduled_fresh=True,
        event="Stop",
    )
    fire_hook(ev_pending)
    clock.advance(601)
    sweep_all()
    assert len(fake_agent.session_turns) == 3
    assert tree.queue_files(tree.root_for("pending-short", "watch"))

    ev_no_run = tree.event(
        session_id="fresh-no-run",
        launch="t3-thread",
        t3_thread_id=thread_id,
        t3_base_dir=str(t3_base),
        scheduled_fresh=True,
        event="Stop",
    )
    fire_hook(ev_no_run)
    clock.advance(601)
    no_run_root = tree.root_for("fresh-no-run", "watch")
    with caplog.at_level("WARNING"):
        assert _cli.entrypoint(["run", str(no_run_root)]) == 0
    assert len(fake_agent.session_turns) == 3
    assert not tree.queue_files(no_run_root)
    assert "missing t3_run_id" in caplog.text

    tx_val = tree.write_transcript("val.jsonl", ["hi"])
    ev_val = tree.event(transcript_path=str(tx_val))
    target_val = FileSessionTarget.from_input(tx_val)
    for bad_cfg in (
        {"min_work_tokens": 100},
        {"work_tokens": 1000, "idle_s": 60, "min_work_tokens": 0},
        {"work_tokens": 1000, "idle_s": 60, "min_work_tokens": True},
        {"work_tokens": 1000, "idle_s": 60, "min_work_tokens": 1001},
    ):
        with pytest.raises(ValueError, match="min_work_tokens"):
            read_snapshot(target_val, {}, bad_cfg, tx_val, ev_val, clock.now)
