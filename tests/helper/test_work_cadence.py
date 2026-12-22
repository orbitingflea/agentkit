"""Token thresholds, idle sweeps, and successful work boundaries."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

from agentkit.agent import FileSessionTarget
from agentkit.agent._proc import ProcOutcome
from agentkit.helper import Plugin, _cli
from agentkit.helper._root import Root


@pytest.fixture
def work(tree: Any, plugin: Any, clock: Any, spawner: Any) -> Any:
    seen: list[tuple[int, int, int]] = []

    def prompt(ctx: Any) -> str:
        cur = ctx.cursor
        seen.append((cur.committed_line, cur.total_lines, cur.last_seen_line))
        return "inspect " + cur.delta

    mod = plugin.register(Plugin(lambda _: "setup", prompt, lambda *_: ()))
    tree.write_config(f"""
[helper.light]
workspace = "transcript"
launch = {{ model = "m" }}
launches = ["interactive-cli"]
when = [{{ events = ["PostTool", "Stop"] }}]
work_tokens = 30000
idle_s = 600
[plugin.p]
entry = "{mod}"
helper = "light"
""")
    tx = tree.write_transcript("session.jsonl", [])
    root = tree.root_for("sess-1", "light")

    def hook(event: str = "Stop") -> None:
        before = set(Root(root).queued())
        Root(root).enqueue(tree.event(event=event, transcript_path=str(tx)))
        assert not spawner.roots
        (queued,) = set(Root(root).queued()) - before
        for path in (tx, queued):
            os.utime(path, (clock.now, clock.now))

    def sweep(due: bool) -> None:
        assert _cli.entrypoint(["sweep"]) == 0
        before = len(seen)
        if spawner.roots:
            assert spawner.roots == [root]
            spawner.calls.clear()
            assert _cli.entrypoint(["run", str(root)]) == 0
        assert (len(seen) > before) == due

    return tx, root, hook, sweep, seen


def test_idle_restarts_on_activity_and_checks_once(
    work: Any, tree: Any, clock: Any, fake_agent: Any
) -> None:
    tx, root, hook, sweep, seen = work
    tree.append_transcript(tx, ["short"])
    hook()
    clock.advance(599)
    sweep(False)
    assert not Root(root).load()["mark"].get("committed_line")
    assert not Root(root).load()["crashes"]
    tree.append_transcript(tx, ["more"])
    hook("PostTool")
    clock.advance(599)
    sweep(False)
    clock.advance(1)
    sweep(True)
    assert seen == [(0, 2, 0)]
    hook()
    clock.advance(601)
    sweep(False)
    assert not tree.queue_files(root)
    assert len(fake_agent.session_turns) == 1


@pytest.mark.parametrize(
    "record",
    [
        {
            "type": "response_item",
            "payload": {"type": "function_call_output", "output": "a" * 119996},
        },
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "content": "a" * 119996}]},
        },
        {"type": "PLANNER_RESPONSE", "thinking": "汉" * 29999},
    ],
    ids=["codex", "claude", "agy"],
)
def test_counts_before_trace_projection(
    work: Any, tree: Any, fake_agent: Any, clock: Any, record: dict[str, Any]
) -> None:
    tx, root, hook, sweep, seen = work
    tree.append_transcript(tx, [{"type": "event_msg", "payload": "x" * 150000}, record])
    hook("PostTool")
    sweep(False)
    tree.append_transcript(tx, ["abcd"])
    hook("PostTool")
    sweep(True)
    assert seen == [(0, 3, 0)]
    clock.advance(600)
    sweep(False)
    assert not tree.queue_files(root)


def test_drain_whole_lines_and_retry_without_advancing(
    work: Any, tree: Any, clock: Any, fake_agent: Any
) -> None:
    tx, root, hook, sweep, seen = work
    tree.append_transcript(tx, ["a" * 120000, "b" * 120004, "tail"])
    fake_agent.add_turn("ok")
    fake_agent.add_turn(status="error")
    hook()
    sweep(True)
    assert seen == [(0, 1, 0), (1, 2, 1)]
    assert Root(root).load()["mark"]["committed_line"] == 1
    sweep(False)
    clock.advance(61)
    sweep(True)
    assert seen[-1] == (1, 2, 1)
    assert Root(root).load()["mark"]["committed_line"] == 2
    assert tree.queue_files(root)
    clock.advance(539)
    sweep(True)
    assert seen[-1] == (2, 3, 2)
    assert not tree.queue_files(root)


def test_incomplete_record_and_replacement(
    work: Any, tree: Any, clock: Any, fake_agent: Any
) -> None:
    tx, root, hook, sweep, seen = work
    tree.append_transcript(tx, ["first"])
    with tx.open("a") as stream:
        stream.write('{"role":"user","content":"second"}')
    hook()
    clock.advance(600)
    sweep(True)
    assert seen == [(0, 1, 0)]
    assert tree.queue_files(root)
    with tx.open("a") as stream:
        stream.write("\n")
    os.utime(tx, (clock.now, clock.now))
    sweep(False)
    clock.advance(600)
    sweep(True)
    assert seen[-1] == (1, 2, 1)
    fresh: Path = tree.write_transcript("replacement.jsonl", ["x", "y", "z" * 120000])
    fresh.replace(tx)
    hook()
    sweep(True)
    assert seen[-1] == (0, 3, 0)
    assert fake_agent.session_turns[-1]["resume_id"] is None


def test_rotation_and_event_during_turn(
    work: Any, tree: Any, clock: Any, fake_agent: Any
) -> None:
    tx, root, hook, sweep, seen = work
    tree.append_transcript(tx, ["a" * 120000])

    def append() -> None:
        clock.advance(1)
        tree.append_transcript(tx, ["tail"])
        hook()

    fake_agent.add_turn("ok", on_turn=append, context_tokens=200000)
    hook("PostTool")
    sweep(True)
    assert seen == [(0, 1, 0)]
    clock.advance(600)
    sweep(True)
    assert seen == [(0, 1, 0), (1, 2, 1)]
    assert "tail" in fake_agent.session_turns[-1]["prompt"]
    assert "a" * 100 not in fake_agent.session_turns[-1]["prompt"]
    assert not tree.queue_files(root)


def test_stop_before_transcript_flush(
    work: Any, tree: Any, clock: Any, fake_agent: Any
) -> None:
    tx, root, hook, sweep, seen = work
    hook()
    sweep(False)
    clock.advance(1)
    tree.append_transcript(tx, ["final answer"])
    os.utime(tx, (clock.now, clock.now))
    clock.advance(599)
    sweep(False)
    clock.advance(1)
    sweep(True)
    assert seen == [(0, 1, 0)]
    assert not tree.queue_files(root)


def test_control_does_not_count_but_full_arguments_do(
    work: Any, tree: Any, fake_agent: Any, clock: Any
) -> None:
    tx, root, hook, sweep, seen = work
    control = {"type": "user", "isMeta": True, "message": {"content": "x" * 120000}}
    tree.append_transcript(tx, [control, "ok"])
    hook()
    sweep(False)
    call = {"type": "tool_use", "name": "Write", "input": {"content": "x" * 120000}}
    tree.append_transcript(tx, [{"type": "assistant", "message": {"content": [call]}}])
    hook("PostTool")
    sweep(True)
    assert seen == [(0, 3, 0)]
    clock.advance(600)
    sweep(False)
    assert not tree.queue_files(root)


@pytest.mark.parametrize("event", ["Stop", "PostTool"])
def test_threshold_keeps_late_write_for_idle(
    work: Any, tree: Any, clock: Any, fake_agent: Any, event: str
) -> None:
    tx, root, hook, sweep, seen = work
    tree.append_transcript(tx, ["x" * 120000])
    hook(event)
    sweep(True)
    assert seen == [(0, 1, 0)]
    tree.append_transcript(tx, ["final"])
    os.utime(tx, (clock.now, clock.now))
    clock.advance(600)
    sweep(True)
    assert seen[-1] == (1, 2, 1)
    assert not tree.queue_files(root)


def test_t3_waits_for_voice_and_delivers_only_finalized_text(
    tree: Any, plugin: Any, fake_agent: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        {
            "position": 0,
            "itemId": "voice",
            "kind": "user",
            "text": "pending",
            "status": "completed",
            "finalized": False,
        }
    ]

    def show(command: list[str], **_kw: Any) -> ProcOutcome:
        assert "thread" in command and "trace" in command
        after = int(command[command.index("--after-position") + 1])
        page = {
            "thread": {"threadId": "thread"},
            "hasMore": False,
            "items": items[after + 1 :],
        }
        return ProcOutcome(0, json.dumps(page).encode(), b"", False, False)

    serve_t3(monkeypatch, show)

    def prompt(ctx: Any) -> str:
        assert ctx.cursor is not None
        return ctx.cursor.delta + ctx.events[0].get("prompt", "")

    mod = plugin.register(Plugin(lambda c: "pre", prompt, lambda *_: ()))
    conf = tree.conf({"p": mod}, workspace="empty")
    native = tree.write_transcript("native.jsonl", ["native text"])
    root = tree.root_for("voice", "light")
    ev = tree.event(
        session_id="voice",
        launch="t3-thread",
        t3_thread_id="thread",
        transcript_path=str(native),
        event="PromptSubmit",
        prompt="[Voice](t3-context://v1/file/audio)",
    )
    tree.enqueue("voice", "light", ev, name="1.json")
    assert not _cli.batch(root, conf)
    assert tree.queue_files(root) == ["1.json"]
    assert not fake_agent.session_turns
    assert "cursor" not in Root(root).load()["mark"]
    items[0].update(finalized=True, text="typed and transcribed")
    assert _cli.batch(root, conf)
    assert not tree.queue_files(root)
    assert tree.read_state(root)["mark"]["size_bytes"] == native.stat().st_size
    assert fake_agent.session_turns[0]["prompt"] == "pre\n\nUser: typed and transcribed"
    items.append(dict(items[0], position=1, itemId="next", text="next message"))
    tree.enqueue("voice", "light", ev, name="2.json")
    assert _cli.batch(root, conf)
    assert fake_agent.session_turns[1]["prompt"] == "User: next message"
    assert tree.read_state(root)["mark"]["cursor"] == {"kind": "t3", "position": 1}


def test_empty_read_of_a_changing_file_keeps_its_event(
    work: Any, tree: Any, clock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, root, hook, sweep, _ = work
    hook()
    clock.advance(600)
    read_tail = FileSessionTarget.read_tail
    with monkeypatch.context() as patch:
        patch.setattr(
            FileSessionTarget,
            "read_tail",
            lambda self, **options: replace(read_tail(self, **options), has_more=True),
        )
        sweep(False)
    assert tree.queue_files(root)
    sweep(False)
    assert not tree.queue_files(root)


def test_delta_tells_how_many_entries_are_missing(
    work: Any, tree: Any, fake_agent: Any
) -> None:
    tx, _, hook, sweep, _ = work
    tree.append_transcript(tx, [*(f"m{i}" for i in range(501)), "a" * 120000])
    hook()
    sweep(True)
    prompt = fake_agent.session_turns[-1]["prompt"]
    assert "(at least 2 earlier entries are not shown)" in prompt
