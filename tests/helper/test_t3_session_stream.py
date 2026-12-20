"""End-to-end tests for agentkit.helper reading live T3 and file session streams."""

from __future__ import annotations

import base64
import datetime
import json
import os
import tomllib
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import T3SessionTarget, _view
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._sub_scope import T3_TOKEN_PREFIX
from agentkit.helper import Plugin, Post, _cli, _config
from agentkit.helper._root import Root


def _t3_token(base_dir: Path, thread_id: str) -> str:
    raw = json.dumps(
        {"b": str(base_dir), "t": thread_id}, separators=(",", ":")
    ).encode()
    enc = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{T3_TOKEN_PREFIX}{enc}"


def _mock_t3(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any],
    *,
    fail: list[bool] | None = None,
) -> list[list[str]]:
    cmds: list[list[str]] = []

    def _fake_run(
        cmd: list[str],
        *,
        stdin: bytes = b"",
        env: dict[str, str] | None = None,
        timeout_seconds: float = 0.0,
    ) -> ProcOutcome:
        cmds.append(list(cmd))
        if fail and fail[0]:
            return ProcOutcome(
                returncode=1,
                stdout=b"",
                stderr=b"t3 server unreachable",
                timed_out=False,
                memory_exceeded=False,
            )
        return ProcOutcome(
            returncode=0,
            stdout=json.dumps(state).encode("utf-8"),
            stderr=b"",
            timed_out=False,
            memory_exceeded=False,
        )

    monkeypatch.setattr(_view, "run_process", _fake_run)
    return cmds


def test_t3_voice_watermark_hold_then_finalize_and_decoy_never_read(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    inbox: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t3_dir = tree.tmp / "t3-base"
    t3_dir.mkdir()
    decoy = tree.write_transcript("decoy.jsonl", ["DECOY_NATIVE_PLACEHOLDER"])
    seen: list[tuple[Any, int, int, int, str]] = []

    def _prompt(ctx: Any) -> str:
        assert ctx.cursor is not None
        seen.append(
            (
                ctx.cursor.target,
                ctx.cursor.total_lines,
                ctx.cursor.last_seen_line,
                ctx.cursor.committed_line,
                ctx.cursor.delta,
            )
        )
        return f"inspect:\n{ctx.cursor.delta}"

    mod = plugin.register(
        Plugin(
            lambda _c: "PRE_T3",
            _prompt,
            lambda _c, r: (Post(f"ack:{r.reply}", "k1"),),
        )
    )
    conf = tree.conf(
        {"p": mod},
        workspace="transcript",
        launches=["t3-thread"],
        inbox_cmd=inbox.cmd,
    )
    token = _t3_token(t3_dir, "thr-voice-1")
    root = tree.root_for("sess-t3", "light")
    ev = tree.event(
        launch="t3-thread",
        session_id="sess-t3",
        inbox_target=token,
        t3_thread_id="thr-voice-1",
        transcript_path=str(decoy),
    )

    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "v0",
                "kind": "user",
                "text": "[Voice transcribing...]",
                "ts": "2026-12-20T10:00:00Z",
                "status": "completed",
                "finalized": False,
            }
        ]
    }
    _mock_t3(monkeypatch, t3_state)

    tree.enqueue("sess-t3", "light", ev, name="1.json")
    _cli.run(root, conf)
    assert seen == []
    assert fake_agent.session_turns == []
    assert tree.queue_files(root) == ["1.json"]
    st_wait = tree.read_state(root)
    assert st_wait is not None
    assert st_wait["crashes"] == {}
    assert st_wait["retry_at"] == 0.0

    t3_state["items"] = [
        {
            "position": 0,
            "itemId": "v0",
            "kind": "user",
            "text": "Switch helper reads to the unified session stream.",
            "ts": "2026-12-20T10:00:05Z",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 1,
            "itemId": "a1",
            "kind": "assistant",
            "text": "Working on the unified helper stream.",
            "ts": "2026-12-20T10:00:10Z",
            "status": "completed",
            "finalized": True,
        },
    ]
    fake_agent.add_turn("first")
    _cli.run(root, conf)
    expected_target = T3SessionTarget(thread_id="thr-voice-1", base_dir=str(t3_dir))
    assert len(seen) == 1
    assert seen[0][0] == expected_target
    assert seen[0][1:4] == (2, 0, 0)
    assert "Switch helper reads to the unified session stream." in seen[0][4]
    assert "DECOY_NATIVE_PLACEHOLDER" not in seen[0][4]
    assert tree.queue_files(root) == []
    st1 = tree.read_state(root)
    assert st1 is not None
    assert st1["mark"]["target"] == expected_target.to_dict()
    assert st1["mark"]["cursor"] == {"kind": "t3", "position": 1}
    assert st1["mark"]["line"] == 2
    assert inbox.records()[0]["args"] == [token, "-"]

    t3_state["items"].extend(
        [
            {
                "position": 2,
                "itemId": "v2",
                "kind": "user",
                "text": "Also check task nudges.",
                "ts": "2026-12-20T10:01:00Z",
                "status": "completed",
                "finalized": True,
            },
            {
                "position": 3,
                "itemId": "v3",
                "kind": "user",
                "text": "[Voice transcribing...]",
                "ts": "2026-12-20T10:01:05Z",
                "status": "completed",
                "finalized": False,
            },
        ]
    )
    tree.enqueue("sess-t3", "light", ev, name="2.json")
    _cli.run(root, conf)
    assert len(seen) == 1
    assert tree.queue_files(root) == ["2.json"]

    t3_state["items"][3] = {
        "position": 3,
        "itemId": "v3",
        "kind": "user",
        "text": "Verify post-merge checks too.",
        "ts": "2026-12-20T10:01:12Z",
        "status": "completed",
        "finalized": True,
    }
    fake_agent.add_turn("second")
    _cli.run(root, conf)
    assert len(seen) == 2
    assert seen[1][1:4] == (4, 2, 2)
    assert (
        seen[1][4]
        == "User: Also check task nudges.\nUser: Verify post-merge checks too."
    )
    assert tree.queue_files(root) == []


def test_t3_work_tokens_cadence_and_idle_flush(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    spawner: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t3_dir = tree.tmp / "t3-cadence"
    t3_dir.mkdir()
    seen: list[tuple[int, int, str]] = []

    def _prompt(ctx: Any) -> str:
        assert ctx.cursor is not None
        seen.append(
            (ctx.cursor.committed_line, ctx.cursor.total_lines, ctx.cursor.delta)
        )
        return "go"

    mod = plugin.register(Plugin(lambda _c: "pre", _prompt, lambda *_: ()))
    tree.write_config(f"""
[helper.light]
workspace = "transcript"
launch = {{ model = "m" }}
launches = ["t3-thread"]
when = [{{ events = ["PostTool", "Stop"] }}]
work_tokens = 30000
idle_s = 600
[plugin.p]
entry = "{mod}"
helper = "light"
""")
    conf = tomllib.loads(tree.conf_path.read_text("utf-8"))
    token = _t3_token(t3_dir, "thr-work")
    root = tree.root_for("sess-work", "light")
    iso_now = datetime.datetime.fromtimestamp(clock.now, tz=datetime.UTC).isoformat()
    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "m0",
                "kind": "user",
                "text": "a" * 120_000,
                "ts": iso_now,
                "status": "completed",
                "finalized": True,
            },
            {
                "position": 5,
                "itemId": "m5",
                "kind": "user",
                "text": "short voice follow-up",
                "ts": iso_now,
                "status": "completed",
                "finalized": True,
            },
        ]
    }
    _mock_t3(monkeypatch, t3_state)

    ev = tree.event(
        launch="t3-thread",
        session_id="sess-work",
        inbox_target=token,
        t3_thread_id="thr-work",
    )
    _cli.hook(ev, conf)
    assert spawner.roots == []
    for qf in Root(root).queued():
        os.utime(qf, (clock.now, clock.now))

    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(seen) == 1
    assert seen[0][:2] == (0, 1)
    assert tree.queue_files(root)

    clock.advance(599)
    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(seen) == 1

    clock.advance(1)
    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(seen) == 2
    assert seen[1] == (1, 6, "User: short voice follow-up")
    assert tree.queue_files(root) == []


def test_t3_unreachable_retains_without_local_fallback_and_read_files_uses_empty_dir(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t3_dir = tree.tmp / "t3-err"
    t3_dir.mkdir()
    decoy = tree.write_transcript("decoy.jsonl", ["NEVER_READ_DECOY"])
    mod = plugin.register(Plugin(lambda _c: "pre", lambda _c: "go", lambda *_: ()))
    conf = tree.conf({"p": mod}, workspace="transcript", launches=["t3-thread"])
    conf["helper"]["light"]["read_files"] = True

    fail_flag = [True]
    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "m0",
                "kind": "user",
                "text": "Live T3 voice text",
                "ts": "2026-12-20T10:00:00Z",
                "status": "completed",
                "finalized": True,
            }
        ]
    }
    _mock_t3(monkeypatch, t3_state, fail=fail_flag)

    token = _t3_token(t3_dir, "thr-err")
    root = tree.root_for("sess-err", "light")
    ev = tree.event(
        launch="t3-thread",
        session_id="sess-err",
        inbox_target=token,
        t3_thread_id="thr-err",
        transcript_path=str(decoy),
    )
    tree.enqueue("sess-err", "light", ev, name="1.json")
    assert _cli.batch(root, conf) is False
    assert fake_agent.session_turns == []
    assert tree.queue_files(root) == ["1.json"]

    fail_flag[0] = False
    clock.advance(61)
    assert _cli.batch(root, conf) is True
    assert fake_agent.session_cwds == [tree.state_root / "empty"]
    assert len(fake_agent.session_turns) == 1


def test_file_session_incremental_watermark_beyond_500_lines(
    tree: Any,
    fake_agent: Any,
    plugin: Any,
) -> None:
    seen: list[tuple[int, int, str]] = []

    def _prompt(ctx: Any) -> str:
        assert ctx.cursor is not None
        seen.append(
            (
                ctx.cursor.total_lines,
                ctx.cursor.last_seen_line,
                ctx.cursor.delta,
            )
        )
        return "go"

    mod = plugin.register(Plugin(lambda _c: "pre", _prompt, lambda *_: ()))
    conf = tree.conf({"p": mod}, workspace="transcript")
    tx = tree.tmp / "big_session.jsonl"
    pad = "q" * 4500
    with tx.open("w", encoding="utf-8") as fh:
        for i in range(1, 651):
            fh.write(
                json.dumps({"role": "user", "content": f"turn-{i:04d} {pad}"}) + "\n"
            )
    size1 = tx.stat().st_size
    assert size1 > 2_500_000

    root = tree.root_for("sess-big", "light")
    ev = tree.event(session_id="sess-big", transcript_path=str(tx))
    tree.enqueue("sess-big", "light", ev, name="1.json")
    assert _cli.batch(root, conf) is True
    assert seen[-1][:2] == (650, 0)
    assert "turn-0650" in seen[-1][2]
    assert Root(root).load()["mark"]["cursor"]["byte_offset"] == size1

    tree.append_transcript(
        tx,
        [
            {"role": "user", "content": "fresh-651"},
            {"role": "assistant", "content": "fresh-652"},
        ],
    )
    size2 = tx.stat().st_size
    tree.enqueue("sess-big", "light", ev, name="2.json")
    assert _cli.batch(root, conf) is True
    assert seen[-1] == (652, 650, "User: fresh-651\nAssistant: fresh-652")
    assert Root(root).load()["mark"]["cursor"]["byte_offset"] == size2


def test_t3_task_helper_plugin_receives_voice_transcript_e2e(
    tree: Any,
    fake_agent: Any,
    inbox: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t3_dir = tree.tmp / "t3-task"
    t3_dir.mkdir()
    decoy = tree.write_transcript("decoy-task.jsonl", ["DECOY_TASK_TEXT"])
    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "t0",
                "kind": "user",
                "text": "Create a task card for migrating helper streams.",
                "ts": "2026-12-20T10:00:00Z",
                "status": "completed",
                "finalized": True,
            }
        ]
    }
    _mock_t3(monkeypatch, t3_state)

    tree.write_config(
        f"inbox_cmd = {json.dumps(inbox.cmd)}\n"
        '[helper.light]\nworkspace = "transcript"\nread_files = false\n'
        'launch = { model = "m" }\nlaunches = ["t3-thread"]\n'
        'when = [{ events = ["Stop"] }]\n'
        '[plugin.task]\nentry = "agentkit.task.helper_plugin"\nhelper = "light"\n'
    )
    fake_agent.add_turn(json.dumps({"nudge": "missing_card"}))
    token = _t3_token(t3_dir, "thr-task-1")
    root = tree.root_for("sess-task", "light")
    tree.enqueue(
        "sess-task",
        "light",
        tree.event(
            launch="t3-thread",
            session_id="sess-task",
            inbox_target=token,
            t3_thread_id="thr-task-1",
            transcript_path=str(decoy),
        ),
        name="1.json",
    )

    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(fake_agent.session_turns) == 1
    sent_prompt = fake_agent.session_turns[0]["prompt"]
    assert "Create a task card for migrating helper streams." in sent_prompt
    assert "DECOY_TASK_TEXT" not in sent_prompt
    assert len(inbox.records()) == 1
    assert inbox.records()[0]["args"] == [token, "-"]


def test_t3_cursor_does_not_repeat_growth_bytes_rule(tree: Any, clock: Any) -> None:
    clock.set(1_000_000.0)
    h_cfg = {
        "launches": ["t3-thread"],
        "when": [{"events": ["PostTool"], "every_s": 10, "growth_bytes": 500}],
    }
    ev = tree.event(event="PostTool", launch="t3-thread")
    mark = {"ran_at": clock.now - 100.0, "cursor": {"kind": "t3", "position": 5}}
    assert _cli.due(h_cfg, ev, mark, 500_000) is False


def test_scheduled_t3_pending_voice_survives_idle_and_delivers_after_finalized(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    inbox: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock.set(1_000_000.0)
    iso_now = datetime.datetime.fromtimestamp(clock.now, tz=datetime.UTC).isoformat()
    t3_dir = tree.tmp / "t3-sched-voice"
    t3_dir.mkdir()
    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "v0",
                "kind": "user",
                "text": "[Voice transcribing...]",
                "ts": iso_now,
                "status": "completed",
                "finalized": False,
            }
        ]
    }
    _mock_t3(monkeypatch, t3_state)

    tree.write_config(
        f"inbox_cmd = {json.dumps(inbox.cmd)}\n"
        '[helper.light]\nworkspace = "transcript"\nread_files = false\n'
        'launch = { model = "m" }\nlaunches = ["t3-thread"]\n'
        'when = [{ events = ["Stop"] }]\n'
        "work_tokens = 30000\nidle_s = 600\n"
        '[plugin.task]\nentry = "agentkit.task.helper_plugin"\nhelper = "light"\n'
    )
    conf = tomllib.loads(tree.conf_path.read_text("utf-8"))
    token = _t3_token(t3_dir, "thr-sched-v")
    root = tree.root_for("sess-sched-v", "light")
    ev = tree.event(
        launch="t3-thread",
        session_id="sess-sched-v",
        inbox_target=token,
        t3_thread_id="thr-sched-v",
    )
    qf = tree.enqueue("sess-sched-v", "light", ev, name="1.json")
    os.utime(qf, (clock.now, clock.now))

    clock.advance(601)
    assert _cli.batch(root, conf) is False
    assert tree.queue_files(root) == ["1.json"]
    assert fake_agent.session_turns == []

    t3_state["items"][0] = {
        "position": 0,
        "itemId": "v0",
        "kind": "user",
        "text": "Create a task card after voice transcription completes.",
        "ts": iso_now,
        "status": "completed",
        "finalized": True,
    }
    fake_agent.add_turn(json.dumps({"nudge": "missing_card"}))
    assert _cli.batch(root, conf) is True
    assert len(fake_agent.session_turns) == 1
    assert (
        "Create a task card after voice transcription completes."
        in fake_agent.session_turns[0]["prompt"]
    )
    assert tree.queue_files(root) == []

    t3_state["items"].append(
        {
            "position": 1,
            "itemId": "v1",
            "kind": "user",
            "text": "[Voice transcribing...]",
            "ts": iso_now,
            "status": "completed",
            "finalized": False,
        }
    )
    qf2 = tree.enqueue("sess-sched-v", "light", ev, name="2.json")
    os.utime(qf2, (clock.now, clock.now))
    clock.advance(601)
    assert _cli.batch(root, conf) is False
    assert tree.queue_files(root) == ["2.json"]

    t3_state["items"][1] = {
        "position": 1,
        "itemId": "v1",
        "kind": "user",
        "text": "Second voice message after earlier completed turn.",
        "ts": iso_now,
        "status": "completed",
        "finalized": True,
    }
    fake_agent.add_turn(json.dumps({"nudge": "missing_card"}))
    assert _cli.batch(root, conf) is True
    assert len(fake_agent.session_turns) == 2
    assert (
        "Second voice message after earlier completed turn."
        in fake_agent.session_turns[1]["prompt"]
    )
    assert tree.queue_files(root) == []


def test_abandoned_partial_final_line_unlinks_after_idle_in_work_cadence(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    mod = plugin.register(Plugin(lambda _c: "pre", lambda _c: "go", lambda *_: ()))
    conf = tree.conf({"p": mod}, workspace="transcript")
    conf["helper"]["light"].update(work_tokens=30_000, idle_s=600)
    tx = tree.tmp / "abandoned.jsonl"
    tx.write_text('{"role":"user","content":"done"}\n{"role":"user"', encoding="utf-8")
    os.utime(tx, (clock.now, clock.now))
    root = tree.root_for("sess-abandoned", "light")
    ev = tree.event(session_id="sess-abandoned", transcript_path=str(tx))
    qf = tree.enqueue("sess-abandoned", "light", ev, name="1.json")
    os.utime(qf, (clock.now, clock.now))

    clock.advance(600)
    assert _cli.batch(root, conf) is False
    assert tree.queue_files(root) == ["1.json"]

    assert _cli.batch(root, conf) is True
    assert tree.queue_files(root) == []


def test_partial_retry_resets_line_when_file_replaced_with_more_lines(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    p1_mode = ["ok"]
    p2_mode = ["ok"]
    m1 = plugin.register(
        Plugin(
            lambda _c: "P1",
            lambda _c: (
                (_ for _ in ()).throw(RuntimeError("fail"))
                if p1_mode[0] == "fail"
                else (None if p1_mode[0] == "empty" else "go")
            ),
            lambda *_: (),
        )
    )
    m2 = plugin.register(
        Plugin(
            lambda _c: "P2",
            lambda _c: None if p2_mode[0] == "empty" else "go",
            lambda *_: (),
        )
    )
    conf = tree.conf({"p1": m1, "p2": m2}, workspace="transcript")
    tx = tree.write_transcript("replace_partial.jsonl", ["A1", "A2"])
    root = tree.root_for("sess-rep-partial", "light")
    ev = tree.event(session_id="sess-rep-partial", transcript_path=str(tx))

    p1_mode[0] = "fail"
    fake_agent.add_turn("p2-only", next_sid="sid-rp")
    tree.enqueue("sess-rep-partial", "light", ev, name="1.json")
    assert _cli.batch(root, conf) is False

    fresh = tree.write_transcript("replacement.jsonl", ["B1", "B2", "B3", "B4"])
    fresh.replace(tx)
    p1_mode[0] = "empty"
    p2_mode[0] = "empty"
    clock.advance(_config.RETRY_S + 1)
    assert _cli.batch(root, conf) is True
    st = tree.read_state(root)
    assert st is not None
    assert st["mark"]["line"] == 0
