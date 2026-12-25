"""Mode x fault settlement matrix pinning observable disk state and deliveries."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import BatchRequest, Plugin, Post
from agentkit.helper._cli import entrypoint


@dataclass(frozen=True, slots=True)
class MatrixCase:
    mode: str
    fault: str
    events_left: int
    committed_line: int
    line: int
    talk_turns: int | None
    crashes: dict[str, int]
    retry_set: bool
    posts: tuple[str, ...]


CASES: tuple[MatrixCase, ...] = (
    # --- stateful (1 resumed plugin) ---
    MatrixCase("stateful", "none", 0, 2, 2, 2, {}, False, ("p1:t2",)),
    MatrixCase("stateful", "load_error", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("stateful", "prompt_error", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("stateful", "turn_raises", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("stateful", "turn_not_ok", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("stateful", "input_too_large", 1, 1, 0, None, {}, True, ()),
    MatrixCase("stateful", "handle_error", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("stateful", "inbox_fails", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("stateful", "kill_before_commit", 1, 1, 1, 1, {"2.json": 1}, False, ()),
    # --- merged (2 resumed plugins) ---
    MatrixCase("merged", "none", 0, 2, 2, 2, {}, False, ("p1:t2", "p2:t2")),
    MatrixCase("merged", "load_error", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("merged", "partial_load_error", 1, 1, 1, 1, {}, True, ("p2:t2",)),
    MatrixCase("merged", "prompt_error", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("merged", "partial_prompt_error", 1, 1, 1, 1, {}, True, ("p2:t2",)),
    MatrixCase("merged", "turn_raises", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("merged", "turn_not_ok", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("merged", "input_too_large", 1, 1, 0, None, {}, True, ()),
    MatrixCase("merged", "unparseable_reply", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("merged", "handle_error", 1, 1, 1, 1, {}, True, ()),
    MatrixCase("merged", "partial_handle_error", 1, 1, 1, 1, {}, True, ("p2:t2",)),
    MatrixCase("merged", "inbox_fails", 1, 1, 1, 1, {}, True, ("p1:t2",)),
    MatrixCase("merged", "kill_before_commit", 1, 1, 1, 1, {"2.json": 1}, False, ()),
    # --- stateless (single-call plugin) ---
    MatrixCase("stateless", "none", 0, 2, 0, None, {}, False, ("p1:t2",)),
    MatrixCase("stateless", "load_error", 1, 1, 0, None, {}, True, ()),
    MatrixCase("stateless", "prompt_error", 1, 1, 0, None, {}, True, ()),
    MatrixCase("stateless", "turn_raises", 1, 1, 0, None, {}, True, ()),
    MatrixCase("stateless", "turn_not_ok", 1, 1, 0, None, {}, True, ()),
    MatrixCase("stateless", "input_too_large", 0, 2, 0, None, {}, False, ()),
    MatrixCase("stateless", "handle_error", 1, 1, 0, None, {}, True, ()),
    MatrixCase("stateless", "inbox_fails", 1, 1, 0, None, {}, True, ()),
    MatrixCase(
        "stateless", "kill_before_commit", 1, 1, 0, None, {"2.json": 1}, False, ()
    ),
    # --- requests (stateless multi-request plugin) ---
    MatrixCase("requests", "none", 0, 2, 0, None, {}, False, ("q1:ok,q2:ok",)),
    MatrixCase("requests", "load_error", 1, 1, 0, None, {}, True, ()),
    MatrixCase("requests", "prompt_error", 1, 1, 0, None, {}, True, ()),
    MatrixCase("requests", "turn_raises", 1, 1, 0, None, {}, True, ()),
    MatrixCase("requests", "turn_not_ok", 1, 1, 0, None, {}, True, ()),
    MatrixCase(
        "requests", "partial_turn_error", 0, 2, 0, None, {}, False, ("q1:ok,q2:error",)
    ),
    MatrixCase(
        "requests", "input_too_large", 0, 2, 0, None, {}, False, ("q1:error,q2:error",)
    ),
    MatrixCase("requests", "handle_error", 1, 1, 0, None, {}, True, ()),
    MatrixCase("requests", "inbox_fails", 1, 1, 0, None, {}, True, ()),
    MatrixCase(
        "requests", "kill_before_commit", 1, 1, 0, None, {"2.json": 1}, False, ()
    ),
)


def _case_id(case: MatrixCase) -> str:
    return f"{case.mode}-{case.fault}"


def _make_inbox(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    log = tmp_path / "inbox.jsonl"
    mode_file = tmp_path / "inbox_mode.txt"
    mode_file.write_text("ok", encoding="utf-8")
    script = tmp_path / "inbox.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"mode = pathlib.Path({str(mode_file)!r}).read_text('utf-8').strip()\n"
        "body = sys.stdin.read()\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "if mode == 'fail_all':\n"
        "    sys.exit(1)\n"
        "if mode == 'fail_second' and log.exists() and log.read_text('utf-8').splitlines():\n"
        "    sys.exit(1)\n"
        "with log.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(body) + '\\n')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return log, mode_file, [str(script)]


def _write_config(
    cfg_dir: Path,
    *,
    mode: str,
    inbox_cmd: list[str],
    plugin_mods: dict[str, str],
) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    stateless = "true" if mode in ("stateless", "requests") else "false"
    lines = [
        f"inbox_cmd = {json.dumps(inbox_cmd)}",
        "",
        "[helper.h]",
        'workspace = "transcript"',
        "read_files = false",
        f"stateless = {stateless}",
        'launches = ["t3-thread"]',
        'when = [{ events = ["Stop"], every_s = 0 }]',
        "",
        "[helper.h.launch]",
        'model = "test-model"',
        "",
    ]
    for name, mod_name in plugin_mods.items():
        lines.extend(
            [
                f"[plugin.{name}]",
                f'entry = "{mod_name}"',
                'helper = "h"',
                "",
            ]
        )
    (cfg_dir / "config.toml").write_text("\n".join(lines), encoding="utf-8")


def _queue_step(fake_agent: Any, mode: str, fault: str) -> None:
    add = (
        fake_agent.add_run if mode in ("stateless", "requests") else fake_agent.add_turn
    )
    if fault == "turn_raises":
        add(raise_exc=RuntimeError("runner crashed"))
        if mode == "requests":
            add(raise_exc=RuntimeError("runner crashed"))
    elif fault == "turn_not_ok":
        add(status="error", reply=None, error_kind="transient")
        if mode == "requests":
            add(status="error", reply=None, error_kind="transient")
    elif fault == "input_too_large":
        add(status="error", reply=None, error_kind="input_too_large")
        if mode == "requests":
            add(status="error", reply=None, error_kind="input_too_large")
    elif fault == "partial_turn_error":
        add("ok")
        add(status="error", reply=None, error_kind="transient")
    elif fault == "unparseable_reply":
        add("not-json")
    elif mode == "merged":
        add(json.dumps({"p1": "ok1", "p2": "ok2"}))
    else:
        add("ok")
        if mode == "requests":
            add("ok")


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_settle_matrix(
    case: MatrixCase,
    tree: Any,
    fake_agent: Any,
    plugin: Any,
) -> None:
    inbox_log, inbox_mode, inbox_cmd = _make_inbox(tree.tmp)
    tx = tree.write_transcript("transcript.jsonl", ["L1"])
    root = tree.root_for("sess-matrix", "h")
    phase: dict[str, Any] = {"tag": "t1", "fault": "none"}

    def _make_plugin(name: str, *, is_requests: bool = False) -> Plugin:
        def _preamble(_ctx: Any) -> str:
            return f"pre-{name}"

        def _prompt(_ctx: Any) -> str:
            f = phase["fault"]
            if f == "prompt_error" or (f == "partial_prompt_error" and name == "p1"):
                raise RuntimeError(f"{name} prompt boom")
            return f"go-{name}-{phase['tag']}"

        def _requests(_ctx: Any) -> tuple[BatchRequest, ...]:
            if phase["fault"] == "prompt_error":
                raise RuntimeError("requests boom")
            return (
                BatchRequest("q1", "sys1", f"p1-{phase['tag']}"),
                BatchRequest("q2", "sys2", f"p2-{phase['tag']}"),
            )

        def _handle(_ctx: Any, rec: Any) -> tuple[Post, ...]:
            f = phase["fault"]
            if f == "kill_before_commit" and name == "p1":
                raise tree.Kill("sigkill")
            if f == "handle_error" or (f == "partial_handle_error" and name == "p1"):
                raise RuntimeError(f"{name} handle boom")
            if is_requests:
                summary = ",".join(f"{r.key}:{r.record.status}" for r in rec)
                return (Post(summary, f"k-{phase['tag']}"),)
            return (Post(f"{name}:{phase['tag']}", f"k-{phase['tag']}"),)

        return Plugin(
            _preamble,
            _prompt,
            _handle,
            requests=_requests if is_requests else None,
        )

    plugin.register(
        _make_plugin("p1", is_requests=(case.mode == "requests")), name="matrix_p1"
    )
    plugin_mods = {"p1": "matrix_p1"}
    if case.mode == "merged":
        plugin.register(_make_plugin("p2"), name="matrix_p2")
        plugin_mods["p2"] = "matrix_p2"

    _write_config(
        tree.conf_dir,
        mode=case.mode,
        inbox_cmd=inbox_cmd,
        plugin_mods=plugin_mods,
    )

    ev_base = tree.event(session_id="sess-matrix", transcript_path=str(tx))

    # Turn 1: clean baseline commit on line 1 (establishes talk + mark naturally).
    _queue_step(fake_agent, case.mode, "none")
    tree.enqueue("sess-matrix", "h", {**ev_base, "id": "1"}, name="1.json")
    assert entrypoint(["run", str(root)]) == 0
    assert not tree.queue_files(root)
    if inbox_log.exists():
        inbox_log.unlink()

    # Turn 2: append line 2, enqueue 2.json, arm the fault, and run.
    tree.append_transcript(tx, ["L2"])
    tree.enqueue("sess-matrix", "h", {**ev_base, "id": "2"}, name="2.json")

    phase["tag"] = "t2"
    phase["fault"] = case.fault
    _queue_step(fake_agent, case.mode, case.fault)

    if case.fault == "load_error":
        delattr(sys.modules["matrix_p1"], "PLUGIN")
        if case.mode == "merged":
            delattr(sys.modules["matrix_p2"], "PLUGIN")
    elif case.fault == "partial_load_error":
        delattr(sys.modules["matrix_p1"], "PLUGIN")
    elif case.fault == "inbox_fails":
        inbox_mode.write_text(
            "fail_second" if case.mode == "merged" else "fail_all",
            encoding="utf-8",
        )

    if case.fault == "kill_before_commit":
        with pytest.raises(tree.Kill):
            entrypoint(["run", str(root)])
    else:
        assert entrypoint(["run", str(root)]) == 0

    # Assert observable outcomes: remaining queue, disk state.json, and inbox posts.
    remaining = tree.queue_files(root)
    state = tree.read_state(root)
    assert state is not None
    posts = (
        tuple(json.loads(line) for line in inbox_log.read_text("utf-8").splitlines())
        if inbox_log.exists()
        else ()
    )
    talk = state["talk"]
    actual_turns = talk["turns"] if isinstance(talk, dict) else None

    assert len(remaining) == case.events_left
    assert state["mark"].get("committed_line", 0) == case.committed_line
    assert state["mark"].get("line", 0) == case.line
    assert actual_turns == case.talk_turns
    assert state["crashes"] == case.crashes
    assert (state["retry_at"] > 0.0) is case.retry_set
    assert posts == case.posts
