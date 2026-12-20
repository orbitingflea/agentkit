"""Mode x fault settlement matrix pinning observable disk state and deliveries."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import BatchRequest, Plugin, Post
from agentkit.helper._cli import entrypoint


class _SimulatedKill(BaseException):
    """Uncaught BaseException simulating SIGKILL before settlement."""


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
    defect: str | None = None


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
    base = f"{case.mode}-{case.fault}"
    return f"{base}[{case.defect}]" if case.defect else base


def _jsonl(text: str) -> str:
    return json.dumps({"role": "user", "content": text}) + "\n"


def _make_record(
    status: str = "ok",
    reply: str | None = "ok",
    error_kind: str | None = None,
) -> SimpleNamespace:
    usage = SimpleNamespace(context_tokens=100, cache_read_tokens=0)
    return SimpleNamespace(
        status=status,
        reply=reply,
        error_kind=error_kind,
        usage=usage,
    )


def _install_fake_agentkit(
    monkeypatch: pytest.MonkeyPatch,
    behavior: dict[str, Any],
) -> None:
    import agentkit.agent as real_agentkit

    mod: Any = types.ModuleType("agentkit.agent")
    for attr in real_agentkit.__all__:
        setattr(mod, attr, getattr(real_agentkit, attr))
    mod.HostWorkspace = lambda cwd, writable: SimpleNamespace(
        cwd=cwd, writable=writable
    )
    mod.McpServer = lambda command, env: SimpleNamespace(command=command, env=env)
    mod.AllowlistTools = lambda servers, tools, read_files: SimpleNamespace(
        servers=servers, tools=tools, read_files=read_files
    )
    mod.LaunchConfig = lambda **kw: SimpleNamespace(**kw)

    class _Session:
        def __init__(
            self,
            lc: Any,
            w: Any,
            allow: Any,
            *,
            resume_id: str | None = None,
            source: str = "",
            store_prompt: bool = False,
            prior_context_tokens: int = 0,
            lane: str | None = None,
        ) -> None:
            self.session_id = resume_id

        def turn(self, prompt: str) -> SimpleNamespace:
            self.session_id = self.session_id or "sid-1"
            return SimpleNamespace(record=behavior["next_turn"](prompt))

    def _run(
        prompt: str,
        *,
        config: Any = None,
        workspace: Any = None,
        tools: Any = None,
        source: str = "",
        store_prompt: bool = False,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(record=behavior["next_run"](prompt))

    mod.Session = _Session
    mod.run = _run
    monkeypatch.setattr("agentkit.agent", mod)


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
        'launches = ["interactive-cli"]',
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


def _register_plugin(
    monkeypatch: pytest.MonkeyPatch,
    mod_name: str,
    plugin: Plugin,
) -> Any:
    mod: Any = types.ModuleType(mod_name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, mod_name, mod)
    return mod


def _build_turn_handler(
    mode: str,
    phase: dict[str, Any],
    call_index: list[int],
) -> Any:
    def _next(_prompt: str) -> SimpleNamespace:
        idx = call_index[0]
        call_index[0] += 1
        fault = phase["fault"]
        if fault == "turn_raises":
            raise RuntimeError("runner crashed")
        if fault == "turn_not_ok":
            return _make_record(status="error", reply=None, error_kind="transient")
        if fault == "input_too_large":
            return _make_record(
                status="error", reply=None, error_kind="input_too_large"
            )
        if fault == "partial_turn_error":
            if idx == 0:
                return _make_record(status="ok", reply="ok")
            return _make_record(status="error", reply=None, error_kind="transient")
        if fault == "unparseable_reply":
            return _make_record(status="ok", reply="not-json")
        if mode == "merged":
            return _make_record(
                status="ok", reply=json.dumps({"p1": "ok1", "p2": "ok2"})
            )
        return _make_record(status="ok", reply="ok")

    return _next


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_settle_matrix(
    case: MatrixCase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_home = tmp_path / "cfg"
    state_home = tmp_path / "state"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))

    inbox_log, inbox_mode, inbox_cmd = _make_inbox(tmp_path)
    tx = tmp_path / "transcript.jsonl"
    tx.write_text(_jsonl("L1"), encoding="utf-8")

    root = state_home / "agentkit-helper" / b"sess-matrix".hex() / "h"
    queue = root / "queue"
    queue.mkdir(parents=True)

    phase: dict[str, Any] = {"tag": "t1", "fault": "none"}
    call_index = [0]
    turn_fn = _build_turn_handler(case.mode, phase, call_index)
    _install_fake_agentkit(monkeypatch, {"next_turn": turn_fn, "next_run": turn_fn})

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
                raise _SimulatedKill("sigkill")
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

    mod_p1 = _register_plugin(
        monkeypatch,
        "matrix_p1",
        _make_plugin("p1", is_requests=(case.mode == "requests")),
    )
    plugin_mods = {"p1": "matrix_p1"}
    mod_p2 = None
    if case.mode == "merged":
        mod_p2 = _register_plugin(monkeypatch, "matrix_p2", _make_plugin("p2"))
        plugin_mods["p2"] = "matrix_p2"

    _write_config(
        cfg_home / "agentkit-helper",
        mode=case.mode,
        inbox_cmd=inbox_cmd,
        plugin_mods=plugin_mods,
    )

    ev_base = {
        "event": "Stop",
        "launch": "interactive-cli",
        "session_id": "sess-matrix",
        "transcript_path": str(tx),
    }

    # Turn 1: clean baseline commit on line 1 (establishes talk + mark naturally).
    (queue / "1.json").write_text(json.dumps({**ev_base, "id": "1"}), encoding="utf-8")
    assert entrypoint(["run", str(root)]) == 0
    assert not list(queue.glob("*.json"))
    if inbox_log.exists():
        inbox_log.unlink()

    # Turn 2: append line 2, enqueue 2.json, arm the fault, and run.
    with tx.open("a", encoding="utf-8") as fh:
        fh.write(_jsonl("L2"))
    (queue / "2.json").write_text(json.dumps({**ev_base, "id": "2"}), encoding="utf-8")

    phase["tag"] = "t2"
    phase["fault"] = case.fault
    call_index[0] = 0

    if case.fault == "load_error":
        del mod_p1.PLUGIN
        if mod_p2 is not None:
            del mod_p2.PLUGIN
    elif case.fault == "partial_load_error":
        del mod_p1.PLUGIN
    elif case.fault == "inbox_fails":
        inbox_mode.write_text(
            "fail_second" if case.mode == "merged" else "fail_all",
            encoding="utf-8",
        )

    if case.fault == "kill_before_commit":
        with pytest.raises(_SimulatedKill):
            entrypoint(["run", str(root)])
    else:
        assert entrypoint(["run", str(root)]) == 0

    # Assert observable outcomes: remaining queue, disk state.json, and inbox posts.
    remaining = sorted(p.name for p in queue.glob("*.json"))
    state = json.loads((root / "state.json").read_text("utf-8"))
    posts = (
        tuple(json.loads(line) for line in inbox_log.read_text("utf-8").splitlines())
        if inbox_log.exists()
        else ()
    )
    talk = state["talk"]
    actual_turns = talk["turns"] if isinstance(talk, dict) else None

    expected_offset = (
        len(_jsonl("L1"))
        if case.committed_line == 1
        else len(_jsonl("L1")) + len(_jsonl("L2"))
    )
    assert len(remaining) == case.events_left
    assert state["mark"].get("cursor", {}).get("byte_offset", 0) == expected_offset
    assert state["mark"].get("line", 0) == case.line
    assert actual_turns == case.talk_turns
    assert state["crashes"] == case.crashes
    assert (state["retry_at"] > 0.0) is case.retry_set
    assert posts == case.posts
