from __future__ import annotations

import base64
import contextlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

import agentkit.agent
from agentkit.agent import _proc

CODEX_TID = "019d0000-0000-7000-8000-000000000001"
NOOP_SH = "#!/bin/sh\nexit 0\n"
_EMPTY_MAP: Mapping[str, str] = {}
REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = REPO_ROOT / "src"
RunnerName = Literal["claude", "codex", "agy"]
RUNNER_NAMES: tuple[RunnerName, ...] = ("claude", "codex", "agy")
HAS_PROC = Path("/proc/self/status").exists()
BAD_UUIDS = (
    "not-a-uuid",
    "019d0000-00007000-8000000000000001",
    CODEX_TID.replace("-", ""),
    "{" + CODEX_TID + "}",
    "urn:uuid:" + CODEX_TID,
)

FAKE_AGY = """#!/usr/bin/env python3
import json, sys
prompt = sys.stdin.read()
args = sys.argv[1:]
cid = args[args.index("--conversation") + 1] if "--conversation" in args else "agy-c1"
if cid == "missing-conv":
    err = f'conversation "{cid}" not found'
    print(json.dumps({"event": "result", "result": {"conversation_id": cid, "status": "ERROR", "response": "", "error": err, "usage": {"input_tokens": 999, "output_tokens": 99}, "finished_reason": "error"}}))
    print(f"error: {err}", file=sys.stderr)
    sys.exit(1)
if prompt.startswith("timeout:"):
    rc = int(prompt.split(":", 1)[1])
    print(json.dumps({"event": "init", "conversation_id": cid, "init": {}}))
    print(json.dumps({"event": "step_update", "step_update": {"step_index": 2, "state": "DONE", "step_type": "agent_response", "text_delta": "SECRET-value-1234", "usage": {"input_tokens": 20, "cache_read_tokens": 10, "output_tokens": 3}}}))
    print(json.dumps({"event": "result", "result": {"conversation_id": cid, "status": "ERROR", "response": "", "error": "", "finished_reason": "print_timeout"}}))
    sys.exit(rc)
print(json.dumps({"event": "init", "conversation_id": cid, "init": {}}))
step_in, step_cache, step_out = (100, 0, 10) if "--conversation" not in args else (30, 110, 5)
print(json.dumps({"event": "step_update", "step_update": {"step_index": 2, "state": "DONE", "step_type": "agent_response", "text_delta": "SECRET-value-1234", "usage": {"input_tokens": step_in, "cache_read_tokens": step_cache, "output_tokens": step_out}}}))
print(json.dumps({"event": "result", "result": {"conversation_id": cid, "status": "SUCCESS", "response": f"echo:{prompt}", "usage": {"input_tokens": 9999, "cache_read_tokens": 8888, "output_tokens": 7777}}}))
"""

_FAKE_MEMRUN_BODY = """#!/usr/bin/env python3
import argparse, json, os, signal, subprocess, sys

DEFAULT_PEAK = {default_peak!r}
mem_args = sys.argv[1 : sys.argv.index("--")] if "--" in sys.argv else sys.argv[1:]

p = argparse.ArgumentParser()
p.add_argument("--mem", required=True)
p.add_argument("--quiet", action="store_true")
p.add_argument("--stats-file")
p.add_argument("--pass-fd", type=int, action="append", default=[])
p.add_argument("rest", nargs=argparse.REMAINDER)
args = p.parse_args()
cmd = args.rest[1:] if args.rest[:1] == ["--"] else args.rest

if log_path := os.environ.get("FAKE_MEMRUN_LOG"):
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(
            {{
                "mem": args.mem,
                "quiet": args.quiet,
                "pass_fd": args.pass_fd,
                "cmd": cmd,
                "mem_args": mem_args,
                "inner_cmd0": os.path.basename(cmd[0]) if cmd else "",
                "inner_has_args_fd": "--args" in cmd,
                "memrun_dbus": os.environ.get("DBUS_SESSION_BUS_ADDRESS"),
            }},
            fh,
        )

if infra := os.environ.get("FAKE_MEMRUN_INFRA_EXIT"):
    print(os.environ.get("FAKE_MEMRUN_STDERR", "infra failure"), file=sys.stderr)
    sys.exit(int(infra))


def _write_stats(oom):
    raw_peak = os.environ.get("FAKE_MEMRUN_PEAK_BYTES")
    peak = DEFAULT_PEAK if raw_peak is None else (None if raw_peak in ("", "null") else int(raw_peak))
    with open(args.stats_file, "w", encoding="utf-8") as fh:
        json.dump({{"peak_bytes": peak, "oom_killed": oom}}, fh)


class _Term(BaseException):
    pass


def _on_term(_signum, _frame):
    raise _Term()


signal.signal(signal.SIGTERM, _on_term)
child = subprocess.Popen(cmd, pass_fds=tuple(args.pass_fd))
try:
    rc = child.wait()
except _Term:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child.terminate()
    try:
        child.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    if args.stats_file and os.environ.get("FAKE_MEMRUN_WRITE_ON_TERM"):
        _write_stats(False)
    sys.exit(143)
oom = os.environ.get("FAKE_MEMRUN_OOM") == "1"
if args.stats_file and os.environ.get("FAKE_MEMRUN_SKIP_STATS") != "1":
    _write_stats(oom)
sys.exit(99 if oom else rc)
"""

_FAKE_CLI_BODY = """{shebang}
import json, os, stat, sys
from pathlib import Path

CFG = {cfg!r}
runner = os.path.basename(sys.argv[0])
prompt = sys.stdin.read()
args = sys.argv[1:]

def _opt(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


if CFG["touch"]:
    Path(CFG["touch"]).write_text("ran", encoding="utf-8")

quota_acct = CFG["quota_account"]
if quota_acct and "QUOTA" in prompt and os.environ.get("MOCK_ACCOUNT") == quota_acct:
    sys.stderr.write(f"quota exceeded on {{quota_acct}}\\n")
    sys.exit(1)

sp_path = _opt("--system-prompt-file")
if CFG["fail_prompt"] is not None and prompt == CFG["fail_prompt"]:
    print(sp_path or "", file=sys.stderr)
    sys.exit(2)

if runner == "claude":
    sid = _opt("--resume", CFG["claude_sid"])
    if CFG["missing_sid"] and sid == CFG["missing_sid"]:
        print(f"No conversation found with session ID: {{sid}}", file=sys.stderr)
        sys.exit(1)
elif runner == "codex":
    sid = _opt("resume", CFG["codex_tid"])
else:
    sid = _opt("--conversation", CFG["agy_cid"])

if CFG["reply"] is not None:
    payload = CFG["reply"]
else:
    info = {{"argv": args, "cwd": os.getcwd(), "prompt": prompt}}
    for field, key in CFG["env_fields"].items():
        info[field] = os.environ.get(key)
    if (cfg_path := _opt("--mcp-config")) is not None:
        info["cfg_path"] = cfg_path
        info["cfg"] = json.loads(Path(cfg_path).read_text("utf-8"))
    if sp_path is not None:
        info["sp_path"] = sp_path
        info["sp_text"] = Path(sp_path).read_text("utf-8")
        info["sp_mode"] = stat.S_IMODE(os.stat(sp_path).st_mode)
        info["dir_mode"] = stat.S_IMODE(os.stat(os.path.dirname(sp_path)).st_mode)
    payload = json.dumps(info)

if runner == "claude":
    if _opt("--output-format") == "stream-json":
        mcp_servers = []
        if (cfg_path := _opt("--mcp-config")) is not None:
            mcp_cfg = json.loads(Path(cfg_path).read_text("utf-8"))
            mcp_servers = [
                {{"name": name, "status": "connected"}}
                for name in mcp_cfg.get("mcpServers", {{}})
            ]
        print(
            json.dumps(
                {{
                    "type": "system",
                    "subtype": "init",
                    "session_id": sid,
                    "mcp_servers": mcp_servers,
                }}
            )
        )
    res = {{
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": payload,
        "session_id": sid,
        "num_turns": 1,
    }}
    if CFG["usage"] is not None:
        res["usage"] = CFG["usage"]
    print(json.dumps(res))
elif runner == "codex":
    print(json.dumps({{"type": "thread.started", "thread_id": sid}}))
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": payload}}}}))
    print(json.dumps({{"type": "turn.completed", "usage": CFG["usage"] or {{"input_tokens": 1, "output_tokens": 1}}}}))
else:
    inner = {{"conversation_id": sid, "status": "SUCCESS", "response": payload}}
    if _opt("--output-format") == "json":
        print(json.dumps(inner))
    else:
        print(json.dumps({{"event": "result", "result": inner}}))
"""


def write_exe(path: Path, body: str = NOOP_SH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_config(home: Path, payload: object) -> Path:
    return write_text(home / ".agentkit" / "config.json", json.dumps(payload))


def sql(path: Path, statement: str, params: tuple[Any, ...] = ()) -> list[Any]:
    with contextlib.closing(sqlite3.connect(path)) as con, con:
        return con.execute(statement, params).fetchall()


def bwrap_setenv_map(options: Sequence[str]) -> dict[str, str]:
    return {
        options[i + 1]: options[i + 2]
        for i in range(len(options) - 2)
        if options[i] == "--setenv"
    }


def run_host_env_probe(
    runner: RunnerName,
    tmp_path: Path,
    fake_cli: Callable[..., Path],
    *,
    env_fields: Mapping[str, str],
    extra_env: Mapping[str, str] = _EMPTY_MAP,
    prompt_caching: bool = True,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    agentkit.agent.Session,
    agentkit.agent.HostWorkspace,
    Path,
]:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    script = fake_cli(tmp_path / "bin" / runner, env_fields=env_fields)
    cfg = agentkit.agent.LaunchConfig(
        runner=runner,
        model="m",
        binary_path=script,
        extra_env=extra_env,
        prompt_caching=prompt_caching,
    )
    ws = agentkit.agent.HostWorkspace(work)
    one_shot = agentkit.agent.run(
        "hi", config=cfg, workspace=ws, ledger_path=None
    ).record
    assert one_shot.ok, one_shot.error_message
    session = agentkit.agent.Session(cfg, ws, ledger_path=None)
    turn1 = session.turn("first").record
    assert turn1.ok, turn1.error_message
    turn2 = session.turn("second").record
    assert turn2.ok, turn2.error_message
    return (
        json.loads(one_shot.reply or ""),
        json.loads(turn1.reply or ""),
        json.loads(turn2.reply or ""),
        session,
        ws,
        script,
    )


def run_sandbox_env_probe(
    runner: RunnerName,
    tmp_path: Path,
    fake_cli: Callable[..., Path],
    *,
    env_fields: Mapping[str, str],
    extra_env: Mapping[str, str] = _EMPTY_MAP,
    prompt_caching: bool = True,
) -> dict[str, Any]:
    script = fake_cli(tmp_path / "tool" / "bin" / runner, env_fields=env_fields)
    cfg = agentkit.agent.LaunchConfig(
        runner=runner,
        model="m",
        binary_path=script,
        timeout_seconds=30,
        extra_env=extra_env,
        prompt_caching=prompt_caching,
    )
    ws = agentkit.agent.SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    rec = agentkit.agent.run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    return json.loads(rec.reply or "")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if not HAS_PROC:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text("ascii", errors="ignore")
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat_text[stat_text.rindex(")") + 2] != "Z"


def pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def wait_dead(pid: int, timeout: float = 5.0) -> bool:
    return wait_for(lambda: not alive(pid), timeout=timeout)


def kill_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def read_events(state_dir: Path) -> list[dict[str, Any]]:
    log_path = state_dir / "events.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]


class SigtermInterrupt:
    def __init__(self) -> None:
        self.fired = False


def arm_sigterm_interrupt(monkeypatch: pytest.MonkeyPatch) -> SigtermInterrupt:
    state = SigtermInterrupt()
    real_sleep = _proc.time.sleep
    real_signal = _proc._signal_session
    armed = False

    def _on_signal(sid: int, sig: signal.Signals) -> None:
        nonlocal armed
        real_signal(sid, sig)
        if sig == signal.SIGTERM:
            armed = True

    def _sleep(seconds: float) -> None:
        nonlocal armed
        if armed:
            armed = False
            state.fired = True
            raise KeyboardInterrupt()
        real_sleep(seconds)

    monkeypatch.setattr(_proc, "_signal_session", _on_signal)
    monkeypatch.setattr(_proc.time, "sleep", _sleep)
    return state


def hook_prelude(
    env_var: str = "MOCK_HOOK_STATE",
    var: str = "state_dir",
    extra_imports: str = "",
) -> str:
    return (
        "#!/usr/bin/env python3\n"
        f"import json, os, {extra_imports}sys\n"
        "from pathlib import Path\n\n"
        "cmd = sys.argv[1]\n"
        "req = json.loads(sys.stdin.read())\n"
        f'{var} = Path(os.environ["{env_var}"])\n'
        f"{var}.mkdir(parents=True, exist_ok=True)\n"
        f'log_path = {var} / "events.jsonl"\n'
        'with log_path.open("a", encoding="utf-8") as fh:\n'
        '    fh.write(json.dumps({"cmd": cmd, "req": req}) + "\\n")\n\n'
    )


def run_agentkit(
    home: Path, *args: str, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "agentkit", *args, "--home", str(home)],
        input=stdin,
        env={**os.environ, "PYTHONPATH": str(_SRC)},
        capture_output=True,
        text=True,
        check=False,
    )


def t3_token(base_dir: str | Path, thread_id: str) -> str:
    raw = json.dumps(
        {"b": str(base_dir), "t": thread_id}, separators=(",", ":")
    ).encode("utf-8")
    enc = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"agentkit:t3:v1:{enc}"


def write_fake_claude(fake_cli: Callable[..., Path], directory: Path) -> Path:
    return fake_cli(
        directory / "claude",
        env_fields={"claudecode": "CLAUDECODE", "custom": "CUSTOM_VAR"},
        missing_sid="missing-id",
        usage={
            "input_tokens": 10,
            "cache_read_input_tokens": 5,
            "cache_creation_input_tokens": 2,
            "output_tokens": 3,
        },
    )


def jsonl(rows: list[Any], *, trailing_newline: bool = True) -> bytes:
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    return ("\n".join(lines) + ("\n" if trailing_newline else "")).encode("utf-8")


def outcome(
    rc: int, stdout: str = "", stderr: str = "", *, timed_out: bool = False
) -> _proc.ProcOutcome:
    return _proc.ProcOutcome(
        returncode=rc,
        stdout=stdout.encode("utf-8"),
        stderr=stderr.encode("utf-8"),
        timed_out=timed_out,
        memory_exceeded=False,
    )


def claude_user(content: Any, **extra: Any) -> dict[str, Any]:
    return {"type": "user", **extra, "message": {"role": "user", "content": content}}


def claude_assistant(content: Any) -> dict[str, Any]:
    return {"type": "assistant", "message": {"role": "assistant", "content": content}}


def codex_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response_item", "payload": payload}


def pending_sentinel(home: Path, token: str) -> Path:
    scope = agentkit.agent.resolve_subscription_scope(token)
    return home / ".agentkit" / "state" / "subscriptions" / ".pending" / scope.scope_id


def append_jsonl(path: Path, row: dict[str, Any], *, newline: bool = True) -> None:
    line = json.dumps(row) + ("\n" if newline else "")
    with open(path, "ab") as fh:
        fh.write(line.encode("utf-8"))


def sub_ev(
    agent: str, sid: str, cwd: Path, tr: Path | None = None, **extra: Any
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "event": "SessionStart",
        "agent": agent,
        "launch": "interactive-cli",
        "automated": False,
        "session_id": sid,
        "cwd": str(cwd),
    }
    if tr is not None:
        out["transcript_path"] = str(tr)
    out.update(extra)
    return out


def claude_tool_result(
    content: str, *, is_error: bool = False, call_id: str = "tu-1"
) -> dict[str, Any]:
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "is_error": is_error,
                    "content": content,
                }
            ],
        },
    }


def make_large_doc(path: Path, tag: str) -> str:
    lines = ["---", f"name: {tag}", "---", "# Heading"]
    for i in range(1, 31):
        lines.append(
            f"Rule {i:02d} for {tag}: verify every requirement before editing code."
        )
    body = "\n".join(lines) + "\n"
    path.write_text(body, encoding="utf-8")
    return body


def write_claude_transcript(path: Path, messages: list[tuple[str, str]]) -> None:
    rows = [
        {
            "type": role,
            "message": {"role": role, "content": [{"type": "text", "text": text}]},
        }
        for role, text in messages
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def write_fake_memrun(path: Path, *, default_peak_bytes: int | None = None) -> Path:
    return write_exe(path, _FAKE_MEMRUN_BODY.format(default_peak=default_peak_bytes))


def write_fake_cli(
    path: Path,
    *,
    reply: str | None = None,
    env_fields: Mapping[str, str] = _EMPTY_MAP,
    claude_sid: str = "claude-s1",
    codex_tid: str = CODEX_TID,
    agy_cid: str = "agy-c1",
    usage: Mapping[str, int] | None = None,
    touch: Path | None = None,
    shebang: str = "#!/usr/bin/env python3",
    missing_sid: str | None = None,
    quota_account: str | None = None,
    fail_prompt: str | None = None,
) -> Path:
    cfg: dict[str, Any] = {
        "reply": reply,
        "env_fields": dict(env_fields),
        "claude_sid": claude_sid,
        "codex_tid": codex_tid,
        "agy_cid": agy_cid,
        "usage": None if usage is None else dict(usage),
        "touch": None if touch is None else str(touch),
        "missing_sid": missing_sid,
        "quota_account": quota_account,
        "fail_prompt": fail_prompt,
    }
    return write_exe(path, _FAKE_CLI_BODY.format(shebang=shebang, cfg=cfg))


@pytest.fixture(name="write_exe")
def _write_exe_fixture() -> Callable[..., Path]:
    return write_exe


@pytest.fixture(name="fake_cli")
def _fake_cli_fixture() -> Callable[..., Path]:
    return write_fake_cli


@pytest.fixture(name="fake_memrun")
def _fake_memrun_fixture() -> Callable[..., Path]:
    return write_fake_memrun


@pytest.fixture(name="install_fake_memrun")
def _install_fake_memrun_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Path]:
    def _install(*, default_peak_bytes: int | None = None) -> Path:
        script = write_fake_memrun(
            tmp_path / "memrun", default_peak_bytes=default_peak_bytes
        )
        monkeypatch.setattr(_proc, "_find_memrun", lambda: str(script))
        return script

    return _install
