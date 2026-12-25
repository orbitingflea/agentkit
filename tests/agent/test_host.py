from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit.agent import (
    ConfigError,
    HostWorkspace,
    LaunchConfig,
    TokenUsage,
    _proc,
    read_call,
    run,
)
from agentkit.agent._argv import _build_argv
from agentkit.agent._builtin import classify_error

_TID = "019d0000-0000-7000-8000-00000000000"
_T1 = _TID + "1"
_BAD_UUIDS = (
    "not-a-uuid",
    "019d0000-00007000-8000000000000001",
    _T1.replace("-", ""),
    "{" + _T1 + "}",
    "urn:uuid:" + _T1,
)


def _write_fake_claude(fake_cli: Callable[..., Path], directory: Path) -> Path:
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


_FAKE_AGY = """#!/usr/bin/env python3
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


def test_host_argv_stateless_stateful_resume_and_readonly() -> None:
    c_one = _build_argv("claude", "/x/claude", "m", "high", sandboxed=False)[0]
    assert "--no-session-persistence" in c_one and "--resume" not in c_one
    assert c_one[c_one.index("--permission-mode") + 1] == "bypassPermissions"
    assert not any(a.startswith("--disallowedTools") for a in c_one)
    assert "--restricted" not in c_one and "--safe-mode" not in c_one

    c_ro = _build_argv(
        "claude",
        "/x/claude",
        "m",
        "high",
        sandboxed=False,
        writable=False,
        persist=True,
    )[0]
    assert "--no-session-persistence" not in c_ro
    assert c_ro[c_ro.index("--permission-mode") + 1] == "dontAsk"
    assert "--disallowedTools=Edit,Write,NotebookEdit,Bash" in c_ro

    c_res = _build_argv(
        "claude",
        "/x/claude",
        "m",
        "high",
        sandboxed=False,
        persist=True,
        resume_id="s-1",
    )[0]
    assert "--no-session-persistence" not in c_res
    assert c_res[-2:] == ["--resume", "s-1"]

    x_one = _build_argv("codex", "/x/codex", "m", "low", sandboxed=False)[0]
    assert "--ephemeral" in x_one and x_one[-1] == "-"
    assert x_one[x_one.index("--sandbox") + 1] == "workspace-write"

    x_res = _build_argv(
        "codex",
        "/x/codex",
        "m",
        "low",
        sandboxed=False,
        cwd=Path("/repo"),
        writable=False,
        persist=True,
        resume_id=_T1,
    )[0]
    assert "--ephemeral" not in x_res
    resume_idx = x_res.index("resume")
    assert x_res.index("--sandbox") < resume_idx
    assert x_res[x_res.index("--sandbox") + 1] == "read-only"
    assert x_res.index("-C") < resume_idx and x_res[x_res.index("-C") + 1] == "/repo"
    assert x_res.index("--json") < resume_idx and x_res.index("-m") < resume_idx
    assert x_res[resume_idx:] == ["resume", _T1, "-"]
    x_upper = _build_argv(
        "codex", "/x/codex", "m", "low", sandboxed=False, resume_id=_T1.upper()
    )[0]
    assert x_upper[-3:] == ["resume", _T1.upper(), "-"]

    a_one = _build_argv("agy", "/x/agy", "m", "low", sandboxed=False)[0]
    assert a_one[a_one.index("--output-format") + 1] == "stream-json"
    assert "--conversation" not in a_one and "--settings" not in a_one

    a_res = _build_argv(
        "agy",
        "/x/agy",
        "m",
        "low",
        sandboxed=False,
        writable=False,
        persist=True,
        resume_id="c-1",
    )[0]
    assert a_res[-2:] == ["--conversation", "c-1"]
    settings = json.loads(a_res[a_res.index("--settings") + 1])
    assert set(settings["permissions"]["deny"]) == {"write_file(*)", "command(*)"}

    for bad in ("-flag", "..", "a/b"):
        with pytest.raises(ConfigError):
            _build_argv(
                "claude", "/x/claude", "m", "low", sandboxed=False, resume_id=bad
            )
    for bad_codex in _BAD_UUIDS:
        with pytest.raises(ConfigError, match="UUID"):
            _build_argv(
                "codex", "/x/codex", "m", "low", sandboxed=False, resume_id=bad_codex
            )
    with pytest.raises(ConfigError):
        _build_argv("other", "/x/other", "m", "low", sandboxed=False)


def test_classify_error_maps_session_invalid_only_when_resuming() -> None:
    messages = (
        "No conversation found with session ID: 00000000-0000-0000-0000-000000000000",
        'Error: --resume requires a valid session ID. Value "x" does not match any session.',
        "Error: thread/resume: thread/resume failed: no rollout found for thread id 0000",
        'error: conversation "00000000-0000-0000-0000-000000000000" not found',
    )
    for message in messages:
        assert classify_error(message, resuming=True) == "session_invalid"
        assert classify_error(message, resuming=False) is None
    assert (
        classify_error("thread/resume failed: another writer is active", resuming=True)
        is None
    )


def test_host_run_claude_strips_claudecode_and_records_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_cli: Callable[..., Path]
) -> None:
    monkeypatch.setenv("CLAUDECODE", "1")
    work = tmp_path / "work"
    work.mkdir()
    script = _write_fake_claude(fake_cli, tmp_path)
    ledger = tmp_path / "calls.sqlite"
    cfg = LaunchConfig(
        runner="claude",
        model="m",
        binary_path=script,
        extra_env={"CUSTOM_VAR": "yes"},
    )
    rec = run(
        "hi", config=cfg, workspace=HostWorkspace(work), ledger_path=ledger
    ).record
    assert rec.ok and rec.workspace_kind == "host" and not rec.home_isolated
    assert rec.native_session_id == "claude-s1"
    info = json.loads(rec.reply or "")
    assert info["cwd"] == os.path.realpath(work)
    assert info["claudecode"] is None and info["custom"] == "yes"
    argv = info["argv"]
    assert "--no-session-persistence" in argv
    assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
    assert read_call(rec.call_id, ledger_path=ledger) == rec


def test_host_run_agy_coalesces_secret_and_handles_print_timeout(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = write_exe(tmp_path / "agy", _FAKE_AGY)
    ledger = tmp_path / "calls.sqlite"
    secret = "SECRET-value-1234"
    cfg = LaunchConfig(
        runner="agy",
        model="m",
        binary_path=script,
        secret_env=["S"],
        extra_env={"S": secret},
    )
    ws = HostWorkspace(work)
    rec = run("hello", config=cfg, workspace=ws, ledger_path=ledger).record
    assert rec.ok and rec.workspace_kind == "host" and not rec.home_isolated
    assert rec.usage == TokenUsage(100, 0, None, 10, 100)
    assert b"SECRET" not in (rec.transcript or b"")
    stored = read_call(rec.call_id, ledger_path=ledger)
    assert stored is not None and b"SECRET" not in (stored.transcript or b"")

    for rc in (0, 1):
        to_rec = run(f"timeout:{rc}", config=cfg, workspace=ws, ledger_path=None).record
        assert to_rec.error_kind == "timed_out"
        assert to_rec.usage == TokenUsage(20, 10, None, 3, 30)
        assert b"SECRET" not in (to_rec.transcript or b"")


def test_host_setup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_cli: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    ws = HostWorkspace(work)
    missing = LaunchConfig(runner="claude", model="m", binary_path=tmp_path / "nope")
    rec = run("hi", config=missing, workspace=ws, ledger_path=None).record
    assert rec.error_kind == "setup_failed" and not rec.home_isolated

    monkeypatch.setattr(_proc, "_find_memrun", lambda: None)
    script = _write_fake_claude(fake_cli, tmp_path)
    cfg = LaunchConfig(runner="claude", model="m", binary_path=script)
    capped = HostWorkspace(work, memory_limit_mb=16)
    rec = run("hi", config=cfg, workspace=capped, ledger_path=None).record
    assert rec.error_kind == "setup_failed" and "memrun" in rec.error_message
