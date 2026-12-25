from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    FULL_TOOLS,
    ConfigError,
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    OneShotRequest,
    RunnerResult,
    SandboxWorkspace,
    SecretScrubber,
    Session,
    TokenUsage,
    list_calls,
    read_call,
)
from agentkit.agent._host import run_host

_TID = "019d0000-0000-7000-8000-00000000000"
_T1, _MISS, _SIL, _SIL_F, _EX = (_TID + n for n in "12345")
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


_FAKE_CODEX = """#!/usr/bin/env python3
import json, pathlib, sys
prompt = sys.stdin.read()
args = sys.argv[1:]
state_file = pathlib.Path("codex_calls.json")
calls = json.loads(state_file.read_text()) if state_file.exists() else []
calls.append({"args": args, "prompt": prompt})
state_file.write_text(json.dumps(calls))
if "resume" in args:
    req_sid = args[args.index("resume") + 1].lower()
    if req_sid.endswith("2"):
        print(f"Error: thread/resume: no rollout found for thread id {req_sid}", file=sys.stderr)
        sys.exit(1)
    if req_sid.endswith("3"):
        print(json.dumps({"type": "thread.started", "thread_id": "99999999-9999-9999-9999-999999999999"}))
        print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "fresh"}}))
        print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 20, "cached_input_tokens": 0, "cache_write_input_tokens": 0, "output_tokens": 4}}))
        sys.exit(0)
    if req_sid.endswith("4"):
        print(json.dumps({"type": "thread.started", "thread_id": "99999999-9999-9999-9999-999999999999"}))
        print(json.dumps({"type": "turn.failed", "error": {"message": "boom"}}))
        sys.exit(1)
    sid = req_sid
else:
    sid = "019d0000-0000-7000-8000-000000000001"
step = len(calls)
if prompt == "fail-zero":
    print(json.dumps({"type": "thread.started", "thread_id": sid}))
    print(json.dumps({"type": "turn.failed", "error": {"message": "transient boom"}}))
    sys.exit(1)
if prompt == "fail-partial":
    print(json.dumps({"type": "thread.started", "thread_id": sid}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 360, "cached_input_tokens": 240, "cache_write_input_tokens": 0, "output_tokens": 30}}))
    print(json.dumps({"type": "error", "message": "late error"}))
    sys.exit(1)
cum = {
    1: {"input_tokens": 140, "cached_input_tokens": 40, "cache_write_input_tokens": 0, "output_tokens": 10},
    2: {"input_tokens": 250, "cached_input_tokens": 100, "cache_write_input_tokens": 0, "output_tokens": 25},
}.get(step, {"input_tokens": 400, "cached_input_tokens": 260, "cache_write_input_tokens": 0, "output_tokens": 40})
print(json.dumps({"type": "thread.started", "thread_id": sid}))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": f"turn-{step}:{prompt}"}}))
print(json.dumps({"type": "turn.completed", "usage": cum}))
"""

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


def test_session_multi_turn_claude_and_invalid_resume(
    tmp_path: Path, fake_cli: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = _write_fake_claude(fake_cli, tmp_path)
    cfg = LaunchConfig(runner="claude", model="m", binary_path=script)
    ledger = tmp_path / "calls.sqlite"
    session = Session(cfg, HostWorkspace(work), tags={"app": "t"}, ledger_path=ledger)
    assert session.session_id is None and session.turns == 0
    r1 = session.turn("first", tags={"step": "1"}).record
    assert r1.ok and session.session_id == "claude-s1" and session.turns == 1
    assert "--no-session-persistence" not in json.loads(r1.reply or "")["argv"]
    assert dict(r1.tags) == {"app": "t", "step": "1"}

    r2 = session.turn("second", tags={"app": "override"}).record
    assert r2.ok and session.session_id == "claude-s1" and session.turns == 2
    assert "--resume" in json.loads(r2.reply or "")["argv"]
    assert dict(r2.tags) == {"app": "override"}
    assert len(list_calls(ledger_path=ledger)) == 2

    bad = Session(cfg, HostWorkspace(work), resume_id="missing-id", ledger_path=None)
    failed = bad.turn("hi").record
    assert failed.error_kind == "session_invalid"
    assert bad.session_id is None and bad.turns == 0


def test_session_codex_hwm_delta_and_invalid_resume(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = write_exe(tmp_path / "codex", _FAKE_CODEX)
    cfg = LaunchConfig(runner="codex", model="m", binary_path=script)
    ws = HostWorkspace(work)
    session = Session(cfg, ws, ledger_path=None)

    t1 = session.turn("one").record
    assert t1.ok and session.session_id == _T1 and session.turns == 1
    assert t1.usage == TokenUsage(100, 40, 0, 10, None)

    t2 = session.turn("two").record
    assert t2.ok and session.session_id == _T1 and session.turns == 2
    assert t2.usage == TokenUsage(50, 60, 0, 15, None)

    # Zero-token failure must not reset HWM; partial-token failure advances HWM.
    t3 = session.turn("fail-zero").record
    assert not t3.ok and session.session_id == _T1 and session.turns == 2
    t4 = session.turn("fail-partial").record
    assert not t4.ok and t4.usage == TokenUsage(0, 140, 0, 5, None)
    t5 = session.turn("five").record
    assert t5.ok and t5.usage == TokenUsage(0, 20, 0, 10, None)

    bad = Session(cfg, ws, resume_id=_MISS, ledger_path=None)
    assert bad.turn("x").record.error_kind == "session_invalid"
    assert bad.session_id is None and bad.turns == 0

    silent = Session(cfg, ws, resume_id=_SIL, ledger_path=None)
    res = silent.turn("x").record
    assert res.error_kind == "session_invalid" and silent.session_id is None

    silent_fail = Session(cfg, ws, resume_id=_SIL_F, ledger_path=None)
    res_fail = silent_fail.turn("x").record
    assert res_fail.error_kind == "session_invalid" and silent_fail.session_id is None

    # External resume_id starts unseeded: failed turn 1 without usage must not
    # zero-seed HWM, first usage-bearing turn records None and seeds HWM, and
    # the next turn records the exact per-turn delta.
    work2 = tmp_path / "work2"
    work2.mkdir()
    attached = Session(
        cfg, HostWorkspace(work2), resume_id=_EX.upper(), ledger_path=None
    )
    assert not attached.turn("fail-zero").record.ok
    a1 = attached.turn("a1").record
    assert a1.ok and a1.usage == TokenUsage() and attached.session_id == _EX
    a2 = attached.turn("a2").record
    assert a2.ok and a2.usage == TokenUsage(0, 160, 0, 15, None)


def test_codex_non_uuid_resume_rejects_before_spawn(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = write_exe(tmp_path / "codex", _FAKE_CODEX)
    cfg = LaunchConfig(runner="codex", model="m", binary_path=script)
    ws = HostWorkspace(work)
    ledger = tmp_path / "calls.sqlite"
    calls = work / "codex_calls.json"

    for token in _BAD_UUIDS:
        session = Session(cfg, ws, resume_id=token, ledger_path=ledger)
        rec = session.turn("mutate").record
        assert rec.error_kind == "session_invalid"
        assert session.session_id is None and session.turns == 0
        assert read_call(rec.call_id, ledger_path=ledger) == rec

    def _req(cid: str, rid: str) -> OneShotRequest:
        return OneShotRequest(
            call_id=cid,
            config=cfg,
            workspace=ws,
            tools=FULL_TOOLS,
            prompt="hi",
            timeout_seconds=10.0,
            persist_session=True,
            resume_id=rid,
        )

    assert run_host(_req("c1", "not-a-uuid")).error_kind == "session_invalid"
    assert run_host(_req("c2", "-flag")).error_kind == "setup_failed"
    assert not calls.exists()

    cleared = Session(cfg, ws, resume_id="not-a-uuid", ledger_path=None)
    assert cleared.turn("bad").record.error_kind == "session_invalid"
    assert cleared.turn("fresh").record.ok and cleared.session_id == _T1
    assert "resume" not in json.loads(calls.read_text())[0]["args"]


def test_session_agy_two_turns_and_invalid_resume(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = write_exe(tmp_path / "agy", _FAKE_AGY)
    cfg = LaunchConfig(runner="agy", model="m", binary_path=script)
    ws = HostWorkspace(work)
    session = Session(cfg, ws, ledger_path=None)

    r1 = session.turn("one").record
    assert r1.ok and session.session_id == "agy-c1" and session.turns == 1
    assert r1.usage == TokenUsage(100, 0, None, 10, 100)

    r2 = session.turn("two").record
    assert r2.ok and session.session_id == "agy-c1" and session.turns == 2
    assert r2.usage == TokenUsage(30, 110, None, 5, 140)

    bad = Session(cfg, ws, resume_id="missing-conv", ledger_path=None)
    failed = bad.turn("x").record
    assert failed.error_kind == "session_invalid"
    assert bad.session_id is None and bad.turns == 0


def test_session_custom_runner_transitions_and_validation(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    ws = HostWorkspace(work)
    seen: list[OneShotRequest] = []
    responses = iter(
        [
            RunnerResult(reply="r1", native_session_id="s-1"),
            RunnerResult(error_kind="timed_out", error_message="slow"),
            RunnerResult(reply="r3", native_session_id="s-2"),
            RunnerResult(reply="r4", native_session_id="../bad"),
            RunnerResult(reply="r5", native_session_id="id-SECRET-1234"),
        ]
    )

    def fn(req: OneShotRequest) -> RunnerResult:
        assert req.persist_session
        seen.append(req)
        return next(responses)

    cfg = LaunchConfig(runner=CustomRunner("fake", fn), model="m")
    scrubber = SecretScrubber(["SECRET-1234"])
    session = Session(cfg, ws, ledger_path=None, scrubber=scrubber)
    assert session.turn("p1").record.ok and session.session_id == "s-1"
    assert seen[0].resume_id is None
    assert not session.turn("p2").record.ok and session.session_id == "s-1"
    assert seen[1].resume_id == "s-1" and session.turns == 1
    assert session.turn("p3").record.ok and session.session_id == "s-2"
    assert seen[2].resume_id == "s-1" and session.turns == 2
    assert session.turn("p4").record.native_session_id is None
    assert session.session_id is None
    assert session.turn("p5").record.native_session_id is None
    assert session.session_id is None

    bad: Any = SandboxWorkspace({})
    with pytest.raises(ConfigError, match="HostWorkspace"):
        Session(cfg, bad)
    for bad_resume in ("", "-x", ".", "..", "a/b", "a\\b", "a b"):
        with pytest.raises(ConfigError, match="resume_id"):
            Session(cfg, ws, resume_id=bad_resume)
    cases: list[dict[str, Any]] = [
        {"config": bad, "workspace": ws},
        {"config": cfg, "workspace": ws, "tools": bad},
        {"config": cfg, "workspace": ws, "ledger_path": bad},
        {"config": cfg, "workspace": ws, "scrubber": bad},
        {"config": cfg, "workspace": ws, "source": ""},
        {"config": cfg, "workspace": ws, "expire_idle": "yes"},
    ]
    for kwargs in cases:
        with pytest.raises(ConfigError):
            Session(**kwargs)
