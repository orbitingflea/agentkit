from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit.agent import (
    AllowlistTools,
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    McpServer,
    OneShotRequest,
    RunnerResult,
    Session,
    read_call,
    run,
)


def test_run_and_session_record_allowlist_and_cleanup_temp_dir(
    tmp_path: Path, fake_cli: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = fake_cli(
        tmp_path / "claude",
        claude_sid="cl-allow-1",
        usage={
            "input_tokens": 5,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "output_tokens": 2,
        },
    )
    ledger = tmp_path / "calls.sqlite"
    allow = AllowlistTools(
        mcp_servers={"helper": McpServer(["python3", "/srv/mcp.py"])},
        allowed_mcp_tools=("helper/ping",),
    )
    cfg = LaunchConfig(runner="claude", model="m", effort="low", binary_path=script)
    ws = HostWorkspace(work)

    rec = run("hi", config=cfg, workspace=ws, tools=allow, ledger_path=ledger).record
    assert rec.ok and rec.tools_kind == "allowlist" and rec.workspace_kind == "host"
    info = json.loads(rec.reply or "")
    assert info["cfg"]["mcpServers"]["helper"]["command"] == "python3"
    assert not Path(info["cfg_path"]).parent.exists()
    stored = read_call(rec.call_id, ledger_path=ledger)
    assert stored is not None and stored.tools_kind == "allowlist"

    session = Session(cfg, ws, tools=allow, ledger_path=ledger)
    t1 = session.turn("one").record
    t2 = session.turn("two").record
    assert t1.ok and t2.ok
    assert t1.tools_kind == "allowlist" and t2.tools_kind == "allowlist"
    assert "--resume" in json.loads(t2.reply or "")["argv"]
    assert not Path(json.loads(t1.reply or "")["cfg_path"]).parent.exists()
    assert not Path(json.loads(t2.reply or "")["cfg_path"]).parent.exists()


def test_codex_control_char_in_mcp_env_becomes_setup_failed(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    fake = write_exe(tmp_path / "codex")
    bad_allow = AllowlistTools(
        mcp_servers={"h": McpServer(["python3", "s.py"], {"BAD": "line1\nline2"})},
        allowed_mcp_tools=("h/ping",),
    )
    cfg = LaunchConfig(runner="codex", model="m", effort="low", binary_path=fake)
    rec = run(
        "hi",
        config=cfg,
        workspace=HostWorkspace(work),
        tools=bad_allow,
        ledger_path=None,
    ).record
    assert rec.error_kind == "setup_failed" and "control" in rec.error_message


def test_custom_runner_receives_allowlist_and_records_tools_kind(
    tmp_path: Path,
) -> None:
    seen: list[OneShotRequest] = []

    def fn(req: OneShotRequest) -> RunnerResult:
        seen.append(req)
        return RunnerResult(reply="ok")

    allow = AllowlistTools(allow_readonly_builtins=False)
    cfg = LaunchConfig(runner=CustomRunner("fake", fn), model="m")
    rec = run(
        "hi",
        config=cfg,
        workspace=HostWorkspace(tmp_path),
        tools=allow,
        ledger_path=None,
    ).record
    assert rec.ok and rec.tools_kind == "allowlist"
    assert seen[0].tools == allow


def test_agy_denied_empty_response_is_error() -> None:
    from agentkit.agent._parse import parse_output

    denied_blank = json.dumps(
        {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": "",
                "denied_actions": [{"action": "mcp", "target": "evil/ping"}],
            },
        }
    ).encode("utf-8")
    parsed = parse_output("agy", denied_blank)
    assert parsed.error_kind == "cli_reported_error"
    assert "denied" in parsed.error_message

    denied_with_reply = json.dumps(
        {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": "fallback answer",
                "denied_actions": [{"action": "mcp", "target": "evil/ping"}],
            },
        }
    ).encode("utf-8")
    ok_parsed = parse_output("agy", denied_with_reply)
    assert ok_parsed.error_kind is None and ok_parsed.reply == "fallback answer"


_FAKE_AGY_ALLOW = """#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys
_ = sys.stdin.read()
args = sys.argv[1:]
home = pathlib.Path(os.environ["HOME"])
mcp_cfg = json.loads((home / ".gemini" / "config" / "mcp_config.json").read_text("utf-8"))
saved = home / ".gemini" / "antigravity-cli" / "conversations" / "agy-allow-1"
if "--conversation" in args and not saved.exists():
    sys.exit('conversation "agy-allow-1" not found')
saved.parent.mkdir(parents=True, exist_ok=True)
saved.touch()
server_homes = {
    name: subprocess.check_output(
        [srv["command"], *srv["args"]],
        env={**os.environ, **srv.get("env", {})},
        text=True,
    ).strip()
    for name, srv in mcp_cfg["mcpServers"].items()
}
print(json.dumps({
    "event": "result",
    "result": {
        "status": "SUCCESS",
        "conversation_id": "agy-allow-1",
        "response": json.dumps({
            "home": str(home),
            "argv": args,
            "mcp": mcp_cfg,
            "server_homes": server_homes,
        }),
    },
}))
"""


def test_agy_session_on_fresh_home_isolates_home_and_resumes(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    fake_home = tmp_path / "orig_home"
    fake_home.mkdir()
    script = write_exe(tmp_path / "agy", _FAKE_AGY_ALLOW)
    print_home = [sys.executable, "-c", "import os; print(os.environ['HOME'])"]
    custom_home = str(tmp_path / "custom_home")
    allow = AllowlistTools(
        mcp_servers={
            "helper": McpServer(print_home),
            "custom": McpServer(print_home, {"HOME": custom_home}),
        },
        allowed_mcp_tools=("helper/ping", "custom/ping"),
    )
    cfg = LaunchConfig(
        runner="agy",
        model="m",
        effort="low",
        binary_path=script,
        extra_env={"HOME": str(fake_home)},
    )
    session = Session(cfg, HostWorkspace(work), tools=allow, ledger_path=None)
    t1 = session.turn("one").record
    t2 = session.turn("two").record
    assert t1.ok and t1.tools_kind == "allowlist"
    assert t2.ok, t2.error_message
    for rec in (t1, t2):
        info = json.loads(rec.reply or "")
        assert info["home"] != str(fake_home)
        assert not Path(info["home"]).exists()
        assert "--add-dir" not in info["argv"]
        helper = info["mcp"]["mcpServers"]["helper"]
        assert helper["enabledTools"] == ["ping"]
        assert info["server_homes"] == {
            "helper": str(fake_home),
            "custom": custom_home,
        }
    assert "--conversation" in json.loads(t2.reply or "")["argv"]


_FAKE_AGY_HOME_TRACKER = """#!/usr/bin/env python3
import json, os, pathlib, sys, time
prompt = sys.stdin.read()
args = sys.argv[1:]
home = pathlib.Path(os.environ["HOME"])
settings_path = args[args.index("--settings") + 1]
cli_dir = home / ".gemini" / "antigravity-cli"
cli_dir.mkdir(parents=True, exist_ok=True)
if "--conversation" in args:
    cid = args[args.index("--conversation") + 1]
    if cid == "missing-conv":
        err = f'conversation "{cid}" not found'
        print(json.dumps({"event": "result", "result": {"conversation_id": cid, "status": "ERROR", "response": "", "error": err}}))
        print(f"error: {err}", file=sys.stderr)
        sys.exit(1)
else:
    seq_file = cli_dir / "seq.txt"
    seq = int(seq_file.read_text("utf-8")) + 1 if seq_file.exists() else 1
    seq_file.write_text(str(seq), encoding="utf-8")
    cid = f"agy-conv-{seq}"
if prompt.startswith("hold:"):
    ready_file, go_file = prompt.split(":", 2)[1:]
    pathlib.Path(ready_file).write_text(str(home), encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not pathlib.Path(go_file).exists() and time.monotonic() < deadline:
        time.sleep(0.02)
settings_ok = pathlib.Path(settings_path).is_file()
mcp_ok = (home / ".gemini" / "config" / "mcp_config.json").is_file()
print(json.dumps({
    "event": "result",
    "result": {
        "status": "SUCCESS",
        "conversation_id": cid,
        "response": json.dumps({
            "cid": cid,
            "home": str(home),
            "settings": settings_path,
            "settings_ok": settings_ok,
            "mcp_ok": mcp_ok,
        }),
    },
}))
"""


def _agy_home_tracker_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> tuple[LaunchConfig, HostWorkspace, AllowlistTools]:
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    work = tmp_path / "work"
    work.mkdir()
    fake_home = tmp_path / "orig_home"
    fake_home.mkdir()
    script = write_exe(tmp_path / "agy", _FAKE_AGY_HOME_TRACKER)
    allow = AllowlistTools(allow_readonly_builtins=True)
    cfg = LaunchConfig(
        runner="agy",
        model="m",
        effort="low",
        binary_path=script,
        extra_env={"HOME": str(fake_home)},
    )
    return cfg, HostWorkspace(work, writable=False), allow


def test_agy_allowlist_session_reuses_home_across_turns_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    cfg, ws, allow = _agy_home_tracker_setup(tmp_path, monkeypatch, write_exe)

    s1 = Session(cfg, ws, tools=allow, ledger_path=None)
    r1 = s1.turn("one").record
    r2 = s1.turn("two").record
    assert r1.ok and r2.ok and s1.session_id is not None
    i1, i2 = json.loads(r1.reply or ""), json.loads(r2.reply or "")
    assert i1["home"] == i2["home"]
    assert i1["settings"] == i2["settings"]
    assert not Path(i1["home"]).exists()

    s1_resumed = Session(
        cfg, ws, tools=allow, resume_id=s1.session_id, ledger_path=None
    )
    r3 = s1_resumed.turn("three").record
    assert r3.ok
    i3 = json.loads(r3.reply or "")
    assert i3["home"] == i1["home"]
    assert not Path(i3["home"]).exists()

    s2 = Session(cfg, ws, tools=allow, ledger_path=None)
    s2_t1 = json.loads(s2.turn("s2-1").record.reply or "")
    s2_t2 = json.loads(s2.turn("s2-2").record.reply or "")
    assert s2_t1["home"] != i1["home"]
    assert s2_t1["home"] == s2_t2["home"]

    pre1 = json.loads(
        Session(cfg, ws, tools=allow, resume_id="preexisting-conv", ledger_path=None)
        .turn("p1")
        .record.reply
        or ""
    )
    pre2 = json.loads(
        Session(cfg, ws, tools=allow, resume_id="preexisting-conv", ledger_path=None)
        .turn("p2")
        .record.reply
        or ""
    )
    assert pre1["home"] == pre2["home"]
    assert not Path(pre1["home"]).exists()

    o1 = json.loads(
        run(
            "once-1", config=cfg, workspace=ws, tools=allow, ledger_path=None
        ).record.reply
        or ""
    )
    o2 = json.loads(
        run(
            "once-2", config=cfg, workspace=ws, tools=allow, ledger_path=None
        ).record.reply
        or ""
    )
    assert o1["home"] != o2["home"]
    assert not Path(o1["home"]).exists() and not Path(o2["home"]).exists()

    bad = Session(cfg, ws, tools=allow, resume_id="missing-conv", ledger_path=None)
    assert bad.turn("x").record.error_kind == "session_invalid"
    assert bad.session_id is None
    recovered = json.loads(bad.turn("fresh").record.reply or "")
    assert recovered["home"] != pre1["home"]


def test_agy_allowlist_concurrent_resume_falls_back_without_clobbering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    cfg, ws, allow = _agy_home_tracker_setup(tmp_path, monkeypatch, write_exe)

    seed = Session(cfg, ws, tools=allow, ledger_path=None)
    t1_info = json.loads(seed.turn("seed").record.reply or "")
    sid = seed.session_id
    assert sid is not None

    ready = tmp_path / "ready.txt"
    go = tmp_path / "go.txt"
    first_result: list[dict[str, object]] = []

    def run_first() -> None:
        rec = (
            Session(cfg, ws, tools=allow, resume_id=sid, ledger_path=None)
            .turn(f"hold:{ready}:{go}")
            .record
        )
        assert rec.ok, rec.error_message
        first_result.append(json.loads(rec.reply or ""))

    thread = threading.Thread(target=run_first)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready.exists()

    try:
        second = (
            Session(cfg, ws, tools=allow, resume_id=sid, ledger_path=None)
            .turn("overlap")
            .record
        )
        assert second.ok, second.error_message
        second_info = json.loads(second.reply or "")
    finally:
        go.write_text("go", encoding="utf-8")
        thread.join(timeout=10.0)

    assert not thread.is_alive()
    assert len(first_result) == 1
    first_info = first_result[0]
    assert first_info["home"] == t1_info["home"]
    assert first_info["settings_ok"] is True and first_info["mcp_ok"] is True
    assert second_info["home"] != first_info["home"]
    assert not Path(str(first_info["home"])).exists()
    assert not Path(str(second_info["home"])).exists()

    after = json.loads(
        Session(cfg, ws, tools=allow, resume_id=sid, ledger_path=None)
        .turn("after")
        .record.reply
        or ""
    )
    assert after["home"] == t1_info["home"]


def test_claude_mcp_init_failure_aborts_before_model_call_or_timeout(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    model_called = tmp_path / "model_called.txt"
    fake_claude = write_exe(
        tmp_path / "claude",
        f"""#!{sys.executable}
import json, sys, time
from pathlib import Path

mode = sys.stdin.read().strip()
if mode == "failed_hang":
    print(json.dumps({{
        "type": "system",
        "subtype": "init",
        "session_id": "s-fail-hang",
        "mcp_servers": [{{"name": "review", "status": "failed"}}],
    }}), flush=True)
    time.sleep(30)
    Path({str(model_called)!r}).write_text("called", encoding="utf-8")
elif mode == "omitted_hang":
    print(json.dumps({{
        "type": "system",
        "subtype": "init",
        "session_id": "s-omit-hang",
        "mcp_servers": [],
    }}), flush=True)
    time.sleep(30)
    Path({str(model_called)!r}).write_text("called", encoding="utf-8")
elif mode == "no_init_success":
    print(json.dumps({{
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "no tools used",
        "session_id": "s-no-init",
    }}), flush=True)
    time.sleep(30)
    Path({str(model_called)!r}).write_text("called", encoding="utf-8")
""",
    )
    allow = AllowlistTools(
        mcp_servers={"review": McpServer([sys.executable, "-c", "pass"])},
        allowed_mcp_tools=("review/read_file",),
    )
    cfg = LaunchConfig(
        runner="claude",
        model="m",
        binary_path=fake_claude,
        timeout_seconds=10.0,
    )
    ws = HostWorkspace(work)

    started = time.monotonic()
    rec_failed = run(
        "failed_hang", config=cfg, workspace=ws, tools=allow, ledger_path=None
    ).record
    elapsed_failed = time.monotonic() - started
    assert rec_failed.error_kind == "setup_failed"
    assert "review (failed)" in rec_failed.error_message
    assert elapsed_failed < 3.0
    assert not model_called.exists()

    started = time.monotonic()
    rec_omitted = run(
        "omitted_hang", config=cfg, workspace=ws, tools=allow, ledger_path=None
    ).record
    elapsed_omitted = time.monotonic() - started
    assert rec_omitted.error_kind == "setup_failed"
    assert "review (missing)" in rec_omitted.error_message
    assert elapsed_omitted < 3.0
    assert not model_called.exists()

    started = time.monotonic()
    rec_no_init = run(
        "no_init_success", config=cfg, workspace=ws, tools=allow, ledger_path=None
    ).record
    elapsed_no_init = time.monotonic() - started
    assert rec_no_init.error_kind == "setup_failed"
    assert "review" in rec_no_init.error_message
    assert elapsed_no_init < 3.0
    assert not model_called.exists()
