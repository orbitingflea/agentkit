from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    ConfigError,
    HostWorkspace,
    LaunchConfig,
    SandboxWorkspace,
    Session,
    run,
)
from agentkit.agent._argv import _build_argv, builtin_argv
from agentkit.agent._env_hook import (
    HookMount,
    LaunchHookError,
    PreparedLaunch,
    host_bwrap_options,
    prepare_launch,
    resolve_launch_hook,
)
from agentkit.agent._sandbox import (
    _bwrap_options,
    _sandbox_env,
)

_CODEX_TID = "019d0000-0000-7000-8000-000000000001"

_MOCK_HOOK = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

cmd = sys.argv[1]
req = json.loads(sys.stdin.read())
state_dir = Path(os.environ["MOCK_HOOK_STATE"])
state_dir.mkdir(parents=True, exist_ok=True)
log_path = state_dir / "events.jsonl"
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cmd": cmd, "req": req}) + "\\n")

mode = os.environ.get("MOCK_HOOK_BEHAVIOR", "ok")
if cmd == "prepare":
    if mode == "no_account":
        sys.stderr.write(json.dumps({"error": "no_available_account", "retry_after_s": 12}))
        sys.exit(75)
    if mode == "bad_json":
        sys.stdout.write("not-json")
        sys.exit(0)
    if mode == "fail_exit":
        sys.stderr.write("hook exploded")
        sys.exit(1)
    epoch_file = state_dir / "epoch.txt"
    epoch = int(epoch_file.read_text("utf-8")) + 1 if epoch_file.exists() else 1
    epoch_file.write_text(str(epoch), encoding="utf-8")
    account = f"acct-{epoch}"
    extra_env = {"MOCK_ACCOUNT": account, "MOCK_EPOCH": str(epoch)}
    if os.environ.get("MOCK_HOOK_DBUS_EMPTY") == "1":
        extra_env["DBUS_SESSION_BUS_ADDRESS"] = ""
    extra_args = json.loads(os.environ.get("MOCK_HOOK_EXTRA_ARGS", "[]"))
    mounts = json.loads(os.environ.get("MOCK_HOOK_MOUNTS", "[]"))
    resp = {
        "v": 1,
        "lease_id": f"lease-{req['session_id']}",
        "lease_epoch": epoch,
        "host_config_dir": str(state_dir / "cfg" / req["session_id"]),
        "mounts": mounts,
        "env": extra_env,
        "extra_args": extra_args,
    }
    sys.stdout.write(json.dumps(resp))
elif cmd == "release":
    if req.get("native_session_id"):
        by_native = state_dir / "by_native.json"
        mapping = json.loads(by_native.read_text("utf-8")) if by_native.exists() else {}
        mapping[req["native_session_id"]] = req["lease_id"]
        by_native.write_text(json.dumps(mapping), encoding="utf-8")
    sys.stdout.write(json.dumps({"ok": True}))
"""

_HOOK_ENV_FIELDS = {
    "account": "MOCK_ACCOUNT",
    "epoch": "MOCK_EPOCH",
    "codex_home": "CODEX_HOME",
    "automated": "AGENTKIT_AUTOMATED",
    "dbus": "DBUS_SESSION_BUS_ADDRESS",
}


def _write_hook_cli(fake_cli: Callable[..., Path], path: Path) -> Path:
    return fake_cli(
        path,
        claude_sid="claude-native-1",
        agy_cid="agy-native-1",
        env_fields=_HOOK_ENV_FIELDS,
        quota_account="acct-1",
    )


def _read_events(state_dir: Path) -> list[dict[str, Any]]:
    log_path = state_dir / "events.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]


def test_resolve_launch_hook_precedence_and_empty_override() -> None:
    assert resolve_launch_hook({}) is None
    assert resolve_launch_hook({"AGENT_LAUNCH_HOOK": "/bin/h"}) == ("/bin/h",)
    assert resolve_launch_hook(
        {"AGENTKIT_LAUNCH_HOOK": "python3 /tmp/h.py", "AGENT_LAUNCH_HOOK": "/bin/h"}
    ) == ("python3", "/tmp/h.py")
    assert (
        resolve_launch_hook({"AGENTKIT_LAUNCH_HOOK": "", "AGENT_LAUNCH_HOOK": "/bin/h"})
        is None
    )
    with pytest.raises(LaunchHookError) as exc:
        resolve_launch_hook({"AGENTKIT_LAUNCH_HOOK": "'unclosed"})
    assert exc.value.error_kind == "setup_failed"


def test_extra_args_placement_for_all_runners() -> None:
    c = _build_argv(
        "claude", "/x/claude", "m", "high", sandboxed=False, extra_args=["--foo", "1"]
    )[0]
    assert "--foo" in c and c[c.index("--foo") + 1] == "1"

    x = _build_argv(
        "codex", "/x/codex", "m", "high", sandboxed=False, extra_args=["-c", "k=v"]
    )[0]
    assert x[-3:] == ["-c", "k=v", "-"]

    x_res = _build_argv(
        "codex",
        "/x/codex",
        "m",
        "high",
        sandboxed=False,
        persist=True,
        resume_id=_CODEX_TID,
        extra_args=["-c", "k=v"],
    )[0]
    assert x_res[-5:] == ["-c", "k=v", "resume", _CODEX_TID, "-"]

    a = _build_argv(
        "agy",
        "/x/agy",
        "m",
        "high",
        sandboxed=False,
        resume_id="c-1",
        extra_args=["--x"],
    )[0]
    assert a[-3:] == ["--x", "--conversation", "c-1"]

    sb_x = builtin_argv("codex", "/x/codex", "m", "high", extra_args=["-c", "k=v"])
    assert sb_x[-3:] == ["-c", "k=v", "-"]


def test_run_ephemeral_and_agent_launch_hook_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _MOCK_HOOK)
    cli = _write_hook_cli(fake_cli, tmp_path / "bin" / "codex")

    monkeypatch.setenv("AGENT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))
    monkeypatch.setenv("CODEX_HOME", "/should/be/unset")
    monkeypatch.setenv("MOCK_HOOK_EXTRA_ARGS", json.dumps(["-c", "foo=1"]))

    cfg = LaunchConfig(runner="codex", model="gpt-5", binary_path=cli)
    rec = run(
        "hello", config=cfg, workspace=HostWorkspace(work), ledger_path=None
    ).record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["account"] == "acct-1"
    assert data["codex_home"] is None
    assert data["automated"] == "1"
    assert "-c" in data["argv"] and "foo=1" in data["argv"]
    assert data["argv"][-1] == "-"

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release"]
    prep = events[0]["req"]
    assert prep["v"] == 1
    assert prep["provider"] == "codex"
    assert prep["lane"] == "call"
    assert prep["model"] == "gpt-5"
    assert prep["mode"] == "host"
    assert prep["ephemeral"] is True
    assert prep["cwd"] == str(work.resolve())
    rel = events[1]["req"]
    assert rel["lease_id"] == f"lease-{prep['session_id']}"
    assert rel["lease_epoch"] == 1
    assert rel["reason"] == "completed"
    assert rel["native_session_id"] == _CODEX_TID
    assert "report" not in rel


def test_prepare_no_available_account_and_invalid_responses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _MOCK_HOOK)
    cli = _write_hook_cli(fake_cli, tmp_path / "bin" / "claude")

    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))
    monkeypatch.setenv("MOCK_HOOK_BEHAVIOR", "no_account")

    cfg = LaunchConfig(runner="claude", model="sonnet", binary_path=cli)
    rec = run("hi", config=cfg, workspace=HostWorkspace(work), ledger_path=None).record
    assert not rec.ok
    assert rec.error_kind == "model_busy"
    assert "no_available_account" in rec.error_message
    assert "retry_after_s=12" in rec.error_message
    assert [e["cmd"] for e in _read_events(state)] == ["prepare"]

    monkeypatch.setenv("MOCK_HOOK_BEHAVIOR", "bad_json")
    rec2 = run("hi", config=cfg, workspace=HostWorkspace(work), ledger_path=None).record
    assert rec2.error_kind == "setup_failed"

    monkeypatch.setenv("MOCK_HOOK_BEHAVIOR", "fail_exit")
    rec3 = run("hi", config=cfg, workspace=HostWorkspace(work), ledger_path=None).record
    assert rec3.error_kind == "setup_failed"

    with pytest.raises(LaunchHookError) as exc:
        prepare_launch(
            ("/nonexistent/agentkit-hook-bin",),
            session_id="s1",
            provider="claude",
            lane="call",
            model="m",
            cwd=str(work),
            mode="host",
            ephemeral=True,
            env={},
        )
    assert exc.value.error_kind == "setup_failed"


def test_session_multiturn_per_launch_lease_and_quota_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _MOCK_HOOK)
    cli = _write_hook_cli(fake_cli, tmp_path / "bin" / "claude")

    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)
    sess = Session(cfg, HostWorkspace(work), ledger_path=None)
    r1 = sess.turn("QUOTA fail turn 1").record
    assert not r1.ok and r1.error_kind == "quota_exhausted"

    r2 = sess.turn("ok turn 2").record
    assert r2.ok, r2.error_message
    assert json.loads(r2.reply or "")["account"] == "acct-2"

    r3 = sess.turn("ok turn 3").record
    assert r3.ok, r3.error_message
    assert json.loads(r3.reply or "")["account"] == "acct-3"
    assert sess.session_id == "claude-native-1"

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release"] * 3
    prep1, rel1, prep2, rel2, prep3, rel3 = (e["req"] for e in events)
    assert len({prep1["session_id"], prep2["session_id"], prep3["session_id"]}) == 3
    assert prep1["ephemeral"] is False and prep1["lane"] == "long"
    assert "resume_id" not in prep1
    assert rel1["reason"] == "error"
    assert rel1["report"] == {"error_kind": "quota_exhausted", "rate_limit": True}
    assert rel2["reason"] == "completed"
    assert rel2["native_session_id"] == "claude-native-1"
    assert prep3["resume_id"] == "claude-native-1"
    assert rel3["lease_epoch"] == 3
    assert rel3["reason"] == "completed"
    assert rel3["native_session_id"] == "claude-native-1"


def test_cross_session_resume_passes_resume_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _MOCK_HOOK)
    cli = _write_hook_cli(fake_cli, tmp_path / "bin" / "claude")

    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)
    s1 = Session(cfg, HostWorkspace(work), ledger_path=None)
    assert s1.turn("first").record.ok
    native_id = s1.session_id
    assert native_id == "claude-native-1"

    s2 = Session(cfg, HostWorkspace(work), resume_id=native_id, ledger_path=None)
    assert s2.turn("second").record.ok

    events = _read_events(state)
    prep_s1, rel_s1, prep_s2, rel_s2 = (e["req"] for e in events)
    assert prep_s1["session_id"] != prep_s2["session_id"]
    assert rel_s1["native_session_id"] == native_id
    assert prep_s2["resume_id"] == native_id
    assert rel_s2["native_session_id"] == native_id


def test_host_and_sandbox_bwrap_option_builders(tmp_path: Path) -> None:
    prepared = PreparedLaunch(
        hook_cmd=("/bin/hook",),
        lease_id="l1",
        lease_epoch=1,
        host_config_dir=str(tmp_path / "cfg"),
        mounts=(
            HookMount(src="/host/cfg", dst="/home/u/.claude", rw=True),
            HookMount(src="/host/tmpl", dst="/host/tmpl", rw=False),
        ),
        env={"CLAUDE_CONFIG_DIR": "/home/u/.claude", "DBUS_SESSION_BUS_ADDRESS": ""},
        extra_args=(),
    )
    opts = host_bwrap_options(
        prepared,
        extra_env={"AGENTKIT_AUTOMATED": "1"},
        unset_env=("CODEX_HOME",),
    )
    assert opts[:4] == ["--dev-bind", "/", "/", "--die-with-parent"]
    assert ["--bind", "/host/cfg", "/home/u/.claude"] == opts[4:7]
    assert ["--ro-bind", "/host/tmpl", "/host/tmpl"] == opts[7:10]
    assert ["--unsetenv", "CODEX_HOME"] == opts[10:12]

    ws = SandboxWorkspace({})
    sb_env = _sandbox_env(
        LaunchConfig(runner="codex", model="m", extra_env={"CODEX_HOME": "/bad"}),
        ws,
        "/usr/bin:/bin",
        hook_env={"HOOK_KEY": "ok"},
        unset_codex_home=True,
    )
    assert "CODEX_HOME" not in sb_env
    assert sb_env["HOOK_KEY"] == "ok"
    assert sb_env["HOME"] == "/tmp/sandbox-home"
    sb_opts = _bwrap_options(ws, tmp_path, (), sb_env, hook_mounts=prepared.mounts)
    assert "--bind" in sb_opts and "/host/cfg" in sb_opts
    assert "--ro-bind" in sb_opts and "/host/tmpl" in sb_opts
    assert sb_opts.count("bwrap") == 0


def test_hook_unset_zero_behavior_change(
    tmp_path: Path, fake_cli: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cli = _write_hook_cli(fake_cli, tmp_path / "bin" / "claude")
    cfg = LaunchConfig(runner="claude", model="m", binary_path=cli, lane="short")
    rec = run(
        "hi", config=cfg, workspace=HostWorkspace(work), ledger_path=None, lane="short"
    ).record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["account"] is None
    assert data["automated"] == "1"
    sess_rec = (
        Session(cfg, HostWorkspace(work), ledger_path=None, lane="short")
        .turn("hi")
        .record
    )
    assert sess_rec.ok, sess_rec.error_message
    assert json.loads(sess_rec.reply or "")["account"] is None


def test_lane_override_and_precedence_for_run_and_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _MOCK_HOOK)
    cli = _write_hook_cli(fake_cli, tmp_path / "bin" / "claude")

    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    ws = HostWorkspace(work)
    cfg_default = LaunchConfig(runner="claude", model="opus", binary_path=cli)
    cfg_short = LaunchConfig(
        runner="claude", model="opus", binary_path=cli, lane="short"
    )
    cfg_long = LaunchConfig(runner="claude", model="opus", binary_path=cli, lane="long")

    assert run("1", config=cfg_short, workspace=ws, ledger_path=None).record.ok
    assert run(
        "2", config=cfg_long, workspace=ws, ledger_path=None, lane="short"
    ).record.ok
    assert run(
        "3", config=cfg_default, workspace=ws, ledger_path=None, lane="long"
    ).record.ok

    s_cfg = Session(cfg_short, ws, ledger_path=None)
    assert s_cfg.turn("4").record.ok
    assert s_cfg.turn("5").record.ok

    s_override = Session(cfg_long, ws, ledger_path=None, lane="short")
    assert s_override.turn("6").record.ok

    s_call = Session(cfg_default, ws, ledger_path=None, lane="call")
    assert s_call.turn("7").record.ok

    lanes = [e["req"]["lane"] for e in _read_events(state) if e["cmd"] == "prepare"]
    assert lanes == ["short", "short", "long", "short", "short", "short", "call"]


@pytest.mark.usefixtures("require_bwrap")
def test_lane_override_in_sandbox_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _MOCK_HOOK)
    cli = _write_hook_cli(fake_cli, tmp_path / "bin" / "claude")

    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    ws = SandboxWorkspace({})
    cfg_default = LaunchConfig(runner="claude", model="opus", binary_path=cli)
    cfg_short = LaunchConfig(
        runner="claude", model="opus", binary_path=cli, lane="short"
    )

    assert run("a", config=cfg_default, workspace=ws, ledger_path=None).record.ok
    assert run("b", config=cfg_short, workspace=ws, ledger_path=None).record.ok
    assert run(
        "c", config=cfg_short, workspace=ws, ledger_path=None, lane="long"
    ).record.ok

    preps = [e["req"] for e in _read_events(state) if e["cmd"] == "prepare"]
    assert [p["lane"] for p in preps] == ["call", "short", "long"]
    assert all(p["mode"] == "sandbox" for p in preps)


@pytest.mark.parametrize("bad", ["", "fast", "SHORT", 123, True])
def test_lane_validation_rejects_invalid_values(tmp_path: Path, bad: Any) -> None:
    ws = HostWorkspace(tmp_path)
    cfg = LaunchConfig(runner="claude", model="opus")
    with pytest.raises(ConfigError, match="unknown lane"):
        LaunchConfig(runner="claude", model="opus", lane=bad)
    with pytest.raises(ConfigError, match="unknown lane"):
        run("hi", config=cfg, workspace=ws, ledger_path=None, lane=bad)
    with pytest.raises(ConfigError, match="unknown lane"):
        Session(cfg, ws, ledger_path=None, lane=bad)
