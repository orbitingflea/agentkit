from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from agentkit.agent import (
    AllowlistTools,
    ConfigError,
    HostWorkspace,
    LaunchConfig,
    McpServer,
    OneShotRequest,
    RunnerKind,
    SandboxWorkspace,
    read_call,
    run,
)
from agentkit.agent._argv import builtin_argv
from agentkit.agent._builtin import SpawnPlan
from agentkit.agent._env_hook import HookMount, PreparedLaunch
from agentkit.agent._host import run_host
from agentkit.agent._sandbox import (
    _SANDBOX_ALLOWLIST_HOME,
    _SANDBOX_HOME,
    _plan_sandbox,
    _python_runtime_binds,
    _write_box,
    run_sandboxed,
)


def test_sandbox_workspace_accepts_allowlists() -> None:
    cfg = LaunchConfig(runner="claude", model="m")
    ws = SandboxWorkspace({})
    for allow in (
        AllowlistTools(mcp_servers={"helper": McpServer(["python3", "/m.py"])}),
        AllowlistTools(allow_readonly_builtins=False),
        AllowlistTools(allow_readonly_builtins=True),
    ):
        req = OneShotRequest("c2", cfg, ws, allow, "hi", 10.0)
        assert req.tools is allow


def test_sandbox_mounts_only_mcp_server_file_not_parent_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = tmp_path / "tools" / "bin" / "helper"
    server.parent.mkdir(parents=True)
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    monkeypatch.setenv("PATH", f"{server.parent}:/usr/bin:/bin")
    tools = AllowlistTools(
        mcp_servers={"helper": McpServer(["helper"])}, allowed_mcp_tools=("helper/x",)
    )
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    req = OneShotRequest("c3", LaunchConfig("codex", "m"), ws, tools, "hi", 10.0)
    with _plan_sandbox(
        req, ws, "codex", (), (), "/usr/bin/true", "/usr/bin/bwrap", None
    ) as plan:
        assert plan.bwrap is not None
        expected = os.path.abspath(server)
        assert expected in plan.bwrap.options
        assert str(tmp_path / "tools") not in plan.bwrap.options
        assert str(tmp_path / "tools" / "bin") not in plan.bwrap.options
        assert f'mcp_servers.helper.command="{expected}"' in plan.argv


def test_sandbox_mcp_symlink_preserves_invocation_name_and_keeps_path_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    interp = write_exe(tmp_path / "interp" / "bin" / "shwrap", "#!/bin/sh\n")
    target = write_exe(tmp_path / "real" / "bin" / "multicall", f"#!{interp}\n")
    link_dir = tmp_path / "links" / "bin"
    link_dir.mkdir(parents=True)
    applet = link_dir / "applet"
    applet.symlink_to(target)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.chdir(tmp_path / "links")
    tools = AllowlistTools(
        mcp_servers={"helper": McpServer(["./bin/applet"])},
        allowed_mcp_tools=("helper/ping",),
    )
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    req = OneShotRequest("c3b", LaunchConfig("codex", "m"), ws, tools, "hi", 10.0)
    with _plan_sandbox(
        req, ws, "codex", (), (), "/usr/bin/true", "/usr/bin/bwrap", None
    ) as plan:
        assert plan.bwrap is not None
        opts = list(plan.bwrap.options)
        expected = os.path.abspath(applet)
        assert f'mcp_servers.helper.command="{expected}"' in plan.argv
        assert expected in opts
        assert str(interp) in opts
        assert str(tmp_path / "links") not in opts
        assert str(tmp_path / "real") not in opts
        assert str(tmp_path / "interp") not in opts
        path_idx = opts.index("PATH")
        assert opts[path_idx + 1] == "/usr/bin:/bin"


def test_python_runtime_binds_excludes_caller_venv() -> None:
    base = getattr(sys, "_base_executable", None) or sys.executable
    binds = _python_runtime_binds(os.path.realpath(base))
    if os.path.realpath(sys.prefix) != os.path.realpath(sys.base_prefix):
        venv_root = Path(os.path.realpath(sys.prefix))
        assert not any(bind.is_relative_to(venv_root) for bind in binds)


_MCP_RUNNER_CLI = """#!/usr/bin/env python3
import json, os, subprocess, sys, tomllib
from pathlib import Path

name = os.path.basename(sys.argv[0])
argv = sys.argv[1:]
if name == "claude":
    cfg = Path(argv[argv.index("--mcp-config") + 1])
    srv = json.loads(cfg.read_text())["mcpServers"]["helper"]
    cmd = [srv["command"], *srv.get("args", [])]
elif name == "agy":
    cfg = Path.home() / ".gemini" / "config" / "mcp_config.json"
    srv = json.loads(cfg.read_text())["mcpServers"]["helper"]
    cmd = [srv["command"], *srv.get("args", [])]
else:
    cfg = {}
    for i, arg in enumerate(argv):
        if arg == "-c":
            k, _, v = argv[i + 1].partition("=")
            cfg[k] = tomllib.loads("v=" + v)["v"]
    cmd = [cfg["mcp_servers.helper.command"], *cfg["mcp_servers.helper.args"]]

done = subprocess.run(cmd, capture_output=True, text=True)
if done.returncode:
    sys.exit(done.stderr or f"exit {done.returncode}")
payload = json.dumps(
    {
        "cwd": os.getcwd(),
        "command": cmd[0],
        "output": done.stdout.strip(),
        "secret_visible": os.path.exists("SECRET_PATH"),
        "sibling_visible": os.path.exists("SIBLING_PATH"),
    }
)
if name == "claude":
    print(json.dumps({"type": "system", "subtype": "init", "session_id": "s-1", "mcp_servers": [{"name": "helper", "status": "connected"}]}))
    print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": payload}))
elif name == "agy":
    print(json.dumps({"status": "SUCCESS", "response": payload}))
else:
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": payload}}))
    print(json.dumps({"type": "turn.completed", "usage": {}}))
"""


@pytest.mark.usefixtures("require_bwrap")
@pytest.mark.parametrize("runner", ["claude", "codex", "agy"])
def test_sandbox_relative_mcp_command_runs_without_exposing_parent_dirs(
    runner: RunnerKind,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    proj = tmp_path / "project"
    helper = write_exe(proj / "bin" / "helper", '#!/bin/sh\necho "ran:$1"\n')
    secret_file = proj / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")
    sibling_file = proj / "bin" / "sibling.txt"
    sibling_file.write_text("SIBLING_SECRET", encoding="utf-8")
    cli = write_exe(
        tmp_path / "cli" / "bin" / runner,
        _MCP_RUNNER_CLI.replace("SECRET_PATH", str(secret_file.resolve())).replace(
            "SIBLING_PATH", str(sibling_file.resolve())
        ),
    )
    monkeypatch.chdir(proj)
    tools = AllowlistTools(
        mcp_servers={"helper": McpServer(["./bin/helper", "arg1"])},
        allowed_mcp_tools=("helper/ping",),
    )
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    cfg = LaunchConfig(runner=runner, model="m", binary_path=cli)
    record = run("hi", config=cfg, workspace=ws, tools=tools, ledger_path=None).record
    assert record.ok and record.reply is not None, record.error_message
    seen = json.loads(record.reply)
    assert seen["cwd"] == "/work"
    assert seen["command"] == os.path.abspath(helper)
    assert seen["output"] == "ran:arg1"
    assert seen["secret_visible"] is False
    assert seen["sibling_visible"] is False


def test_sandbox_keeps_sandbox_only_mcp_command_unchanged(tmp_path: Path) -> None:
    tools = AllowlistTools(
        mcp_servers={"helper": McpServer(["/code/helper", "--flag"])},
        allowed_mcp_tools=("helper/ping",),
    )
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    req = OneShotRequest("c4", LaunchConfig("codex", "m"), ws, tools, "hi", 10.0)
    with _plan_sandbox(
        req, ws, "codex", (), (), "/usr/bin/true", "/usr/bin/bwrap", None
    ) as plan:
        assert 'mcp_servers.helper.command="/code/helper"' in plan.argv


@pytest.mark.parametrize("workspace_kind", ["sandbox", "host"])
@pytest.mark.parametrize(
    "secret",
    ["MCPSECRET-line1\nMCPSECRET-line2", "MCPSECRET-\x01-control-token"],
)
def test_codex_mcp_env_secret_masked_on_pre_yield_setup_error(
    workspace_kind: str,
    secret: str,
    tmp_path: Path,
    write_exe: Callable[..., Path],
) -> None:
    if workspace_kind == "sandbox" and shutil.which("bwrap") is None:
        pytest.skip("bwrap unavailable")
    cli = write_exe(tmp_path / "codex", "#!/bin/sh\nexit 0\n")
    ledger = tmp_path / "calls.sqlite"
    tools = AllowlistTools(
        mcp_servers={"srv": McpServer(["/usr/bin/true"], {"TOK": secret})},
        allowed_mcp_tools=("srv/ping",),
    )
    ws = (
        SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
        if workspace_kind == "sandbox"
        else HostWorkspace(tmp_path)
    )
    cfg = LaunchConfig(runner="codex", model="m", binary_path=cli)
    res = run(
        f"token={secret}",
        config=cfg,
        workspace=ws,
        tools=tools,
        ledger_path=ledger,
    )
    assert res.record.error_kind == "setup_failed"
    assert "control or surrogate" in res.record.error_message
    assert "MCPSECRET-" not in res.record.error_message
    assert "MCPSECRET-" not in (res.record.prompt or "")
    stored = read_call(res.record.call_id, ledger_path=ledger)
    assert stored is not None
    assert "control or surrogate" in stored.error_message
    assert "MCPSECRET-" not in stored.error_message
    assert "MCPSECRET-" not in (stored.prompt or "")


def test_run_sandboxed_and_host_codex_register_mcp_secrets_before_plan_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    cli = write_exe(tmp_path / "codex", "#!/bin/sh\nexit 0\n")
    secret = "MCPSECRET-early-failure-token"
    tools = AllowlistTools(
        mcp_servers={"srv": McpServer(["/usr/bin/true"], {"TOK": secret})},
        allowed_mcp_tools=("srv/ping",),
    )

    @contextlib.contextmanager
    def failing_plan(
        *_args: object, **_kwargs: object
    ) -> Generator[SpawnPlan, None, None]:
        raise ConfigError(f"bad value: {secret}")
        yield

    monkeypatch.setattr("agentkit.agent._sandbox._plan_sandbox", failing_plan)
    monkeypatch.setattr("agentkit.agent._host._plan_host", failing_plan)

    cfg = LaunchConfig("codex", "m", binary_path=cli)
    sb_ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    sb_res = run_sandboxed(OneShotRequest("c5", cfg, sb_ws, tools, "hi", 5.0))
    assert sb_res.error_kind == "setup_failed"
    assert secret in sb_res.secrets

    host_ws = HostWorkspace(tmp_path)
    host_res = run_host(OneShotRequest("c6", cfg, host_ws, tools, "hi", 5.0))
    assert host_res.error_kind == "setup_failed"
    assert secret in host_res.secrets


def test_sandbox_builtin_argv_and_agy_box_for_allowlist(tmp_path: Path) -> None:
    no_tools = AllowlistTools(allow_readonly_builtins=False)
    ro_tools = AllowlistTools(allow_readonly_builtins=True)

    c_no = builtin_argv("claude", "/x/claude", "m", "medium", tools=no_tools)
    assert "--restricted" in c_no
    assert "--safe-mode" in c_no
    assert c_no[c_no.index("--tools") + 1] == ""
    assert "--permission-mode" in c_no and "dontAsk" in c_no
    assert "bypassPermissions" not in c_no

    c_ro = builtin_argv("claude", "/x/claude", "m", "medium", tools=ro_tools)
    assert "--setting-sources" in c_ro and "--safe-mode" in c_ro
    assert c_ro[c_ro.index("--tools") + 1] == "Read,Glob,Grep"

    x_no = builtin_argv("codex", "/x/codex", "m", "medium", tools=no_tools)
    assert "--dangerously-bypass-approvals-and-sandbox" in x_no
    assert "--ignore-user-config" in x_no
    assert "shell_tool" in x_no and "view_image" in x_no

    x_ro = builtin_argv("codex", "/x/codex", "m", "medium", tools=ro_tools)
    assert "--ignore-user-config" in x_ro
    assert "shell_tool" not in x_ro

    a_no = builtin_argv(
        "agy",
        "/x/agy",
        "m",
        "medium",
        tools=no_tools,
        allowlist_dir=Path(_SANDBOX_ALLOWLIST_HOME),
    )
    assert "--agent" in a_no and "agentkit_allowlist" in a_no
    assert (
        a_no[a_no.index("--settings") + 1] == f"{_SANDBOX_ALLOWLIST_HOME}/settings.json"
    )
    assert "--dangerously-skip-permissions" not in a_no

    box = tmp_path / "box"
    box.mkdir()
    _write_box(box, [], runner="agy", tools=no_tools)
    allowlist = box / "allowlist"
    agent_md = (
        allowlist / ".gemini" / "config" / "agents" / "agentkit_allowlist.md"
    ).read_text(encoding="utf-8")
    assert "tools: []" in agent_md
    assert json.loads(
        (allowlist / ".gemini" / "config" / "mcp_config.json").read_text(
            encoding="utf-8"
        )
    ) == {"mcpServers": {}}
    assert os.readlink(allowlist / ".gemini" / "antigravity-cli") == (
        f"{_SANDBOX_HOME}/.gemini/antigravity-cli"
    )
    settings = json.loads((allowlist / "settings.json").read_text(encoding="utf-8"))
    assert "read_file(*)" in settings["permissions"]["deny"]

    # Launch hook mounting .gemini over _SANDBOX_HOME/.gemini must not hide allowlist files.
    hook_gemini = tmp_path / "hook-gemini"
    hook_gemini.mkdir()
    (hook_gemini / "cred.txt").write_text("tok", encoding="utf-8")
    prepared = PreparedLaunch(
        hook_cmd=("hook",),
        lease_id="l1",
        lease_epoch=1,
        host_config_dir=str(hook_gemini),
        mounts=(
            HookMount(src=str(hook_gemini), dst=f"{_SANDBOX_HOME}/.gemini", rw=True),
        ),
        env={},
        extra_args=(),
    )
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    req = OneShotRequest("c1", LaunchConfig("agy", "m"), ws, no_tools, "hi", 10.0)
    with _plan_sandbox(
        req,
        ws,
        "agy",
        (),
        (),
        "/usr/bin/true",
        "/usr/bin/bwrap",
        prepared,
    ) as plan:
        assert plan.bwrap is not None
        bwrap_args = list(plan.bwrap.options)
        assert _SANDBOX_ALLOWLIST_HOME in bwrap_args
        home_idx = bwrap_args.index("HOME")
        assert bwrap_args[home_idx + 1] == _SANDBOX_ALLOWLIST_HOME
        assert (hook_gemini / "antigravity-cli").is_dir()
        al_bind_idx = bwrap_args.index(_SANDBOX_ALLOWLIST_HOME)
        al_host_dir = Path(bwrap_args[al_bind_idx - 1])
        assert (
            al_host_dir / ".gemini" / "config" / "agents" / "agentkit_allowlist.md"
        ).is_file()
        assert os.readlink(al_host_dir / ".gemini" / "cred.txt") == (
            f"{_SANDBOX_HOME}/.gemini/cred.txt"
        )
