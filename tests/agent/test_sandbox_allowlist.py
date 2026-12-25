from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentkit.agent import (
    AllowlistTools,
    ConfigError,
    LaunchConfig,
    McpServer,
    OneShotRequest,
    SandboxWorkspace,
    check_input_limit,
    estimate_input_tokens,
    resolve_max_input_tokens,
    run,
)
from agentkit.agent._argv import builtin_argv
from agentkit.agent._env_hook import HookMount, PreparedLaunch
from agentkit.agent._sandbox import (
    _SANDBOX_ALLOWLIST_HOME,
    _SANDBOX_HOME,
    _plan_sandbox,
    _write_box,
)


def test_sandbox_workspace_allowlist_rules() -> None:
    cfg = LaunchConfig(runner="claude", model="m")
    ws = SandboxWorkspace({})
    with_mcp = AllowlistTools(mcp_servers={"helper": McpServer(["python3", "/m.py"])})
    with pytest.raises(ConfigError, match="mcp_servers"):
        run("hi", config=cfg, workspace=ws, tools=with_mcp, ledger_path=None)
    with pytest.raises(ConfigError, match="mcp_servers"):
        OneShotRequest("c1", cfg, ws, with_mcp, "hi", 10.0)

    for allow in (
        AllowlistTools(allow_readonly_builtins=False),
        AllowlistTools(allow_readonly_builtins=True),
    ):
        req = OneShotRequest("c2", cfg, ws, allow, "hi", 10.0)
        assert req.tools is allow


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


def test_public_input_limit_exports_reflect_allowlist_overhead(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    no_tools = AllowlistTools(allow_readonly_builtins=False)
    prompt = "x" * 135_000
    assert resolve_max_input_tokens("claude-haiku-5-5", None) == 95_000
    assert estimate_input_tokens(prompt, tools=no_tools) < 95_000
    assert check_input_limit("claude-haiku-5-5", None, prompt, tools=no_tools) is None
    blocked = check_input_limit("claude-haiku-5-5", None, prompt)
    assert blocked is not None and blocked.error_kind == "input_too_large"
