from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from agentkit.agent import (
    AllowlistTools,
    ConfigError,
    McpServer,
)
from agentkit.agent._agy_home import record_agy_session_token, resolve_agy_session_token
from agentkit.agent._allowlist import active_server_tools, prepare_allowlist
from agentkit.agent._argv import _build_argv


def test_mcp_server_freezes_and_validates() -> None:
    cmd = ["python3", "-m", "demo"]
    env = {"KEY": "val", "EMPTY": ""}
    srv = McpServer(cmd, env)
    cmd.append("extra")
    env["KEY"] = "changed"
    assert srv.command == ("python3", "-m", "demo")
    assert isinstance(srv.env, MappingProxyType)
    assert dict(srv.env) == {"KEY": "val", "EMPTY": ""}
    assert dict(McpServer(["prog"]).env) == {}

    bad_cases: list[dict[str, Any]] = [
        {"command": []},
        {"command": "python3"},
        {"command": b"python3"},
        {"command": [""]},
        {"command": ["a\0b"]},
        {"command": ["bad\ud800"]},
        {"command": ["ok"], "env": {"A=B": "1"}},
        {"command": ["ok"], "env": {"": "1"}},
        {"command": ["ok"], "env": {"A": "x\0y"}},
        {"command": ["ok"], "env": [("A", "1")]},
        {"command": ["python3", "${HOME}/srv.py"]},
        {"command": ["ok"], "env": {"TOK": "val_${HOME}"}},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ConfigError):
            McpServer(**kwargs)


def test_allowlist_tools_freezes_and_validates() -> None:
    s1 = McpServer(["python3", "srv.py"], {"A": "1"})
    servers = {"helper-1": s1, "unused": McpServer(["python3", "other.py"])}
    tools_list = ["helper-1/ping_helper", "helper-1/ping_helper", "helper-1/read-log"]
    allow = AllowlistTools(
        mcp_servers=servers,
        allowed_mcp_tools=tools_list,
        allow_readonly_builtins=False,
    )
    servers["extra"] = s1
    tools_list.append("helper-1/more")
    assert isinstance(allow.mcp_servers, MappingProxyType)
    assert list(allow.mcp_servers) == ["helper-1", "unused"]
    assert allow.allowed_mcp_tools == (
        "helper-1/ping_helper",
        "helper-1/ping_helper",
        "helper-1/read-log",
    )
    assert allow.allow_readonly_builtins is False
    assert active_server_tools(allow) == {
        "helper-1": ("ping_helper", "read-log"),
    }

    default = AllowlistTools()
    assert dict(default.mcp_servers) == {}
    assert default.allowed_mcp_tools == ()
    assert default.allow_readonly_builtins is True

    # Empty allowed_mcp_tools is valid and fail-closed (grants zero MCP tools).
    zero = AllowlistTools(mcp_servers={"helper": s1})
    assert active_server_tools(zero) == {}

    bad_cases: list[dict[str, Any]] = [
        {"mcp_servers": [("h", s1)]},
        {"mcp_servers": {"": s1}},
        {"mcp_servers": {"bad__name": s1}},
        {"mcp_servers": {"bad.name": s1}},
        {"mcp_servers": {"-bad": s1}},
        {"mcp_servers": {"h": "not-a-server"}},
        {"mcp_servers": {"h": s1}, "allowed_mcp_tools": "h/ping"},
        {"mcp_servers": {}, "allowed_mcp_tools": ("h/ping",)},
        {"mcp_servers": {"h": s1}, "allowed_mcp_tools": ("other/ping",)},
        {"mcp_servers": {"h": s1}, "allowed_mcp_tools": ("ping",)},
        {"mcp_servers": {"h": s1}, "allowed_mcp_tools": ("h/*",)},
        {"mcp_servers": {"h": s1}, "allowed_mcp_tools": ("h/a/b",)},
        {"mcp_servers": {"h": s1}, "allowed_mcp_tools": ("h/bad.tool",)},
        {"mcp_servers": {"h": s1}, "allowed_mcp_tools": ("h/-bad",)},
        {"allow_readonly_builtins": 1},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ConfigError):
            AllowlistTools(**kwargs)


def test_claude_allowlist_argv_and_temp_config(tmp_path: Path) -> None:
    srv = McpServer(["python3", "/srv/mcp.py", "--flag"], {"TOK": "v1"})
    unused = McpServer(["python3", "/srv/unused.py"])
    allow = AllowlistTools(
        mcp_servers={"helper": srv, "unused": unused},
        allowed_mcp_tools=("helper/ping_helper", "helper/ping_helper"),
        allow_readonly_builtins=True,
    )
    with prepare_allowlist("claude", allow) as root:
        assert root is not None and root.is_dir()
        mcp_file = root / "mcp.json"
        assert stat.S_IMODE(mcp_file.stat().st_mode) == 0o600
        data = json.loads(mcp_file.read_text("utf-8"))
        assert data == {
            "mcpServers": {
                "helper": {
                    "command": "python3",
                    "args": ["/srv/mcp.py", "--flag"],
                    "env": {"TOK": "v1"},
                }
            }
        }
        argv = _build_argv(
            "claude",
            "/x/claude",
            "m",
            "low",
            sandboxed=False,
            tools=allow,
            allowlist_dir=root,
        )[0]
        assert argv[argv.index("--output-format") + 1] == "stream-json"
        assert "--verbose" in argv
        assert "--restricted" not in argv
        assert argv[argv.index("--setting-sources") + 1] == ""
        assert "--strict-mcp-config" in argv
        assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
        assert argv[argv.index("--tools") + 1] == "Read,Glob,Grep"
        assert argv[argv.index("--mcp-config") + 1] == str(mcp_file)
        deny_settings = json.loads(argv[argv.index("--settings") + 1])
        pat = f"//{root.as_posix().lstrip('/')}/**"
        assert deny_settings == {
            "permissions": {"deny": [f"Read({pat})", f"Grep({pat})", f"Glob({pat})"]}
        }
        assert "--allowedTools=Read,Glob,Grep,mcp__helper__ping_helper" in argv
    assert not root.exists()

    # Read-only built-ins with no MCP servers still allow Read,Glob,Grep outside cwd.
    ro_only = AllowlistTools(allow_readonly_builtins=True)
    with prepare_allowlist("claude", ro_only) as root_ro:
        assert root_ro is None
        argv_ro = _build_argv(
            "claude", "/x/claude", "m", "low", sandboxed=False, tools=ro_only
        )[0]
        assert argv_ro[argv_ro.index("--output-format") + 1] == "json"
        assert "--verbose" not in argv_ro
        assert "--restricted" not in argv_ro
        assert argv_ro[argv_ro.index("--setting-sources") + 1] == ""
        assert "--settings" not in argv_ro
        assert argv_ro[argv_ro.index("--tools") + 1] == "Read,Glob,Grep"
        assert "--mcp-config" not in argv_ro
        assert "--allowedTools=Read,Glob,Grep" in argv_ro

    # Empty allowed_mcp_tools with no read-only built-ins keeps --restricted and emits no --mcp-config/--allowedTools.
    no_mcp = AllowlistTools(mcp_servers={"helper": srv}, allow_readonly_builtins=False)
    with prepare_allowlist("claude", no_mcp) as root_none:
        assert root_none is None
        argv2 = _build_argv(
            "claude", "/x/claude", "m", "low", sandboxed=False, tools=no_mcp
        )[0]
        assert "--restricted" in argv2
        assert argv2[argv2.index("--tools") + 1] == ""
        assert "--mcp-config" not in argv2
        assert not any(a.startswith("--allowedTools") for a in argv2)

    with pytest.raises(ConfigError, match="allowlist_dir"):
        _build_argv("claude", "/x/claude", "m", "low", sandboxed=False, tools=allow)


def test_codex_allowlist_argv_and_resume_ordering() -> None:
    srv = McpServer(["python3", "/srv/mcp.py"], {"VAR": 'a "b" \\ c'})
    allow = AllowlistTools(
        mcp_servers={"my-helper": srv, "unused": McpServer(["python3", "u.py"])},
        allowed_mcp_tools=("my-helper/ping_helper",),
        allow_readonly_builtins=False,
    )
    with prepare_allowlist("codex", allow) as root:
        assert root is None
    tid = "019d0000-0000-7000-8000-000000000001"
    argv = _build_argv(
        "codex",
        "/x/codex",
        "m",
        "low",
        sandboxed=False,
        cwd=Path("/repo"),
        writable=True,
        persist=True,
        resume_id=tid,
        tools=allow,
    )[0]
    resume_idx = argv.index("resume")
    assert argv[argv.index("--sandbox") + 1] == "read-only"
    assert argv.index("--ignore-user-config") < resume_idx
    assert argv.index("--ignore-rules") < resume_idx
    assert 'web_search="disabled"' in argv
    for feat in (
        "image_generation",
        "goals",
        "browser_use",
        "computer_use",
        "hooks",
        "sleep_tool",
        "shell_tool",
        "view_image",
    ):
        assert any(
            argv[i] == "--disable" and argv[i + 1] == feat
            for i in range(resume_idx - 1)
        )
    assert 'mcp_servers.my-helper.command="python3"' in argv
    assert 'mcp_servers.my-helper.args=["/srv/mcp.py"]' in argv
    assert 'mcp_servers.my-helper.env={"VAR"="a \\"b\\" \\\\ c"}' in argv
    assert "mcp_servers.my-helper.enabled=true" in argv
    assert "mcp_servers.my-helper.required=true" in argv
    assert 'mcp_servers.my-helper.enabled_tools=["ping_helper"]' in argv
    assert 'mcp_servers.my-helper.tools.ping_helper.approval_mode="approve"' in argv
    assert not any("unused" in arg for arg in argv)
    assert argv[resume_idx:] == ["resume", tid, "-"]

    # allow_readonly_builtins=True keeps shell_tool in read-only sandbox.
    ro = AllowlistTools(allow_readonly_builtins=True)
    ro_argv = _build_argv("codex", "/x/codex", "m", "low", sandboxed=False, tools=ro)[0]
    assert "shell_tool" not in ro_argv
    assert ro_argv[ro_argv.index("--sandbox") + 1] == "read-only"


def test_agy_allowlist_argv_and_temp_config(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    srv = McpServer(["python3", "/srv/mcp.py"], {"ENV_A": "1"})
    allow = AllowlistTools(
        mcp_servers={"helper": srv, "unused": McpServer(["python3", "u.py"])},
        allowed_mcp_tools=("helper/ping_helper",),
        allow_readonly_builtins=True,
    )
    with prepare_allowlist("agy", allow, host_home=fake_home) as root:
        assert root is not None and root.is_dir()
        cli_link = root / ".gemini" / "antigravity-cli"
        assert cli_link.is_symlink()
        assert (
            cli_link.resolve() == (fake_home / ".gemini" / "antigravity-cli").resolve()
        )
        mcp_cfg = json.loads(
            (root / ".gemini" / "config" / "mcp_config.json").read_text("utf-8")
        )
        assert mcp_cfg == {
            "mcpServers": {
                "helper": {
                    "command": "python3",
                    "args": ["/srv/mcp.py"],
                    "env": {"HOME": str(fake_home), "ENV_A": "1"},
                    "enabledTools": ["ping_helper"],
                    "tools": {"ping_helper": {"eager": True}},
                }
            }
        }
        agent_md = (
            root / ".gemini" / "config" / "agents" / "agentkit_allowlist.md"
        ).read_text("utf-8")
        assert "name: agentkit_allowlist\n" in agent_md
        assert "tools:\n  - read_file\n" in agent_md
        settings = json.loads((root / "settings.json").read_text("utf-8"))
        assert settings["agentMode"] == ""
        assert settings["toolPermission"] == "request-review"
        assert settings["permissions"]["allow"] == [
            "read_file(*)",
            "mcp(helper/ping_helper)",
        ]
        assert f"read_file({root})" in settings["permissions"]["deny"]
        assert f"read_file({root}/*)" in settings["permissions"]["deny"]
        assert "write_file(*)" in settings["permissions"]["deny"]
        assert "command(*)" in settings["permissions"]["deny"]
        assert "download_url(*)" in settings["permissions"]["deny"]
        argv = _build_argv(
            "agy",
            "/x/agy",
            "m",
            "low",
            sandboxed=False,
            tools=allow,
            allowlist_dir=root,
        )[0]
        assert "--dangerously-skip-permissions" not in argv
        assert "--add-dir" not in argv
        assert argv[argv.index("--agent") + 1] == "agentkit_allowlist"
        assert argv[argv.index("--settings") + 1] == str(root / "settings.json")
    assert not root.exists()

    no_builtins = AllowlistTools(allow_readonly_builtins=False)
    with prepare_allowlist("agy", no_builtins, host_home=fake_home) as root2:
        assert root2 is not None
        mcp_empty = json.loads(
            (root2 / ".gemini" / "config" / "mcp_config.json").read_text("utf-8")
        )
        assert mcp_empty == {"mcpServers": {}}
        agent_md2 = (
            root2 / ".gemini" / "config" / "agents" / "agentkit_allowlist.md"
        ).read_text("utf-8")
        assert "tools: []\n" in agent_md2
        settings2 = json.loads((root2 / "settings.json").read_text("utf-8"))
        assert settings2["permissions"]["allow"] == []
        assert "read_file(*)" in settings2["permissions"]["deny"]

    with pytest.raises(ConfigError, match="allowlist_dir"):
        _build_argv("agy", "/x/agy", "m", "low", sandboxed=False, tools=allow)


def test_agy_mcp_server_env_overrides_default_host_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel_home = Path("rel_home")
    abs_home = tmp_path / "rel_home"
    allow = AllowlistTools(
        mcp_servers={
            "plain": McpServer(["python3", "p.py"]),
            "own": McpServer(["python3", "o.py"], {"HOME": "/srv/home"}),
        },
        allowed_mcp_tools=("plain/ping", "own/ping"),
    )
    with prepare_allowlist("agy", allow, host_home=rel_home) as root:
        assert root is not None
        cli_link = root / ".gemini" / "antigravity-cli"
        assert cli_link.is_symlink()
        assert (
            cli_link.resolve() == (abs_home / ".gemini" / "antigravity-cli").resolve()
        )
        cfg = json.loads(
            (root / ".gemini" / "config" / "mcp_config.json").read_text("utf-8")
        )
    assert cfg["mcpServers"]["plain"]["env"] == {"HOME": str(abs_home)}
    assert cfg["mcpServers"]["own"]["env"] == {"HOME": "/srv/home"}


def test_agy_session_dir_denies_base_recovers_crash_and_falls_back_on_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    allow = AllowlistTools(allow_readonly_builtins=True)

    token = resolve_agy_session_token(fake_home, persist_session=True, resume_id=None)
    assert token is not None
    base = tmp_dir / f"agentkit-allowlist-{os.getuid()}"
    crashed = base / f"s-{token}"
    crashed.mkdir(parents=True)
    stale_file = crashed / "leftover.txt"
    stale_file.write_text("from-sigkill", encoding="utf-8")

    with prepare_allowlist(
        "agy", allow, host_home=fake_home, session_token=token
    ) as root:
        assert root == crashed
        assert not stale_file.exists()
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
        settings = json.loads((root / "settings.json").read_text("utf-8"))
        assert f"read_file({root})" in settings["permissions"]["deny"]
        assert f"read_file({root}/*)" in settings["permissions"]["deny"]
        assert f"read_file({base})" in settings["permissions"]["deny"]
        assert f"read_file({base}/*)" in settings["permissions"]["deny"]
    assert not crashed.exists()
    assert not (base / "locks" / f"s-{token}.lock").exists()

    record_agy_session_token(fake_home, "conv-1", token)
    assert (
        resolve_agy_session_token(fake_home, persist_session=True, resume_id="conv-1")
        == token
    )

    old = time.time() - 8 * 24 * 60 * 60
    stale_map = base / "map" / ("0" * 32)
    stale_map.write_text("a" * 24, encoding="utf-8")
    os.utime(stale_map, (old, old))
    stale_lock = base / "locks" / ("s-" + "b" * 24 + ".lock")
    stale_lock.write_text("", encoding="utf-8")
    os.utime(stale_lock, (old, old))
    stale_dir = base / ("s-" + "b" * 24)
    stale_dir.mkdir()
    os.utime(stale_dir, (old, old))
    os.utime(base / ".pruned", (old, old))
    record_agy_session_token(fake_home, "conv-2", token)
    assert not stale_map.exists()
    assert not stale_lock.exists()
    assert not stale_dir.exists()

    symlink_tmp = tmp_path / "symtmp"
    symlink_tmp.mkdir()
    target = tmp_path / "victim"
    target.mkdir()
    (symlink_tmp / f"agentkit-allowlist-{os.getuid()}").symlink_to(target)
    monkeypatch.setenv("TMPDIR", str(symlink_tmp))
    with prepare_allowlist(
        "agy", allow, host_home=fake_home, session_token=token
    ) as fallback:
        assert fallback is not None and fallback.parent != target
        assert list(target.iterdir()) == []
    assert not fallback.exists()
