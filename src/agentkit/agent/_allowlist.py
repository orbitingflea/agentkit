# Per-CLI allowlist flag builders and ephemeral temp-config lifecycle.

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from collections.abc import Collection, Generator, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any

from agentkit._markdown import render
from agentkit.agent._agy_home import (
    acquire_agy_session_dir,
    agy_allowlist_base,
)
from agentkit.agent._errors import ConfigError
from agentkit.agent._file_lock import link_directory
from agentkit.agent._platform import home_env
from agentkit.agent._types import AllowlistTools, Tools

_CLAUDE_READONLY_TOOLS = "Read,Glob,Grep"
_CODEX_ALWAYS_DISABLED = (
    "image_generation",
    "goals",
    "browser_use",
    "computer_use",
    "hooks",
    "sleep_tool",
)
_CODEX_NO_BUILTIN_DISABLED = ("shell_tool", "view_image")
_AGY_AGENT_NAME = "agentkit_allowlist"


def toml_str(value: str) -> str:
    if any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or 0xD800 <= ord(ch) < 0xE000 for ch in value
    ):
        raise ConfigError("value has control or surrogate characters")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_array(values: Sequence[str]) -> str:
    return "[" + ",".join(toml_str(v) for v in values) + "]"


def _toml_inline_table(mapping: Mapping[str, str]) -> str:
    pairs = (f"{toml_str(k)}={toml_str(v)}" for k, v in mapping.items())
    return "{" + ",".join(pairs) + "}"


def active_server_tools(tools: AllowlistTools) -> dict[str, tuple[str, ...]]:
    """Group unique allowlisted tool names by server, omitting servers with zero tools."""
    grouped: dict[str, list[str]] = {}
    for spec in tools.allowed_mcp_tools:
        server, _, tool = spec.partition("/")
        bucket = grouped.setdefault(server, [])
        if tool not in bucket:
            bucket.append(tool)
    return {server: tuple(names) for server, names in grouped.items()}


def active_mcp_secrets(tools: Tools) -> tuple[str, ...]:
    """Return unique environment values of active MCP servers in ``tools``."""
    if not isinstance(tools, AllowlistTools):
        return ()
    return tuple(
        dict.fromkeys(
            value
            for name in active_server_tools(tools)
            for value in tools.mcp_servers[name].env.values()
        )
    )


def needs_allowlist_dir(runner: str, tools: Tools) -> bool:
    """Return whether ``runner`` reads its tool allowlist from generated files."""
    if not isinstance(tools, AllowlistTools):
        return False
    return runner == "agy" or (runner == "claude" and bool(active_server_tools(tools)))


def write_private_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if sys.platform != "win32":
            os.fchmod(fd, 0o600)
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        handle.write(text)


def _claude_mcp_payload(
    tools: AllowlistTools, active: Mapping[str, tuple[str, ...]]
) -> dict[str, Any]:
    servers: dict[str, Any] = {}
    for name in active:
        server = tools.mcp_servers[name]
        entry: dict[str, Any] = {
            "command": server.command[0],
            "args": list(server.command[1:]),
        }
        if server.env:
            entry["env"] = dict(server.env)
        servers[name] = entry
    return {"mcpServers": servers}


def _agy_mcp_payload(
    tools: AllowlistTools, active: Mapping[str, tuple[str, ...]], host_home: Path
) -> dict[str, Any]:
    servers: dict[str, Any] = {}
    for name, tool_names in active.items():
        server = tools.mcp_servers[name]
        servers[name] = {
            "command": server.command[0],
            "args": list(server.command[1:]),
            # Servers keep the host HOME; agy itself runs with an ephemeral HOME.
            "env": {**home_env(str(host_home)), **server.env},
            "enabledTools": list(tool_names),
            "tools": {tool: {"eager": True} for tool in tool_names},
        }
    return {"mcpServers": servers}


def _agy_agent_markdown(allow_readonly_builtins: bool) -> str:
    section = "readonly" if allow_readonly_builtins else "empty"
    tools = render(f"agent/allowlist#{section}")
    return render("agent/allowlist", name=_AGY_AGENT_NAME, tools=tools) + "\n"


def _agy_settings_payload(
    tools: AllowlistTools,
    active: Mapping[str, tuple[str, ...]],
    root: Path,
    *,
    extra_deny_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    allow = [f"mcp({srv}/{tool})" for srv, names in active.items() for tool in names]
    deny: list[str] = []
    if tools.allow_readonly_builtins:
        allow.insert(0, "read_file(*)")
        for deny_root in dict.fromkeys((root, *extra_deny_roots)):
            if ")" not in str(deny_root):
                deny.append(f"read_file({deny_root})")
                deny.append(f"read_file({deny_root}/*)")
    else:
        deny.append("read_file(*)")
    deny += [
        "write_file(*)",
        "command(*)",
        "read_url(*)",
        "execute_url(*)",
        "download_url(*)",
    ]
    return {
        "agentMode": "",
        "toolPermission": "request-review",
        "permissions": {"allow": allow, "deny": deny},
    }


def write_agy_config(
    root: Path,
    tools: AllowlistTools,
    server_home: Path,
    *,
    visible_root: Path | None = None,
    extra_deny_roots: Sequence[Path] = (),
) -> None:
    """Write the agy agent, MCP, and settings files of ``tools`` into the home ``root``.

    ``visible_root`` is the path of ``root`` as agy sees it, when that differs.
    """
    active = active_server_tools(tools)
    config_dir = root / ".gemini" / "config"
    agent_path = config_dir / "agents" / f"{_AGY_AGENT_NAME}.md"
    write_private_text(agent_path, _agy_agent_markdown(tools.allow_readonly_builtins))
    payload = _agy_mcp_payload(tools, active, server_home)
    write_private_text(config_dir / "mcp_config.json", json.dumps(payload))
    settings = _agy_settings_payload(
        tools, active, visible_root or root, extra_deny_roots=extra_deny_roots
    )
    write_private_text(root / "settings.json", json.dumps(settings))


def write_allowlist_files(
    runner: str,
    tools: AllowlistTools,
    root: Path,
    *,
    host_home: Path | None = None,
    create_cli_state: bool = True,
    gemini_dir: Path | None = None,
    extra_deny_roots: Sequence[Path] = (),
) -> None:
    """Populate ephemeral config files for ``claude`` or ``agy`` inside ``root``."""
    if runner == "claude":
        active = active_server_tools(tools)
        if active:
            payload = _claude_mcp_payload(tools, active)
            write_private_text(root / "mcp.json", json.dumps(payload))
        return
    if runner == "agy":
        gemini = root / ".gemini"
        orig_home = Path(
            os.path.abspath(host_home if host_home is not None else Path.home())
        )
        cli_state = (
            Path(os.path.abspath(gemini_dir)) / "antigravity-cli"
            if gemini_dir is not None
            else orig_home / ".gemini" / "antigravity-cli"
        )
        if create_cli_state:
            cli_state.mkdir(mode=0o700, parents=True, exist_ok=True)
        gemini.mkdir(parents=True, exist_ok=True)
        link_directory(cli_state, gemini / "antigravity-cli")
        write_agy_config(root, tools, orig_home, extra_deny_roots=extra_deny_roots)


def write_sandbox_agy_allowlist(
    allowlist_home: Path,
    tools: AllowlistTools,
    sandbox_allowlist_home: Path,
    *,
    sandbox_home: Path,
    gemini_source: Path | None = None,
) -> None:
    """Populate a dedicated agy allowlist home linked to the sandbox's .gemini state."""
    gemini = allowlist_home / ".gemini"
    write_agy_config(
        allowlist_home,
        tools,
        sandbox_home,
        visible_root=sandbox_allowlist_home,
        extra_deny_roots=(sandbox_home,),
    )
    os.symlink(sandbox_home / ".gemini" / "antigravity-cli", gemini / "antigravity-cli")
    if gemini_source is not None and gemini_source.is_dir():
        for entry in gemini_source.iterdir():
            if entry.name in ("config", "antigravity-cli"):
                continue
            os.symlink(sandbox_home / ".gemini" / entry.name, gemini / entry.name)


@contextlib.contextmanager
def prepare_allowlist(
    runner: str,
    tools: Tools,
    *,
    host_home: Path | None = None,
    create_cli_state: bool = True,
    gemini_dir: Path | None = None,
    session_token: str | None = None,
) -> Generator[Path | None, None, None]:
    """Create and clean up ephemeral allowlist config files when the runner needs them."""
    if not isinstance(tools, AllowlistTools) or not needs_allowlist_dir(runner, tools):
        yield None
        return
    if runner == "agy" and session_token is not None:
        base = agy_allowlist_base()
        with acquire_agy_session_dir(base, session_token) as session_root:
            if session_root is not None:
                write_allowlist_files(
                    runner,
                    tools,
                    session_root,
                    host_home=host_home,
                    create_cli_state=create_cli_state,
                    gemini_dir=gemini_dir,
                    extra_deny_roots=(base,),
                )
                yield session_root
                return
    with tempfile.TemporaryDirectory(prefix="agentkit-allowlist-") as td:
        root = Path(os.path.realpath(td))
        write_allowlist_files(
            runner,
            tools,
            root,
            host_home=host_home,
            create_cli_state=create_cli_state,
            gemini_dir=gemini_dir,
        )
        yield root


def _claude_rule_path(path: PurePath) -> str:
    # Claude writes Windows paths in permission rules as "/c/Users/...".
    drive = path.drive.rstrip(":").lower()
    tail = path.as_posix()[len(path.drive) :]
    return f"/{drive}{tail}" if drive else tail


def claude_allowlist_args(
    tools: AllowlistTools, allowlist_dir: Path | None
) -> list[str]:
    active = active_server_tools(tools)
    argv: list[str] = []
    if tools.allow_readonly_builtins:
        argv += ["--setting-sources", ""]
    else:
        argv.append("--restricted")
    argv += [
        "--permission-mode",
        "dontAsk",
        "--tools",
        _CLAUDE_READONLY_TOOLS if tools.allow_readonly_builtins else "",
    ]
    allowed_parts: list[str] = []
    if tools.allow_readonly_builtins:
        allowed_parts.append(_CLAUDE_READONLY_TOOLS)
    if active:
        if allowlist_dir is None:
            raise ConfigError("claude allowlist with MCP tools requires allowlist_dir")
        argv += [
            "--mcp-config",
            str(allowlist_dir / "mcp.json"),
        ]
        if tools.allow_readonly_builtins:
            root_posix = _claude_rule_path(allowlist_dir)
            if ")" not in root_posix:
                pat = f"/{root_posix}/**"
                deny_settings = json.dumps(
                    {
                        "permissions": {
                            "deny": [f"Read({pat})", f"Grep({pat})", f"Glob({pat})"]
                        }
                    }
                )
                argv += ["--settings", deny_settings]
        allowed_parts.extend(
            f"mcp__{srv}__{tool}" for srv, names in active.items() for tool in names
        )
    if allowed_parts:
        argv.append(f"--allowedTools={','.join(allowed_parts)}")
    return argv


def codex_allowlist_args(
    tools: AllowlistTools,
    *,
    bridged_servers: Collection[str] = (),
) -> tuple[list[str], tuple[str, ...]]:
    argv = [
        "--ignore-user-config",
        "--ignore-rules",
        "-c",
        'web_search="disabled"',
    ]
    for feature in _CODEX_ALWAYS_DISABLED:
        argv += ["--disable", feature]
    if not tools.allow_readonly_builtins:
        for feature in _CODEX_NO_BUILTIN_DISABLED:
            argv += ["--disable", feature]
    secrets: list[str] = []
    for srv, names in active_server_tools(tools).items():
        server = tools.mcp_servers[srv]
        prefix = f"mcp_servers.{srv}"
        if server.env:
            secrets.extend(server.env.values())
        if srv not in bridged_servers:
            argv += [
                "-c",
                f"{prefix}.command={toml_str(server.command[0])}",
                "-c",
                f"{prefix}.args={_toml_array(server.command[1:])}",
            ]
            if server.env:
                argv += ["-c", f"{prefix}.env={_toml_inline_table(server.env)}"]
        argv += [
            "-c",
            f"{prefix}.enabled=true",
            "-c",
            f"{prefix}.required=true",
            "-c",
            f"{prefix}.enabled_tools={_toml_array(names)}",
        ]
        for tool in names:
            argv += ["-c", f'{prefix}.tools.{tool}.approval_mode="approve"']
    return argv, tuple(dict.fromkeys(secrets))


def agy_allowlist_args(allowlist_dir: Path | None) -> list[str]:
    if allowlist_dir is None:
        raise ConfigError("agy allowlist requires allowlist_dir")
    return [
        "--agent",
        _AGY_AGENT_NAME,
        "--settings",
        str(allowlist_dir / "settings.json"),
    ]
