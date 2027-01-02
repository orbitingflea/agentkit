# Built-in claude, codex, and agy runs inside a Microsoft MXC process container with
# a throwaway home. MXC grants host paths in place, so mounts keep their host paths.

from __future__ import annotations

import contextlib
import errno
import json
import os
import secrets
import shutil
import stat
import sys
import tempfile
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from agentkit._mcp_http_bridge import (
    bridge_script_path,
    build_bridge_config,
)
from agentkit.agent._allowlist import (
    active_server_tools,
    needs_allowlist_dir,
    write_agy_config,
    write_allowlist_files,
    write_private_text,
)
from agentkit.agent._argv import builtin_argv
from agentkit.agent._builtin import (
    SpawnPlan,
    prepare_runner_options,
    set_claude_cache_env,
)
from agentkit.agent._env_hook import PreparedLaunch
from agentkit.agent._errors import ConfigError
from agentkit.agent._mounts import DEFAULT_SANDBOX_CWD
from agentkit.agent._mxc import build_request
from agentkit.agent._platform import find_program, home_env, host_path
from agentkit.agent._types import (
    AllowlistTools,
    LaunchConfig,
    OneShotRequest,
    SandboxWorkspace,
)

_SYSTEM_ENV = (
    "ALLUSERSPROFILE",
    "COMMONPROGRAMFILES",
    "COMMONPROGRAMFILES(X86)",
    "COMMONPROGRAMW6432",
    "COMSPEC",
    "NUMBER_OF_PROCESSORS",
    "OS",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "PROCESSOR_LEVEL",
    "PROCESSOR_REVISION",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "WINDIR",
)
_READABLE_ROOTS = ("SYSTEMROOT", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432")


def _visible_path(host_entries: str, mounts: Iterable[Path]) -> str:
    # Entries that the agent cannot read would hide a usable program behind an error.
    roots = [Path(os.environ[key]) for key in _READABLE_ROOTS if key in os.environ]
    roots += mounts
    entries = [Path(entry.strip('"')) for entry in host_entries.split(os.pathsep)]
    return os.pathsep.join(
        str(path) for path in entries if any(map(path.is_relative_to, roots))
    )


def _scratch_root(
    workspace: SandboxWorkspace, extra_readable: Iterable[Path] = ()
) -> Path:
    scratch = workspace.scratch_dir or Path(tempfile.gettempdir())
    root = Path(os.path.realpath(scratch.expanduser()))
    for mount in (*workspace.mounts.values(), *extra_readable):
        resolved = Path(os.path.realpath(mount))
        if root.is_relative_to(resolved):
            # The mount would show the agent the logins and secrets of every run.
            raise ConfigError(
                f"scratch directory {root} is inside the mounted folder {resolved};"
                " choose one outside every mount"
            )
    root.mkdir(parents=True, exist_ok=True)
    return root


def _locate_servers(tools: AllowlistTools) -> AllowlistTools:
    # Servers start by full path: the sandbox PATH leaves out folders it cannot read.
    servers = dict(tools.mcp_servers)
    for name in active_server_tools(tools):
        command = servers[name].command
        found = find_program(command[0], host_path())
        if found is None:
            raise ConfigError(f"MCP server program not found: {command[0]}")
        servers[name] = replace(
            servers[name], command=(os.path.realpath(found), *command[1:])
        )
    return replace(tools, mcp_servers=servers)


def _host_cwd(workspace: SandboxWorkspace, work: Path) -> Path:
    if workspace.cwd == DEFAULT_SANDBOX_CWD:
        return work
    for target, host in workspace.mounts.items():
        if workspace.cwd.is_relative_to(target):
            return host.joinpath(
                *PurePosixPath(workspace.cwd).relative_to(target).parts
            )
    raise ConfigError(f"cwd {workspace.cwd} is not inside a mount")


def _box_env(
    config: LaunchConfig,
    workspace: SandboxWorkspace,
    *,
    home: Path,
    tmp: Path,
    path: str,
    runner: str,
    hook_env: Mapping[str, str],
) -> dict[str, str]:
    env = {key: os.environ[key] for key in _SYSTEM_ENV if key in os.environ}
    env |= {
        "GIT_PAGER": "cat",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
    }
    if runner == "claude":
        env |= {
            "CLAUDE_CODE_SILENT_TURN_REMINDER": "0",
            "CLAUDE_CODE_USE_POWERSHELL_TOOL": "1",
        }
    elif runner == "agy":
        env |= {
            "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
            "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
        }
    host = {**os.environ, **config.extra_env}
    for key in (*workspace.pass_env, *config.secret_env):
        if key in host:
            env[key] = host[key]
    if runner == "claude":
        set_claude_cache_env(config, env)
    env |= config.extra_env
    if runner == "codex":
        # Codex asks Windows for the profile directory and ignores USERPROFILE.
        env["CODEX_HOME"] = str(home / ".codex")
    return {
        **env,
        **hook_env,
        **home_env(str(home)),
        "APPDATA": str(home / "AppData" / "Roaming"),
        "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "TEMP": str(tmp),
        "TMP": str(tmp),
        "PATH": path,
        "AGENTKIT_AUTOMATED": "1",
    }


def _make_private_dir(path: Path) -> None:
    if sys.platform == "win32":
        from agentkit.agent._win32 import create_private_dir

        create_private_dir(path)
        return
    os.mkdir(path, 0o700)


def _remove_tree(root: Path) -> None:
    def retry(func: Any, path: str, exc: BaseException) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        if isinstance(exc, PermissionError):
            os.chmod(path, stat.S_IRWXU)
            func(path)
            return
        raise exc

    if sys.version_info >= (3, 12):
        shutil.rmtree(root, onexc=retry)
    else:
        shutil.rmtree(root, onerror=lambda f, p, info: retry(f, p, info[1]))


@contextlib.contextmanager
def _private_box_dir(root: Path) -> Generator[Path, None, None]:
    for _ in range(tempfile.TMP_MAX):
        box = root / f"agentkit-box-{secrets.token_hex(8)}"
        try:
            _make_private_dir(box)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(errno.EEXIST, "no usable temporary directory name")
    try:
        yield box
    finally:
        _remove_tree(box)


def _write_home(home: Path, auth: Sequence[tuple[Path, bytes]]) -> None:
    for name in (".codex", "AppData/Roaming", "AppData/Local"):
        (home / name).mkdir(parents=True)
    for rel, data in auth:
        dest = home / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


@contextlib.contextmanager
def plan_windows_sandbox(
    req: OneShotRequest,
    workspace: SandboxWorkspace,
    runner: str,
    auth: Sequence[tuple[Path, bytes]],
    secrets: tuple[str, ...],
    program: str,
    wxc_exec: str,
    prepared: PreparedLaunch | None,
) -> Generator[SpawnPlan, None, None]:
    """Write the private box and MXC request of one run, and remove them afterwards."""
    if prepared is not None and prepared.mounts:
        raise ConfigError("launch hook mounts are not supported on Windows")
    tools = req.tools
    programs = [Path(program)]
    active_servers: dict[str, tuple[str, ...]] = {}
    if isinstance(tools, AllowlistTools):
        tools = _locate_servers(tools)
        active_servers = active_server_tools(tools)
        for name in active_servers:
            server = tools.mcp_servers[name]
            programs.append(Path(server.command[0]))
            secrets += tuple(server.env.values())
    bridge_codex = (
        runner == "codex" and isinstance(tools, AllowlistTools) and bool(active_servers)
    )
    bridge_python: Path | None = None
    if bridge_codex:
        bridge_python = Path(
            os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)
        )
        programs.extend(
            (
                bridge_python,
                Path(os.path.realpath(sys.base_prefix)),
                bridge_script_path(),
            )
        )
    with _private_box_dir(_scratch_root(workspace, programs)) as box:
        home, tmp, work, config = (box / n for n in ("home", "tmp", "work", "config"))
        for path in (home, tmp, work, config):
            path.mkdir()
        routed, model, effort, _ = prepare_runner_options(req, runner, prepared, home)
        _write_home(home, () if routed else auth)
        allowlist_dir: Path | None = None
        if isinstance(tools, AllowlistTools) and needs_allowlist_dir(runner, tools):
            if runner == "agy":
                allowlist_dir = home
                write_agy_config(home, tools, home)
            else:
                allowlist_dir = config
                write_allowlist_files(runner, tools, config)
        prompt_file: Path | None = None
        if req.system_prompt is not None:
            prompt_file = config / "system_prompt.txt"
            write_private_text(prompt_file, req.system_prompt)
        argv = builtin_argv(
            runner,
            program,
            model,
            effort,
            tools=tools,
            allowlist_dir=allowlist_dir,
            bridged_mcp_servers=active_servers if bridge_codex else (),
            system_prompt_file=None if prompt_file is None else str(prompt_file),
            extra_args=prepared.extra_args if prepared is not None else (),
        )
        if bridge_codex:
            assert isinstance(tools, AllowlistTools) and bridge_python is not None
            bridge_config = config / "mcp_bridge.json"
            payload = build_bridge_config(
                {
                    name: (tools.mcp_servers[name].command, tools.mcp_servers[name].env)
                    for name in active_servers
                },
                argv,
                insert_at=len(argv) - 1,
            )
            write_private_text(bridge_config, json.dumps(payload))
            argv = [
                str(bridge_python),
                "-IB",
                str(bridge_script_path()),
                str(bridge_config),
            ]
        env = _box_env(
            req.config,
            workspace,
            home=home,
            tmp=tmp,
            path=_visible_path(host_path(), workspace.mounts.values()),
            runner=runner,
            hook_env=prepared.env if prepared is not None else {},
        )
        request = build_request(
            argv,
            env=env,
            cwd=_host_cwd(workspace, work),
            timeout_seconds=req.timeout_seconds,
            readwrite=(home, tmp, work),
            readonly=(*programs, config, *workspace.mounts.values()),
        )
        # The request holds secrets, so it stays outside every path the agent can read.
        request_file = box / "request.json"
        write_private_text(request_file, json.dumps(request))
        yield SpawnPlan(
            argv=(wxc_exec, "--config", str(request_file)),
            env=os.environ,
            mxc=True,
            secrets=secrets,
        )
