# Built-in claude, codex, and agy runs inside a Microsoft MXC process container with
# a throwaway home. MXC grants host paths in place, so mounts keep their host paths.

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path, PurePosixPath

from agentkit.agent._allowlist import (
    active_server_tools,
    needs_allowlist_dir,
    write_agy_config,
    write_allowlist_files,
    write_private_text,
)
from agentkit.agent._argv import builtin_argv
from agentkit.agent._builtin import SpawnPlan, prepare_runner_options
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

# MXC ends the run at the deadline and cleans up; the outer job is only a backstop.
_MXC_CLEANUP_SECONDS = 15.0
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


def _program_grant(program: Path) -> Path:
    # The program's own directory, but never one that also holds unrelated user files.
    home = Path(os.path.realpath(Path.home()))
    broad = {home, home / "Desktop", home / "Downloads", Path(program.anchor)}
    return program if program.parent in broad else program.parent


def _visible_path(host_entries: str, granted: Sequence[Path]) -> str:
    # Entries that the agent cannot read would hide a usable program behind an error.
    roots = [Path(os.environ[key]) for key in _READABLE_ROOTS if key in os.environ]
    kept = [str(path) for path in granted if path.is_dir()]
    for entry in host_entries.split(os.pathsep):
        path = Path(entry.strip('"'))
        if any(path.is_relative_to(root) for root in (*roots, *granted)):
            kept.append(str(path))
    return os.pathsep.join(dict.fromkeys(kept))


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
        if not config.prompt_caching:
            env["DISABLE_PROMPT_CACHING"] = "1"
    elif runner == "agy":
        env |= {
            "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
            "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
        }
    host = {**os.environ, **config.extra_env}
    for key in (*workspace.pass_env, *config.secret_env):
        if key in host:
            env[key] = host[key]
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
    search = host_path()
    programs = [_program_grant(Path(program))]
    if isinstance(req.tools, AllowlistTools):
        for name in active_server_tools(req.tools):
            server = req.tools.mcp_servers[name]
            found = find_program(server.command[0], search)
            if found is None:
                raise ConfigError(f"MCP server program not found: {server.command[0]}")
            programs.append(_program_grant(Path(os.path.realpath(found))))
            secrets += tuple(server.env.values())
    scratch = workspace.scratch_dir
    scratch_dir = os.path.abspath(scratch.expanduser()) if scratch else None
    if scratch_dir is not None:
        os.makedirs(scratch_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agentkit-box-", dir=scratch_dir) as td:
        box = Path(os.path.realpath(td))
        home, tmp, work, config = (box / n for n in ("home", "tmp", "work", "config"))
        for path in (home, tmp, work, config):
            path.mkdir()
        routed, model, effort, _ = prepare_runner_options(req, runner, prepared, home)
        _write_home(home, () if routed else auth)
        allowlist_dir: Path | None = None
        if isinstance(req.tools, AllowlistTools) and needs_allowlist_dir(
            runner, req.tools
        ):
            if runner == "agy":
                allowlist_dir = home
                write_agy_config(home, req.tools, home)
            else:
                allowlist_dir = config
                write_allowlist_files(runner, req.tools, config)
        prompt_file: Path | None = None
        if req.system_prompt is not None:
            prompt_file = config / "system_prompt.txt"
            write_private_text(prompt_file, req.system_prompt)
        argv = builtin_argv(
            runner,
            program,
            model,
            effort,
            tools=req.tools,
            allowlist_dir=allowlist_dir,
            system_prompt_file=None if prompt_file is None else str(prompt_file),
            extra_args=prepared.extra_args if prepared is not None else (),
        )
        env = _box_env(
            req.config,
            workspace,
            home=home,
            tmp=tmp,
            path=_visible_path(search, programs),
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
            cleanup_seconds=_MXC_CLEANUP_SECONDS,
            secrets=secrets,
        )
