# Built-in host runs (stateless and resumable) using SpawnPlan and run_builtin.

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path

from agentkit.agent._agy_home import record_agy_session_token, resolve_agy_session_token
from agentkit.agent._allowlist import (
    active_mcp_secrets,
    prepare_allowlist,
    write_private_text,
)
from agentkit.agent._argv import _build_argv
from agentkit.agent._builtin import (
    BwrapWrap,
    SpawnPlan,
    prepare_runner_options,
    run_builtin,
)
from agentkit.agent._env_hook import (
    HookMount,
    PreparedLaunch,
    find_home_mount,
    host_bwrap_options,
)
from agentkit.agent._errors import ConfigError
from agentkit.agent._platform import IS_WINDOWS, home_env, home_from_env
from agentkit.agent._proc import _MEMRUN_ENV_KEYS
from agentkit.agent._types import (
    AllowlistTools,
    HostWorkspace,
    LaunchConfig,
    OneShotRequest,
    RunnerResult,
)

_STRIPPED_HOST_ENV = (
    "T3CODE_THREAD_ID",
    "T3CODE_SESSION",
    "T3_ACP_MCP_ENDPOINT",
    "T3_ACP_MCP_TOKEN",
    "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
    "MEMRUN_JOB",
)


@contextlib.contextmanager
def prepare_system_prompt(
    system_prompt: str | None,
) -> Generator[Path | None, None, None]:
    """Write an ephemeral 0600 system prompt file in a 0700 temp dir and remove on exit."""
    if system_prompt is None:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="agentkit-sysprompt-") as td:
        root = Path(os.path.realpath(td))
        path = root / "system_prompt.txt"
        write_private_text(path, system_prompt)
        yield path


def _host_env(config: LaunchConfig, *, runner: str | None = None) -> dict[str, str]:
    effective_runner = config.runner if runner is None else runner
    env = dict(os.environ)
    for key in _STRIPPED_HOST_ENV:
        env.pop(key, None)
    if effective_runner == "claude":
        # Allow nested headless claude runs when invoked from inside Claude Code.
        env.pop("CLAUDECODE", None)
        env.setdefault("CLAUDE_CODE_SILENT_TURN_REMINDER", "0")
        if IS_WINDOWS:
            env["CLAUDE_CODE_USE_POWERSHELL_TOOL"] = "1"
        if not config.prompt_caching:
            env["DISABLE_PROMPT_CACHING"] = "1"
    elif effective_runner == "agy":
        env.setdefault("AGY_CLI_DISABLE_AUTO_UPDATE", "true")
    env.update(config.extra_env)
    env["AGENTKIT_AUTOMATED"] = "1"
    return env


def _bwrap_usable(bwrap_path: str) -> bool:
    true_bin = shutil.which("true")
    probe_cmd = [true_bin] if true_bin is not None else [sys.executable, "-c", ""]
    try:
        proc = subprocess.run(
            [bwrap_path, "--dev-bind", "/", "/", "--", *probe_cmd],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def _single_writable_gemini_mount(
    active: PreparedLaunch | None,
    orig_home: Path,
) -> HookMount | None:
    if active is None or len(active.mounts) != 1:
        return None
    mount = find_home_mount(active, orig_home, ".gemini")
    if mount is None or not mount.rw:
        return None
    return mount


@contextlib.contextmanager
def _plan_host(
    req: OneShotRequest,
    workspace: HostWorkspace,
    runner: str,
    program: str,
    active: PreparedLaunch | None,
    *,
    agy_session_used: list[tuple[Path, str]],
) -> Generator[SpawnPlan, None, None]:
    env = _host_env(req.config, runner=runner)
    env_home = home_from_env(env)
    host_home = Path(env_home) if env_home is not None else None
    orig_home = Path(
        os.path.abspath(host_home if host_home is not None else Path.home())
    )
    is_agy_allowlist = runner == "agy" and isinstance(req.tools, AllowlistTools)
    bwrap: str | None = None
    direct_allowlist_gemini: Path | None = None
    if active is not None and active.mounts:
        if IS_WINDOWS:
            raise ConfigError("launch hook mounts are not supported on Windows")
        found = shutil.which("bwrap", path=env.get("PATH")) or shutil.which("bwrap")
        agy_gemini_mount = (
            _single_writable_gemini_mount(active, orig_home)
            if is_agy_allowlist
            else None
        )
        if agy_gemini_mount is not None:
            if found is not None and _bwrap_usable(os.path.abspath(found)):
                bwrap = os.path.abspath(found)
            else:
                direct_allowlist_gemini = Path(agy_gemini_mount.src)
        elif found is None:
            raise ConfigError("bwrap not found")
        else:
            bwrap = os.path.abspath(found)
    _routed, model, effort, gemini_mount = prepare_runner_options(
        req, runner, active, orig_home
    )
    session_token = (
        resolve_agy_session_token(
            orig_home,
            persist_session=req.persist_session,
            resume_id=req.resume_id,
        )
        if is_agy_allowlist
        else None
    )
    with (
        prepare_allowlist(
            runner,
            req.tools,
            host_home=host_home,
            create_cli_state=gemini_mount is None,
            gemini_dir=direct_allowlist_gemini,
            session_token=session_token,
        ) as allowlist_dir,
        prepare_system_prompt(req.system_prompt) as system_prompt_file,
    ):
        if (
            session_token is not None
            and allowlist_dir is not None
            and allowlist_dir.name == f"s-{session_token}"
        ):
            agy_session_used.append((orig_home, session_token))
        argv, secrets = _build_argv(
            runner,
            program,
            model,
            effort,
            sandboxed=False,
            cwd=workspace.cwd,
            writable=workspace.writable,
            persist=req.persist_session,
            resume_id=req.resume_id,
            tools=req.tools,
            allowlist_dir=allowlist_dir,
            system_prompt_file=system_prompt_file,
            extra_args=active.extra_args if active is not None else (),
        )
        unset_env: tuple[str, ...] = (
            ("CODEX_HOME",)
            if active is not None
            and runner == "codex"
            and "CODEX_HOME" not in active.env
            else ()
        )
        if bwrap is not None and active is not None:
            bwrap_extra: dict[str, str] = {"AGENTKIT_AUTOMATED": "1"}
            if runner == "agy" and allowlist_dir is not None:
                bwrap_extra["HOME"] = str(allowlist_dir)
            opts = host_bwrap_options(
                active, extra_env=bwrap_extra, unset_env=unset_env
            )
            yield SpawnPlan(
                argv=tuple(argv),
                env=env,
                cwd=workspace.cwd,
                bwrap=BwrapWrap(bwrap, tuple(opts)),
                secrets=secrets,
            )
            return
        run_env = dict(env)
        child_memrun_overrides: dict[str, str | None] = {}
        if active is not None:
            for key in unset_env:
                if key in _MEMRUN_ENV_KEYS:
                    child_memrun_overrides[key] = None
                else:
                    run_env.pop(key, None)
            for key, value in active.env.items():
                if key in _MEMRUN_ENV_KEYS:
                    child_memrun_overrides[key] = value
                else:
                    run_env[key] = value
            run_env["AGENTKIT_AUTOMATED"] = "1"
        if runner == "agy" and allowlist_dir is not None:
            run_env |= home_env(str(allowlist_dir))
        yield SpawnPlan(
            argv=tuple(argv),
            env=run_env,
            child_memrun_overrides=child_memrun_overrides,
            cwd=workspace.cwd,
            secrets=secrets,
        )


def run_host(req: OneShotRequest) -> RunnerResult:
    config, workspace = req.config, req.workspace
    if not isinstance(workspace, HostWorkspace):
        raise ConfigError("run_host needs a HostWorkspace")
    runner = config.runner
    if not isinstance(runner, str):
        raise ConfigError("run_host needs a built-in runner")
    search_path = {**os.environ, **config.extra_env}.get("PATH")
    agy_session_used: list[tuple[Path, str]] = []
    result = run_builtin(
        req,
        runner=runner,
        home_isolated=False,
        memory_limit_mb=workspace.memory_limit_mb,
        mode="host",
        lane=config.lane or ("long" if req.persist_session else "call"),
        ephemeral=not req.persist_session,
        cwd_for_hook=str(workspace.cwd),
        plan_spawn=lambda active_runner, program, _bwrap, active: _plan_host(
            req,
            workspace,
            active_runner,
            program,
            active,
            agy_session_used=agy_session_used,
        ),
        binary_search_path=search_path,
        early_secrets=active_mcp_secrets(req.tools) if runner == "codex" else (),
    )
    if (
        agy_session_used
        and result.error_kind != "session_invalid"
        and result.native_session_id
    ):
        orig_home, token = agy_session_used[-1]
        record_agy_session_token(orig_home, result.native_session_id, token)
    return result
