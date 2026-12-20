# Built-in host runs (stateless and resumable) using SpawnPlan and run_builtin.

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from collections.abc import Generator
from pathlib import Path

from agentkit.agent._agy_home import record_agy_session_token, resolve_agy_session_token
from agentkit.agent._allowlist import prepare_allowlist, write_private_text
from agentkit.agent._argv import host_argv, host_argv_and_secrets
from agentkit.agent._builtin import BwrapWrap, SpawnPlan, classify_error, run_builtin
from agentkit.agent._env_hook import PreparedLaunch, find_mount, host_bwrap_options
from agentkit.agent._errors import ConfigError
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

__all__ = [
    "classify_error",
    "host_argv",
    "prepare_system_prompt",
    "run_host",
]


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
        os.chmod(root, 0o700)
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
        if not config.prompt_caching:
            env["DISABLE_PROMPT_CACHING"] = "1"
    elif effective_runner == "agy":
        env.setdefault("AGY_CLI_DISABLE_AUTO_UPDATE", "true")
    env.update(config.extra_env)
    env["AGENTKIT_AUTOMATED"] = "1"
    return env


@contextlib.contextmanager
def _plan_host(
    req: OneShotRequest,
    workspace: HostWorkspace,
    runner: str,
    program: str,
    active: PreparedLaunch | None,
    *,
    agy_session_used: list[tuple[Path, str]] | None = None,
) -> Generator[SpawnPlan, None, None]:
    env = _host_env(req.config, runner=runner)
    bwrap: str | None = None
    if active is not None and active.mounts:
        bwrap = shutil.which("bwrap", path=env.get("PATH")) or shutil.which("bwrap")
        if bwrap is None:
            raise ConfigError("bwrap not found")
    host_home = Path(env["HOME"]) if env.get("HOME") else None
    orig_home = Path(
        os.path.abspath(host_home if host_home is not None else Path.home())
    )
    gemini_mount = (
        find_mount(active, orig_home / ".gemini") if runner == "agy" else None
    )
    if (
        gemini_mount is not None
        and gemini_mount.rw
        and isinstance(req.tools, AllowlistTools)
    ):
        (Path(gemini_mount.src) / "antigravity-cli").mkdir(
            mode=0o700, parents=True, exist_ok=True
        )
    routed = runner != req.config.runner
    model = req.config.model.lower() if routed else req.config.model
    effort = req.config.effort.lower() if routed else req.config.effort
    session_token = (
        resolve_agy_session_token(
            orig_home,
            persist_session=req.persist_session,
            resume_id=req.resume_id,
        )
        if runner == "agy" and isinstance(req.tools, AllowlistTools)
        else None
    )
    with (
        prepare_allowlist(
            runner,
            req.tools,
            host_home=host_home,
            create_cli_state=gemini_mount is None,
            session_token=session_token,
        ) as allowlist_dir,
        prepare_system_prompt(req.system_prompt) as system_prompt_file,
    ):
        if (
            agy_session_used is not None
            and session_token is not None
            and allowlist_dir is not None
            and allowlist_dir.name == f"s-{session_token}"
        ):
            agy_session_used.append((orig_home, session_token))
        argv, secrets = host_argv_and_secrets(
            runner,
            program,
            model,
            effort,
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
                bwrap=BwrapWrap(os.path.abspath(bwrap), tuple(opts)),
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
            run_env["HOME"] = str(allowlist_dir)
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
    )
    if (
        agy_session_used
        and result.error_kind != "session_invalid"
        and result.native_session_id
    ):
        orig_home, token = agy_session_used[-1]
        record_agy_session_token(orig_home, result.native_session_id, token)
    return result
