# Shared argv builders for the three built-in CLIs (claude, codex, agy).

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

from agentkit.agent._allowlist import (
    active_server_tools,
    agy_allowlist_args,
    claude_allowlist_args,
    codex_allowlist_args,
    toml_str,
)
from agentkit.agent._errors import ConfigError
from agentkit.agent._parse import sanitize_session_id
from agentkit.agent._platform import IS_WINDOWS
from agentkit.agent._types import FULL_TOOLS, AllowlistTools, Tools
from agentkit.agent._view_archive_config import UUID_RE

# Windows runs use PowerShell only, so Claude's Bash tool stays off there.
_CLAUDE_FULL_ARGS = ("--disallowedTools=Bash",) if IS_WINDOWS else ()
_CLAUDE_READONLY_DENIED = "Edit,Write,NotebookEdit,Bash" + (
    ",PowerShell" if IS_WINDOWS else ""
)
# Codex refuses every restricted command on Windows until a sandbox is selected.
_CODEX_HOST_ARGS = ("-c", 'windows.sandbox="unelevated"') if IS_WINDOWS else ()
_AGY_READONLY_SETTINGS = '{"permissions":{"deny":["write_file(*)","command(*)"]}}'


class InvalidResumeError(ConfigError):
    pass


def _build_argv(
    runner: str,
    program: str,
    model: str,
    effort: str,
    *,
    sandboxed: bool,
    cwd: Path | None = None,
    writable: bool = True,
    persist: bool = False,
    resume_id: str | None = None,
    tools: Tools = FULL_TOOLS,
    allowlist_dir: Path | None = None,
    bridged_mcp_servers: Collection[str] = (),
    system_prompt_file: Path | str | None = None,
    extra_args: Sequence[str] = (),
) -> tuple[list[str], tuple[str, ...]]:
    clean_resume: str | None = None
    if resume_id is not None:
        clean_resume = sanitize_session_id(resume_id)
        if clean_resume is None:
            raise ConfigError(f"invalid resume_id: {resume_id!r}")
    if runner == "claude":
        has_mcp = isinstance(tools, AllowlistTools) and bool(active_server_tools(tools))
        argv = [
            program,
            "-p",
            "--output-format",
            "stream-json" if has_mcp else "json",
            *(("--verbose",) if has_mcp else ()),
            "--model",
            model,
            "--effort",
            effort,
            "--strict-mcp-config",
            "--disable-slash-commands",
        ]
        if sandboxed or (not persist and clean_resume is None):
            argv.append("--no-session-persistence")
        if sandboxed:
            if isinstance(tools, AllowlistTools):
                argv += claude_allowlist_args(tools, allowlist_dir)
                if allowlist_dir is None:
                    # --safe-mode would also drop the servers of --mcp-config.
                    argv.append("--safe-mode")
            else:
                argv += ["--permission-mode", "bypassPermissions", "--safe-mode"]
                argv += _CLAUDE_FULL_ARGS
        elif isinstance(tools, AllowlistTools):
            argv += claude_allowlist_args(tools, allowlist_dir)
        elif writable:
            # acceptEdits denies unapproved Bash in -p mode; match codex and agy.
            argv += ["--permission-mode", "bypassPermissions", *_CLAUDE_FULL_ARGS]
        else:
            argv += [
                "--permission-mode",
                "dontAsk",
                f"--disallowedTools={_CLAUDE_READONLY_DENIED}",
            ]
        if system_prompt_file is not None:
            argv += ["--system-prompt-file", str(system_prompt_file)]
        argv += extra_args
        if clean_resume is not None:
            argv += ["--resume", clean_resume]
        return argv, ()
    if runner == "codex":
        if system_prompt_file is not None:
            raise ConfigError("runner 'codex' does not support system_prompt")
        argv = [
            program,
            "exec",
            "--json",
            "-m",
            model,
            "-c",
            f"model_reasoning_effort={toml_str(effort)}",
        ]
        if sandboxed:
            argv += ["-c", "project_root_markers=[]"]
        argv += [
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "--skip-git-repo-check",
        ]
        secrets: tuple[str, ...] = ()
        if sandboxed:
            argv += ["--ephemeral", "--dangerously-bypass-approvals-and-sandbox"]
            if isinstance(tools, AllowlistTools):
                allow_argv, secrets = codex_allowlist_args(
                    tools, bridged_servers=bridged_mcp_servers
                )
                argv += allow_argv
        else:
            # Global exec flags (including -C) must precede the resume subcommand.
            sandbox_mode = (
                "read-only"
                if isinstance(tools, AllowlistTools) or not writable
                else "workspace-write"
            )
            argv += ["--sandbox", sandbox_mode, *_CODEX_HOST_ARGS]
            if isinstance(tools, AllowlistTools):
                allow_argv, secrets = codex_allowlist_args(tools)
                argv += allow_argv
            if cwd is not None:
                argv += ["-C", str(cwd)]
            if not persist and clean_resume is None:
                argv.append("--ephemeral")
        argv += extra_args
        if clean_resume is not None:
            # Codex treats non-UUID resume tokens as thread names and silently starts a new thread.
            if not UUID_RE.fullmatch(clean_resume):
                raise InvalidResumeError(
                    f"codex resume_id must be a UUID: {clean_resume!r}"
                )
            argv += ["resume", clean_resume, "-"]
        else:
            argv.append("-")
        return argv, secrets
    if runner == "agy":
        if system_prompt_file is not None:
            raise ConfigError("runner 'agy' does not support system_prompt")
        argv = [
            program,
            "--input-format",
            "text",
            "--output-format",
            "json" if sandboxed else "stream-json",
            "--model",
            model,
            "--effort",
            effort,
            "--disable-slash-commands",
        ]
        if isinstance(tools, AllowlistTools):
            argv += agy_allowlist_args(allowlist_dir)
        else:
            argv.append("--dangerously-skip-permissions")
            if not sandboxed and not writable:
                argv += ["--settings", _AGY_READONLY_SETTINGS]
        argv += extra_args
        if clean_resume is not None:
            argv += ["--conversation", clean_resume]
        return argv, ()
    raise ConfigError(f"unknown built-in runner {runner!r}")


def builtin_argv(
    runner: str,
    program: str,
    model: str,
    effort: str,
    *,
    tools: Tools = FULL_TOOLS,
    allowlist_dir: Path | None = None,
    bridged_mcp_servers: Collection[str] = (),
    system_prompt_file: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    argv, _ = _build_argv(
        runner,
        program,
        model,
        effort,
        sandboxed=True,
        tools=tools,
        allowlist_dir=allowlist_dir,
        bridged_mcp_servers=bridged_mcp_servers,
        system_prompt_file=system_prompt_file,
        extra_args=extra_args,
    )
    return argv
