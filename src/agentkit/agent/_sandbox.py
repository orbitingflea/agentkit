# Built-in claude, codex, and agy runs inside an empty-root, read-only bwrap
# sandbox with a throwaway home. Path and secret rules are best effort (REVIEW.md).

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import tempfile
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path

from agentkit.agent._allowlist import (
    write_private_text,
    write_sandbox_agy_allowlist,
)
from agentkit.agent._argv import builtin_argv
from agentkit.agent._builtin import BwrapWrap, SpawnPlan, run_builtin
from agentkit.agent._env_hook import HookMount, PreparedLaunch, find_mount
from agentkit.agent._errors import ConfigError
from agentkit.agent._mounts import DEFAULT_SANDBOX_CWD
from agentkit.agent._types import (
    FULL_TOOLS,
    AllowlistTools,
    LaunchConfig,
    OneShotRequest,
    RunnerResult,
    SandboxWorkspace,
    Tools,
)

_SANDBOX_HOME = "/tmp/sandbox-home"
_SANDBOX_ALLOWLIST_HOME = "/tmp/sandbox-allowlist"
_SANDBOX_SYSTEM_PROMPT_DIR = "/run/agentkit-sysprompt"
_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/nix")
_STANDARD_ROOTS = tuple(Path(p) for p in ("/usr", "/bin", "/sbin", "/nix"))
_MINIMAL_ETC = (
    "/etc/alternatives",
    "/etc/ca-certificates",
    "/etc/hosts",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
    "/etc/nsswitch.conf",
    "/etc/resolv.conf",
    "/etc/ssl/cert.pem",
    "/etc/ssl/certs",
    "/etc/ssl/openssl.cnf",
    "/etc/pki/ca-trust",
    "/etc/pki/tls/cert.pem",
    "/etc/pki/tls/certs",
)
_AUTH_SECRET_MIN_LEN = 20
_SHELL_NAMES = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash"})
_WRAPPER_READ_LIMIT = 8192


def _host_home() -> Path | None:
    try:
        return Path.home()
    except RuntimeError:
        return None


def tool_roots_for_binary(binary: str) -> list[Path]:
    # Narrow read-only host paths a CLI installed outside the system dirs needs.
    bin_dir = Path(binary).parent
    if any(bin_dir.is_relative_to(root) for root in _STANDARD_ROOTS):
        return []
    broad = {Path(p) for p in ("/", "/tmp", "/var/tmp", "/var", "/opt")}
    raw_home = _host_home()
    if raw_home is not None:
        home = Path(os.path.realpath(raw_home))
        broad |= {home} | {home / d for d in (".local", ".config", ".cache")}
        broad |= {home / ".cargo", home / ".rustup"}
    if bin_dir in broad:
        return [Path(binary)]
    if bin_dir.name == "bin" and bin_dir.parent not in broad:
        return [bin_dir.parent]
    return [bin_dir]


def _symlink_chain(path: str) -> list[str]:
    # Every hop along a symlink chain so multi-hop interpreters resolve in bwrap.
    seen: list[str] = []
    cur = os.path.normpath(path)
    while cur not in seen and len(seen) < 16:
        seen.append(cur)
        try:
            target = os.readlink(cur)
        except OSError:
            break
        cur = os.path.normpath(
            target
            if os.path.isabs(target)
            else os.path.join(os.path.dirname(cur), target)
        )
    real = os.path.realpath(path)
    if real not in seen:
        seen.append(real)
    return seen


def shebang_interpreter(program: str, host_path: str) -> str | None:
    # Path of the "#!/abs/path" or "#!/usr/bin/env cmd" interpreter, preserving symlinks.
    try:
        with open(program, "rb") as handle:
            head = handle.readline(4096)
    except OSError:
        return None
    if not head.startswith(b"#!"):
        return None
    words = head[2:].decode("utf-8", "replace").split()
    if not words:
        return None
    interp: str | None = words[0]
    if os.path.basename(words[0]) == "env":
        names = [w for w in words[1:] if not w.startswith("-") and "=" not in w]
        interp = shutil.which(names[0], path=host_path) if names else None
    if not interp:
        return None
    if os.path.isabs(interp):
        return os.path.normpath(interp)
    return None


def _is_env_assign(word: str) -> bool:
    name, sep, _ = word.partition("=")
    return bool(sep) and name.isidentifier()


def _exec_command(line: str) -> str | None:
    try:
        words = shlex.split(line, comments=True)
    except ValueError:
        return None
    idx = 0
    while idx < len(words) and _is_env_assign(words[idx]):
        idx += 1
    if idx >= len(words) or words[idx] != "exec":
        return None
    idx += 1
    while idx < len(words) and words[idx].startswith("-"):
        flag = words[idx]
        idx += 1
        if flag == "--":
            break
        if flag == "-a":
            idx += 1
    if idx >= len(words):
        return None
    if os.path.basename(words[idx]) == "env":
        idx += 1
        while idx < len(words):
            tok = words[idx]
            if tok == "--":
                idx += 1
                break
            if tok.startswith("-"):
                idx += 2 if tok in {"-u", "-C", "-P"} else 1
                continue
            if _is_env_assign(tok):
                idx += 1
                continue
            break
    return words[idx] if idx < len(words) else None


def wrapper_exec_targets(program: str, host_path: str) -> list[str]:
    interp = shebang_interpreter(program, host_path)
    if interp is None or os.path.basename(interp) not in _SHELL_NAMES:
        return []
    try:
        with open(program, "rb") as handle:
            raw = handle.read(_WRAPPER_READ_LIMIT)
    except OSError:
        return []
    if b"\0" in raw:
        return []
    text = raw.decode("utf-8", "replace").replace("\\\r\n", "").replace("\\\n", "")
    targets: list[str] = []
    for line in text.splitlines()[1:]:
        cmd = _exec_command(line)
        if not cmd:
            continue
        if os.path.isabs(cmd):
            resolved: str | None = os.path.normpath(cmd)
        elif "/" not in cmd and not cmd.startswith("$"):
            found = shutil.which(cmd, path=host_path)
            resolved = os.path.normpath(found) if found else None
        else:
            resolved = None
        if resolved is not None and os.path.exists(resolved):
            targets.append(resolved)
    return list(dict.fromkeys(targets))


def _collect_program_binds(
    program: str, host_path: str
) -> tuple[list[Path], list[str]]:
    binds: list[Path] = []
    extra_path_dirs: list[str] = []
    host_dirs = set(host_path.split(os.pathsep))
    queue = [program]
    seen: set[str] = set()
    while queue and len(seen) < 16:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        for candidate in _symlink_chain(current):
            binds += tool_roots_for_binary(candidate)
        interp = shebang_interpreter(current, host_path)
        if interp is None:
            continue
        for candidate in _symlink_chain(interp):
            binds += tool_roots_for_binary(candidate)
        interp_dir = os.path.dirname(interp)
        if interp_dir not in host_dirs and not any(
            Path(interp_dir).is_relative_to(root) for root in _STANDARD_ROOTS
        ):
            extra_path_dirs.append(interp_dir)
        if os.path.basename(interp) in _SHELL_NAMES:
            queue.extend(wrapper_exec_targets(current, host_path))
    return list(dict.fromkeys(binds)), list(dict.fromkeys(extra_path_dirs))


def auth_file_secrets(data: bytes) -> list[str]:
    # JSON string values, else KEY=VALUE or quoted tokens, of at least 20 chars.
    text = data.decode("utf-8-sig", "replace")
    try:
        parsed: object = json.loads(text)
    except (ValueError, RecursionError):
        parsed = None
    if parsed is None:
        tokens = (w.split("=", 1)[-1].strip("'\"") for w in text.split())
        return [t for t in tokens if len(t) >= _AUTH_SECRET_MIN_LEN]
    found: list[str] = []
    stack = [parsed]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str) and len(item) >= _AUTH_SECRET_MIN_LEN:
            found.append(item)
    return found


def read_auth_files(paths: Sequence[Path]) -> list[tuple[Path, bytes]]:
    # Each readable file with its path relative to the fake home (never with "..").
    if not paths:
        return []
    raw_home = _host_home()
    home = Path(os.path.abspath(raw_home)) if raw_home is not None else None
    real_home = Path(os.path.realpath(home)) if home is not None else None
    found: list[tuple[Path, bytes]] = []
    for auth in paths:
        try:
            logical = Path(os.path.abspath(auth.expanduser()))
            real = Path(os.path.realpath(logical))
            if not real.is_file():
                continue
            data = real.read_bytes()
        except (OSError, RuntimeError):
            continue
        if home is not None and logical.is_relative_to(home):
            rel = logical.relative_to(home)
        elif real_home is not None and real.is_relative_to(real_home):
            rel = real.relative_to(real_home)
        else:
            rel = Path(logical.name)
        found.append((rel, data))
    return found


def _sandbox_system_prompt_path(call_id: str) -> str:
    return f"{_SANDBOX_SYSTEM_PROMPT_DIR}/{call_id}/system-prompt.txt"


def _bwrap_options(
    workspace: SandboxWorkspace,
    box: Path,
    binds: Sequence[Path],
    env: Mapping[str, str],
    *,
    system_prompt_target: str | None = None,
    hook_mounts: Sequence[HookMount] = (),
    agy_allowlist_home: bool = False,
) -> list[str]:
    args = ["--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent"]
    args += ["--new-session", "--clearenv", "--tmpfs", "/", "--proc", "/proc"]
    args += ["--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp"]
    for path in _SYSTEM_DIRS:
        if os.path.islink(path):
            args += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            args += ["--ro-bind", path, path]
    for path in _MINIMAL_ETC:
        if os.path.exists(path):
            args += ["--ro-bind", os.path.realpath(path), path]
    args += ["--ro-bind", str(box / "passwd"), "/etc/passwd"]
    args += ["--ro-bind", str(box / "group"), "/etc/group"]
    args += ["--bind", str(box / "home"), _SANDBOX_HOME]
    if agy_allowlist_home:
        args += ["--bind", str(box / "allowlist"), _SANDBOX_ALLOWLIST_HOME]
    if system_prompt_target is not None:
        args += [
            "--ro-bind",
            str(box / "sysprompt" / "system_prompt.txt"),
            system_prompt_target,
        ]
    for path in binds:
        if path.exists():
            args += ["--ro-bind", str(path), str(path)]
    for target, host in sorted(workspace.mounts.items(), key=lambda kv: str(kv[0])):
        args += ["--ro-bind", str(host), str(target)]
    for mount in hook_mounts:
        args += ["--bind" if mount.rw else "--ro-bind", mount.src, mount.dst]
    for key, value in sorted(env.items()):
        args += ["--setenv", key, value]
    cwd = workspace.cwd
    if cwd == DEFAULT_SANDBOX_CWD:
        args += ["--dir", str(cwd)]
    return [*args, "--chdir", str(cwd)]


def _sandbox_env(
    config: LaunchConfig,
    workspace: SandboxWorkspace,
    path: str,
    *,
    runner: str | None = None,
    hook_env: Mapping[str, str] | None = None,
    unset_codex_home: bool = False,
    home_override: str | None = None,
) -> dict[str, str]:
    effective_runner = config.runner if runner is None else runner
    effective_home = home_override or _SANDBOX_HOME
    env = {
        "HOME": effective_home,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TMPDIR": "/tmp",
        "GIT_PAGER": "cat",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "PATH": path,
    }
    if effective_runner == "claude":
        # claude refuses bypass mode as uid 0 unless told it runs in bwrap.
        env |= {"CLAUDE_CODE_SILENT_TURN_REMINDER": "0", "CLAUDE_CODE_BUBBLEWRAP": "1"}
    elif effective_runner == "agy":
        env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
    host = {**os.environ, **config.extra_env}
    for key in (*workspace.pass_env, *config.secret_env):
        if key in host:
            env[key] = host[key]
    if effective_runner == "claude" and not config.prompt_caching:
        env["DISABLE_PROMPT_CACHING"] = "1"
    merged = env | dict(config.extra_env)
    if unset_codex_home:
        merged.pop("CODEX_HOME", None)
    if hook_env:
        merged |= dict(hook_env)
    # Keep the sandbox home, interpreter PATH, and automation marker even if pass_env or extra_env sets them.
    return merged | {"HOME": effective_home, "PATH": path, "AGENTKIT_AUTOMATED": "1"}


def _write_box(
    box: Path,
    auth: Sequence[tuple[Path, bytes]],
    *,
    system_prompt: str | None = None,
    runner: str | None = None,
    tools: Tools = FULL_TOOLS,
    gemini_source: Path | None = None,
) -> None:
    home = box / "home"
    home.mkdir(mode=0o700)
    uid, gid = os.getuid(), os.getgid()
    passwd = f"agent:x:{uid}:{gid}:agent:{_SANDBOX_HOME}:/bin/sh\n"
    (box / "passwd").write_text(passwd, encoding="ascii")
    (box / "group").write_text(f"agent:x:{gid}:\n", encoding="ascii")
    for rel, data in auth:
        dest = home / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        dest.chmod(0o600)
    if runner == "agy" and isinstance(tools, AllowlistTools):
        allowlist = box / "allowlist"
        allowlist.mkdir(mode=0o700)
        if gemini_source is None:
            (home / ".gemini" / "antigravity-cli").mkdir(parents=True, exist_ok=True)
            source: Path | None = home / ".gemini"
        else:
            source = gemini_source
        write_sandbox_agy_allowlist(
            allowlist,
            tools,
            Path(_SANDBOX_ALLOWLIST_HOME),
            sandbox_home=Path(_SANDBOX_HOME),
            gemini_source=source,
        )
    if system_prompt is not None:
        prompt_dir = box / "sysprompt"
        prompt_dir.mkdir(mode=0o700)
        os.chmod(prompt_dir, 0o700)
        write_private_text(prompt_dir / "system_prompt.txt", system_prompt)


@contextlib.contextmanager
def _plan_sandbox(
    req: OneShotRequest,
    workspace: SandboxWorkspace,
    runner: str,
    auth: Sequence[tuple[Path, bytes]],
    secrets: tuple[str, ...],
    program: str,
    bwrap: str | None,
    prepared: PreparedLaunch | None,
) -> Generator[SpawnPlan, None, None]:
    if bwrap is None:
        raise ConfigError("bwrap not found")
    host_path = os.environ.get("PATH", "/usr/bin:/bin")
    binds, extra_path_dirs = _collect_program_binds(program, host_path)
    sandbox_path = (
        ":".join([*extra_path_dirs, host_path]) if extra_path_dirs else host_path
    )
    system_prompt_target = (
        _sandbox_system_prompt_path(req.call_id)
        if req.system_prompt is not None
        else None
    )
    routed = runner != req.config.runner
    model = req.config.model.lower() if routed else req.config.model
    effort = req.config.effort.lower() if routed else req.config.effort
    agy_allowlist = runner == "agy" and isinstance(req.tools, AllowlistTools)
    gemini_mount = (
        find_mount(prepared, Path(_SANDBOX_HOME) / ".gemini") if agy_allowlist else None
    )
    if gemini_mount is not None and gemini_mount.rw:
        (Path(gemini_mount.src) / "antigravity-cli").mkdir(
            mode=0o700, parents=True, exist_ok=True
        )
    allowlist_dir = Path(_SANDBOX_ALLOWLIST_HOME) if agy_allowlist else None
    argv = builtin_argv(
        runner,
        program,
        model,
        effort,
        tools=req.tools,
        allowlist_dir=allowlist_dir,
        system_prompt_file=system_prompt_target,
        extra_args=prepared.extra_args if prepared is not None else (),
    )
    scratch = workspace.scratch_dir
    scratch_dir = os.path.abspath(scratch.expanduser()) if scratch else None
    if scratch_dir is not None:
        os.makedirs(scratch_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agentkit-box-", dir=scratch_dir) as td:
        box = Path(td)
        _write_box(
            box,
            () if routed else auth,
            system_prompt=req.system_prompt,
            runner=runner,
            tools=req.tools,
            gemini_source=Path(gemini_mount.src) if gemini_mount is not None else None,
        )
        env = _sandbox_env(
            req.config,
            workspace,
            sandbox_path,
            runner=runner,
            hook_env=prepared.env if prepared is not None else None,
            unset_codex_home=(
                prepared is not None
                and runner == "codex"
                and "CODEX_HOME" not in prepared.env
            ),
            home_override=_SANDBOX_ALLOWLIST_HOME if agy_allowlist else None,
        )
        opts = _bwrap_options(
            workspace,
            box,
            binds,
            env,
            system_prompt_target=system_prompt_target,
            hook_mounts=prepared.mounts if prepared is not None else (),
            agy_allowlist_home=agy_allowlist,
        )
        yield SpawnPlan(
            argv=tuple(argv),
            env={},
            bwrap=BwrapWrap(bwrap, tuple(opts)),
            secrets=secrets,
        )


def run_sandboxed(req: OneShotRequest) -> RunnerResult:
    config, workspace = req.config, req.workspace
    if not isinstance(workspace, SandboxWorkspace):
        raise ConfigError("run_sandboxed needs a SandboxWorkspace")
    runner = config.runner
    if not isinstance(runner, str):
        raise ConfigError("run_sandboxed needs a built-in runner")
    auth = read_auth_files(workspace.auth_files)
    secrets = tuple(s for _, data in auth for s in auth_file_secrets(data))
    return run_builtin(
        req,
        runner=runner,
        home_isolated=True,
        memory_limit_mb=workspace.memory_limit_mb,
        mode="sandbox",
        lane=config.lane or "call",
        ephemeral=True,
        cwd_for_hook=str(workspace.cwd),
        plan_spawn=lambda active_runner, program, bwrap, active: _plan_sandbox(
            req, workspace, active_runner, auth, secrets, program, bwrap, active
        ),
        target_home=_SANDBOX_HOME,
        early_secrets=secrets,
        resolve_symlinks=True,
        require_bwrap=True,
    )
