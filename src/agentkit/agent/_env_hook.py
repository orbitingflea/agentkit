# Opt-in external launch hook protocol (prepare / watch / release) for built-in CLIs.

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import IO, Any, Literal

from agentkit.agent._proc import ManagedProcess, ProcError, run_process, spawn_process
from agentkit.agent._types import ErrorKind, LaunchLane

__all__ = [
    "HookLane",
    "HookMode",
    "HookMount",
    "LaunchHookError",
    "LaunchWatch",
    "PreparedLaunch",
    "find_mount",
    "host_bwrap_options",
    "mark_container_ephemeral",
    "prepare_launch",
    "release_launch",
    "remove_hook_container",
    "resolve_launch_hook",
    "watch_launch",
    "write_bwrap_args",
]

HookMode = Literal["host", "sandbox"]
HookLane = LaunchLane

_HOOK_ENV_PRIMARY = "AGENTKIT_LAUNCH_HOOK"
_HOOK_ENV_FALLBACK = "AGENT_LAUNCH_HOOK"
_PREPARE_MAX_TIMEOUT_S = 30.0
_RELEASE_TIMEOUT_S = 10.0
_WATCH_EOF_GRACE_S = 1.0
_HOOK_PROVIDER_SUBDIRS = frozenset({"claude", "codex", "gemini"})
_EPHEMERAL_MARKER = ".ephemeral"
_log = logging.getLogger("agentkit")


class LaunchHookError(Exception):
    """Structured failure raised when preparing an external launch hook."""

    def __init__(
        self,
        error_kind: ErrorKind,
        message: str,
        *,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.error_kind = error_kind
        self.message = message
        self.retry_after_s = retry_after_s


@dataclass(frozen=True, slots=True)
class HookMount:
    """One host-to-guest bind mount returned by the external launch hook."""

    src: str
    dst: str
    rw: bool = False


@dataclass(frozen=True, slots=True)
class PreparedLaunch:
    """Validated result of ``<hook> prepare`` for a single CLI launch."""

    hook_cmd: tuple[str, ...]
    lease_id: str
    lease_epoch: int
    host_config_dir: str
    mounts: tuple[HookMount, ...]
    env: Mapping[str, str]
    extra_args: tuple[str, ...]
    provider: str | None = None


def resolve_launch_hook(
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...] | None:
    """Return parsed hook argv from AGENTKIT_LAUNCH_HOOK or AGENT_LAUNCH_HOOK, else None."""
    source = os.environ if env is None else env
    if _HOOK_ENV_PRIMARY in source:
        raw = source[_HOOK_ENV_PRIMARY]
    else:
        raw = source.get(_HOOK_ENV_FALLBACK)
    if raw is None or not raw.strip():
        return None
    try:
        tokens = tuple(shlex.split(raw))
    except ValueError as exc:
        raise LaunchHookError(
            "setup_failed", f"invalid launch hook command: {exc}"
        ) from exc
    if not tokens:
        return None
    return tokens


def _parse_error_json(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) > 1:
        candidates.append(lines[-1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _check_str(value: object, label: str, *, empty_ok: bool = False) -> str:
    if not isinstance(value, str) or "\0" in value or (not empty_ok and not value):
        raise LaunchHookError("setup_failed", f"launch hook {label} must be a string")
    return value


def _parse_mounts(raw: object) -> tuple[HookMount, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise LaunchHookError("setup_failed", "launch hook mounts must be a list")
    mounts: list[HookMount] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise LaunchHookError(
                "setup_failed", f"launch hook mounts[{idx}] must be an object"
            )
        src = _check_str(item.get("src"), f"mounts[{idx}].src")
        dst = _check_str(item.get("dst"), f"mounts[{idx}].dst")
        if not os.path.isabs(src) or not os.path.isabs(dst):
            raise LaunchHookError(
                "setup_failed",
                f"launch hook mounts[{idx}] src and dst must be absolute paths",
            )
        rw = item.get("rw", False)
        if not isinstance(rw, bool):
            raise LaunchHookError(
                "setup_failed", f"launch hook mounts[{idx}].rw must be a bool"
            )
        mounts.append(HookMount(src=src, dst=dst, rw=rw))
    return tuple(mounts)


def _parse_env(raw: object) -> Mapping[str, str]:
    if raw is None:
        return MappingProxyType({})
    if not isinstance(raw, dict):
        raise LaunchHookError("setup_failed", "launch hook env must be an object")
    parsed: dict[str, str] = {}
    for key, value in raw.items():
        k = _check_str(key, "env key")
        if "=" in k:
            raise LaunchHookError("setup_failed", f"launch hook env key has '=': {k!r}")
        parsed[k] = _check_str(value, f"env[{k!r}]", empty_ok=True)
    return MappingProxyType(parsed)


def _parse_extra_args(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise LaunchHookError("setup_failed", "launch hook extra_args must be a list")
    return tuple(
        _check_str(arg, f"extra_args[{idx}]", empty_ok=True)
        for idx, arg in enumerate(raw)
    )


def _parse_prepare_response(hook_cmd: tuple[str, ...], stdout: bytes) -> PreparedLaunch:
    try:
        data = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise LaunchHookError(
            "setup_failed", f"launch hook prepare returned invalid JSON: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise LaunchHookError(
            "setup_failed", "launch hook prepare output must be a JSON object"
        )
    version = data.get("v", 1)
    if isinstance(version, bool) or version != 1:
        raise LaunchHookError(
            "setup_failed", f"unsupported launch hook protocol version: {version!r}"
        )
    lease_id = _check_str(data.get("lease_id"), "lease_id")
    epoch = data.get("lease_epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise LaunchHookError(
            "setup_failed", f"launch hook lease_epoch must be int >= 0: {epoch!r}"
        )
    host_config_dir = _check_str(
        data.get("host_config_dir", ""), "host_config_dir", empty_ok=True
    )
    raw_provider = data.get("provider")
    provider = None if raw_provider is None else _check_str(raw_provider, "provider")
    return PreparedLaunch(
        hook_cmd=hook_cmd,
        lease_id=lease_id,
        lease_epoch=epoch,
        host_config_dir=host_config_dir,
        mounts=_parse_mounts(data.get("mounts")),
        env=_parse_env(data.get("env")),
        extra_args=_parse_extra_args(data.get("extra_args")),
        provider=provider,
    )


def _prepare_failure(returncode: int, stderr: bytes, stdout: bytes) -> LaunchHookError:
    stderr_text = stderr.decode("utf-8", "replace").strip()
    stdout_text = stdout.decode("utf-8", "replace").strip()
    parsed = _parse_error_json(stderr_text) or _parse_error_json(stdout_text)
    if parsed is not None and parsed.get("error") == "no_available_account":
        retry_raw = parsed.get("retry_after_s")
        retry_after: float | None = None
        if isinstance(retry_raw, (int, float)) and not isinstance(retry_raw, bool):
            retry_after = float(retry_raw)
        suffix = f" (retry_after_s={retry_after:g})" if retry_after is not None else ""
        return LaunchHookError(
            "model_busy",
            f"launch hook: no_available_account{suffix}",
            retry_after_s=retry_after,
        )
    detail = stderr_text or stdout_text or f"exit {returncode}"
    return LaunchHookError("setup_failed", f"launch hook prepare failed: {detail}")


def prepare_launch(
    hook_cmd: tuple[str, ...],
    *,
    session_id: str,
    provider: str,
    lane: HookLane,
    model: str,
    cwd: str,
    mode: HookMode,
    ephemeral: bool,
    target_home: str | None = None,
    resume_id: str | None = None,
    alternate_providers: Sequence[str] = (),
    timeout_seconds: float = _PREPARE_MAX_TIMEOUT_S,
    env: Mapping[str, str] | None = None,
) -> PreparedLaunch:
    """Invoke ``<hook> prepare`` and validate the returned launch configuration."""
    payload: dict[str, Any] = {
        "v": 1,
        "session_id": session_id,
        "provider": provider,
        "lane": lane,
        "model": model,
        "cwd": cwd,
        "mode": mode,
        "ephemeral": ephemeral,
    }
    if target_home is not None:
        payload["target_home"] = target_home
    if resume_id is not None:
        payload["resume_id"] = resume_id
    if alternate_providers:
        payload["alternate_providers"] = list(alternate_providers)
    stdin_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    hook_timeout = min(max(float(timeout_seconds), 1.0), _PREPARE_MAX_TIMEOUT_S)
    proc_env: Mapping[str, str] = os.environ if env is None else env
    try:
        outcome = run_process(
            [*hook_cmd, "prepare"],
            stdin=stdin_bytes,
            env=proc_env,
            timeout_seconds=hook_timeout,
        )
    except (OSError, ProcError) as exc:
        raise LaunchHookError(
            "setup_failed", f"cannot start launch hook: {exc}"
        ) from exc
    if outcome.timed_out:
        raise LaunchHookError(
            "timed_out", f"launch hook prepare timed out after {hook_timeout:g}s"
        )
    if outcome.returncode != 0:
        raise _prepare_failure(outcome.returncode, outcome.stderr, outcome.stdout)
    return _parse_prepare_response(hook_cmd, outcome.stdout)


def _ndjson_line(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        + b"\n"
    )


class LaunchWatch:
    """Active ``<hook> watch`` process renewing one prepared lease."""

    def __init__(self, proc: ManagedProcess, untrack_bytes: bytes) -> None:
        self._proc = proc
        self._untrack_bytes = untrack_bytes

    def stop(self) -> None:
        """Untrack the lease, close stdin for EOF exit, and tear down the group."""
        self._proc.stop(
            final_stdin=self._untrack_bytes,
            eof_grace_seconds=_WATCH_EOF_GRACE_S,
        )


def watch_launch(
    prepared: PreparedLaunch,
    *,
    provider: str,
    model: str = "",
    cwd: str = "",
    env: Mapping[str, str] | None = None,
) -> LaunchWatch | None:
    """Invoke ``<hook> watch`` and track ``prepared`` (best-effort; never raises)."""
    track_payload: dict[str, Any] = {
        "cmd": "track",
        "lease_id": prepared.lease_id,
        "lease_epoch": prepared.lease_epoch,
        "provider": provider,
        "host_config_dir": prepared.host_config_dir,
    }
    if model:
        track_payload["model"] = model
    if cwd:
        track_payload["cwd"] = cwd
    untrack_payload: dict[str, Any] = {
        "cmd": "untrack",
        "lease_id": prepared.lease_id,
        "lease_epoch": prepared.lease_epoch,
    }
    proc_env: Mapping[str, str] = os.environ if env is None else env
    try:
        proc = spawn_process([*prepared.hook_cmd, "watch"], env=proc_env)
    except (OSError, ProcError) as exc:
        _log.warning("launch hook watch failed to start: %s", exc)
        return None
    try:
        tracked = proc.write_stdin(_ndjson_line(track_payload))
    except BaseException:
        proc.stop(eof_grace_seconds=0.0)
        raise
    if not tracked:
        proc.stop(eof_grace_seconds=0.0)
        _log.warning("launch hook watch closed stdin during track")
        return None
    return LaunchWatch(proc, _ndjson_line(untrack_payload))


def release_launch(
    prepared: PreparedLaunch,
    *,
    reason: str,
    native_session_id: str | None = None,
    error_kind: ErrorKind | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Invoke ``<hook> release`` (best-effort; never raises)."""
    payload: dict[str, Any] = {
        "v": 1,
        "lease_id": prepared.lease_id,
        "lease_epoch": prepared.lease_epoch,
        "reason": reason,
    }
    if native_session_id:
        payload["native_session_id"] = native_session_id
    if error_kind is not None:
        report: dict[str, Any] = {"error_kind": error_kind}
        if error_kind in ("quota_exhausted", "model_busy"):
            report["rate_limit"] = True
        payload["report"] = report
    stdin_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    proc_env: Mapping[str, str] = os.environ if env is None else env
    try:
        outcome = run_process(
            [*prepared.hook_cmd, "release"],
            stdin=stdin_bytes,
            env=proc_env,
            timeout_seconds=_RELEASE_TIMEOUT_S,
        )
    except (OSError, ProcError) as exc:
        _log.warning("launch hook release failed: %s", exc)
        return
    if outcome.timed_out:
        _log.warning("launch hook release timed out after %gs", _RELEASE_TIMEOUT_S)
        return
    if outcome.returncode != 0:
        detail = outcome.stderr.decode("utf-8", "replace").strip()
        _log.warning(
            "launch hook release exited %d%s",
            outcome.returncode,
            f": {detail}" if detail else "",
        )


def _container_dir_from_host_config(
    host_config_dir: str,
    *,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    if (
        not host_config_dir
        or "\0" in host_config_dir
        or not os.path.isabs(host_config_dir)
    ):
        return None
    cfg_path = Path(os.path.normpath(host_config_dir))
    if cfg_path.name not in _HOOK_PROVIDER_SUBDIRS or os.path.islink(cfg_path):
        return None
    container_dir = cfg_path.parent
    name = container_dir.name
    if (
        container_dir == container_dir.parent
        or not name
        or name.startswith(("_", "."))
        or not os.path.isdir(container_dir)
        or os.path.islink(container_dir)
    ):
        return None
    home = (os.environ if env is None else env).get("HOME")
    if home and os.path.realpath(container_dir) == os.path.realpath(home):
        return None
    return container_dir


def mark_container_ephemeral(
    host_config_dir: str,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Create or refresh ``.ephemeral`` in the hook container directory (best-effort)."""
    container_dir = _container_dir_from_host_config(host_config_dir, env=env)
    if container_dir is None:
        return False
    marker = container_dir / _EPHEMERAL_MARKER
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(marker, flags, 0o600)
        try:
            os.utime(fd, None)
        finally:
            os.close(fd)
    except OSError as exc:
        _log.warning("cannot mark launch hook container ephemeral: %s", exc)
        return False
    return True


def remove_hook_container(
    host_config_dir: str,
    *,
    expected_names: Sequence[str],
    env: Mapping[str, str] | None = None,
) -> bool:
    """Remove a newly created hook container matching ``expected_names`` (best-effort)."""
    container_dir = _container_dir_from_host_config(host_config_dir, env=env)
    if container_dir is None or container_dir.name not in expected_names:
        return False
    try:
        shutil.rmtree(container_dir)
    except FileNotFoundError:
        return False
    except OSError as exc:
        _log.warning("cannot remove launch hook container: %s", exc)
        return False
    return True


def host_bwrap_options(
    prepared: PreparedLaunch,
    *,
    extra_env: Mapping[str, str] = MappingProxyType({}),
    unset_env: Sequence[str] = (),
) -> list[str]:
    """Build bwrap --args options for HostWorkspace overlay mounts and env."""
    args = ["--dev-bind", "/", "/", "--die-with-parent"]
    for mount in prepared.mounts:
        args += ["--bind" if mount.rw else "--ro-bind", mount.src, mount.dst]
    for key in unset_env:
        args += ["--unsetenv", key]
    merged_env = {**prepared.env, **extra_env}
    for key, value in sorted(merged_env.items()):
        args += ["--setenv", key, value]
    return args


def find_mount(prepared: PreparedLaunch | None, dst: Path) -> HookMount | None:
    """Return the first hook mount targeting ``dst`` (normalized), else None."""
    if prepared is None:
        return None
    target = os.path.normpath(str(dst))
    for mount in prepared.mounts:
        if os.path.normpath(mount.dst) == target:
            return mount
    return None


def write_bwrap_args(handle: IO[bytes], words: Sequence[str]) -> int:
    """Write NUL-delimited bwrap --args words and rewind; return the file descriptor."""
    handle.write(b"".join(w.encode("utf-8", "surrogateescape") + b"\0" for w in words))
    handle.seek(0)
    return handle.fileno()
