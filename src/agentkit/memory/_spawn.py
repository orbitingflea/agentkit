"""Detached drainer/compactor spawning and manual nudge intake."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from agentkit.agent import SessionTarget
from agentkit.memory import (
    DEFAULT_DELTA_TOKENS_THRESHOLD,
    DEFAULT_IDLE_FALLBACK_SECONDS,
    ConfigError,
    NudgeOutcome,
    Pool,
    ValidationError,
)
from agentkit.memory._bookmarks import (
    record_target_trigger,
    resolve_session_targets,
    validate_key,
)
from agentkit.memory._config import default_host_config_path, load_host_config
from agentkit.memory._hook_policy import is_organizer_env
from agentkit.memory._locks import (
    _QUEUE_DIRNAME,
    _QUEUE_RUN_DIRNAME,
    _probe_run_lock,
    ensure_real_state_dir,
    ensure_safe_dir,
)
from agentkit.memory._quota import load_profile_quota_not_before
from agentkit.memory._session_state import (
    _validate_session_id,
    default_state_dir,
)
from agentkit.memory._store import has_initialized_pool, validate_pool_roots

__all__ = [
    "_can_spawn_drainer",
    "_compact_cmd",
    "_drainer_env",
    "_resolve_extractor_policy",
    "_run_lock_path",
    "_spawn_compactor",
    "_spawn_drainer",
    "_spawn_via_systemd_user",
    "_try_spawn_drainer",
    "nudge_organizer",
]

_DRAINER_ENV_KEYS = frozenset(
    {
        "HOME",
        "PATH",
        "LANG",
        "PYTHONPATH",
        "TMPDIR",
        "AGENTKIT_LAUNCH_HOOK",
        "AGENTKIT_STORE_CONFIG",
        "AGENT_LAUNCH_HOOK",
    }
)


def _drainer_env() -> dict[str, str]:
    return {
        key: val
        for key, val in os.environ.items()
        if (key in _DRAINER_ENV_KEYS or key.startswith("XDG_"))
        and "\n" not in val
        and "\r" not in val
    }


def _run_lock_path(state_dir: Path, key: str) -> Path:
    real_state = ensure_real_state_dir(state_dir)
    q_dir = real_state / _QUEUE_DIRNAME
    ensure_safe_dir(q_dir)
    run_dir = q_dir / _QUEUE_RUN_DIRNAME
    ensure_safe_dir(run_dir)
    return run_dir / f"{validate_key(key)}.lock"


def _resolve_extractor_policy(
    host_config: Path | None,
) -> tuple[float, int, str | None]:
    target = host_config
    if target is None and not default_host_config_path().is_file():
        return (
            DEFAULT_IDLE_FALLBACK_SECONDS,
            DEFAULT_DELTA_TOKENS_THRESHOLD,
            None,
        )
    try:
        cfg = load_host_config(target)
        return (
            cfg.extractor.idle_fallback_seconds,
            cfg.extractor.delta_tokens_threshold,
            cfg.extractor.profile.name,
        )
    except (ConfigError, OSError):
        return (
            DEFAULT_IDLE_FALLBACK_SECONDS,
            DEFAULT_DELTA_TOKENS_THRESHOLD,
            None,
        )


def _spawn_via_systemd_user(cmd: list[str]) -> bool:
    if not cmd or sys.platform != "linux" or not os.environ.get("XDG_RUNTIME_DIR"):
        return False
    systemd_run = shutil.which("systemd-run")
    if systemd_run is None:
        return False
    env_flags = [f"--setenv={key}" for key in sorted(_drainer_env())]
    unit_cmd = [
        systemd_run,
        "--user",
        "--no-block",
        "--collect",
        "--quiet",
        *env_flags,
        "--",
        cmd[0],
        *(arg.replace("$", "$$") for arg in cmd[1:]),
    ]
    try:
        result = subprocess.run(
            unit_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _drain_cmd(
    key: str, state_dir: Path, *, host_config: Path | None = None
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "agentkit",
        "memory",
        "drain",
        f"--key={key}",
        f"--state-dir={state_dir}",
    ]
    if host_config is not None:
        cmd.append(f"--host={os.path.realpath(host_config.expanduser())}")
    return cmd


def _spawn_detached(cmd: list[str]) -> int | None:
    if _spawn_via_systemd_user(cmd):
        return None
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=_drainer_env(),
    )
    return proc.pid


def _spawn_drainer(
    key: str, state_dir: Path, *, host_config: Path | None = None
) -> int | None:
    return _spawn_detached(_drain_cmd(key, state_dir, host_config=host_config))


def _can_spawn_drainer(
    key: str,
    state_dir: Path,
    *,
    profile: str | None,
    now: float | None = None,
) -> bool:
    if (
        profile is not None
        and load_profile_quota_not_before(state_dir, profile, now=now) is not None
    ):
        return False
    return _probe_run_lock(_run_lock_path(state_dir, key))


def _try_spawn_drainer(
    key: str,
    state_dir: Path,
    *,
    profile: str | None,
    host_config: Path | None = None,
    now: float | None = None,
) -> tuple[bool, int | None]:
    if not _can_spawn_drainer(key, state_dir, profile=profile, now=now):
        return False, None
    return True, _spawn_drainer(key, state_dir, host_config=host_config)


def _compact_cmd(
    pool: Pool,
    state_dir: Path,
    *,
    host_config: Path | None = None,
    auto_push: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "agentkit",
        "memory",
        "compact",
        f"--pool={pool.value}",
        "--mode=auto",
        "--enforce-min-gap",
        f"--state-dir={state_dir}",
    ]
    if auto_push:
        cmd.append("--push")
    if host_config is not None:
        cmd.append(f"--host={os.path.realpath(host_config.expanduser())}")
    return cmd


def _spawn_compactor(
    pool: Pool,
    state_dir: Path,
    *,
    host_config: Path | None = None,
    auto_push: bool = False,
) -> int | None:
    return _spawn_detached(
        _compact_cmd(pool, state_dir, host_config=host_config, auto_push=auto_push)
    )


def nudge_organizer(
    synced: Path | None = None,
    local: Path | None = None,
    *,
    session: str | None = None,
    targets: Sequence[SessionTarget] = (),
    reason: str = "",
    host_config: Path | None = None,
    state_dir: Path | None = None,
    spawn: bool = True,
    now: float | None = None,
) -> NudgeOutcome:
    """Mark session target(s) for immediate extraction and spawn a detached drainer if idle."""
    if is_organizer_env():
        raise ValidationError("organizer sessions cannot nudge the maintainer")
    if session is not None:
        _validate_session_id(session)
    layout = validate_pool_roots(synced, local)
    if not has_initialized_pool(layout):
        raise ValidationError("no initialized memory items directories found")

    effective_state = ensure_real_state_dir(
        state_dir if state_dir is not None else default_state_dir()
    )
    validated_targets = resolve_session_targets(
        targets,
        session=session,
        state_dir=effective_state,
        command_name="nudge",
    )

    keys: list[str] = []
    for target in validated_targets:
        keys.append(
            record_target_trigger(
                effective_state,
                layout,
                target,
                session=session,
                host_config=host_config,
                reason=reason,
                force_extract=True,
                now=now,
            )
        )

    if not spawn:
        return NudgeOutcome(status="queued", session=session, pid=None)

    _, _, profile = _resolve_extractor_policy(host_config)
    spawned_any = False
    last_pid: int | None = None
    for key in keys:
        did_spawn, pid = _try_spawn_drainer(
            key, effective_state, profile=profile, host_config=host_config, now=now
        )
        if did_spawn:
            last_pid = pid
            spawned_any = True

    return NudgeOutcome(
        status="spawned" if spawned_any else "queued",
        session=session,
        pid=last_pid,
    )
