"""Read-only diagnostics for agentkit installation, config, hooks, and subscriptions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from agentkit import __version__
from agentkit._doctor._config import check_config
from agentkit._doctor._env import check_agents, check_binaries
from agentkit._doctor._state import check_subscriptions, check_sync_and_hooks
from agentkit._doctor._types import DoctorCheck, DoctorReport, Status
from agentkit.agent._platform import IS_WINDOWS

__all__ = ["DoctorCheck", "DoctorReport", "Status", "run_doctor"]


def _resolve_dir(raw: Path | None, *, fallback: Path) -> Path:
    if raw is None:
        return Path(os.path.abspath(str(fallback)))
    return Path(os.path.abspath(os.path.expanduser(os.fspath(raw))))


def run_doctor(
    *,
    home: Path | None = None,
    project: Path | None = None,
) -> DoctorReport:
    """Run all read-only diagnostic checks for home (and optional project folder)."""
    resolved_home = _resolve_dir(home, fallback=Path.home())
    resolved_project = (
        Path(os.path.abspath(os.path.expanduser(os.fspath(project))))
        if project is not None
        else None
    )
    config_checks, active_modules = check_config(resolved_home, is_windows=IS_WINDOWS)
    binary_checks, node_path, runner_path = check_binaries(
        resolved_home,
        active_modules,
        is_windows=IS_WINDOWS,
        platform_name=sys.platform,
    )
    agent_checks = check_agents(resolved_home)
    sync_checks = check_sync_and_hooks(
        resolved_home,
        resolved_project,
        node_path=node_path,
        runner_path=runner_path,
        is_windows=IS_WINDOWS,
    )
    subscription_checks = check_subscriptions(resolved_home, is_windows=IS_WINDOWS)

    checks = (
        *config_checks,
        *binary_checks,
        *agent_checks,
        *sync_checks,
        *subscription_checks,
    )
    return DoctorReport(
        version=__version__,
        platform=sys.platform,
        home=str(resolved_home),
        project=str(resolved_project) if resolved_project is not None else None,
        checks=checks,
    )
