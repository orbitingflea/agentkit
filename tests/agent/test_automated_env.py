from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from fakes import (
    CODEX_TID,
    RUNNER_NAMES,
    RunnerName,
    bwrap_setenv_map,
    run_host_env_probe,
    run_sandbox_env_probe,
)

from agentkit.agent import LaunchConfig, SandboxWorkspace
from agentkit.agent._host import _host_env
from agentkit.agent._sandbox import _bwrap_options, _sandbox_env


def test_host_env_strips_outer_t3_and_memrun_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = (
        "T3CODE_THREAD_ID",
        "T3CODE_SESSION",
        "T3_ACP_MCP_ENDPOINT",
        "T3_ACP_MCP_TOKEN",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "MEMRUN_JOB",
    )
    for key in keys:
        monkeypatch.setenv(key, "outer-val")
    env = _host_env(LaunchConfig(runner="claude", model="m"))
    for key in keys:
        assert key not in env
    assert env["AGENTKIT_AUTOMATED"] == "1"


@pytest.mark.parametrize("runner", RUNNER_NAMES)
def test_host_run_and_session_stamp_automated_env(
    runner: RunnerName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)
    one_shot, turn1, turn2, session, _ws, _script = run_host_env_probe(
        runner,
        tmp_path,
        fake_cli,
        env_fields={"automated": "AGENTKIT_AUTOMATED"},
        extra_env={"AGENTKIT_AUTOMATED": "0"},
    )
    assert one_shot["automated"] == "1"
    assert turn1["automated"] == "1"
    if runner == "codex":
        assert session.session_id == CODEX_TID
    assert turn2["automated"] == "1"


def test_sandbox_env_and_bwrap_options_stamp_automated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTKIT_AUTOMATED", "0")
    cfg = LaunchConfig(
        runner="claude",
        model="m",
        extra_env={"AGENTKIT_AUTOMATED": "0"},
    )
    ws = SandboxWorkspace({}, pass_env=["AGENTKIT_AUTOMATED"])
    env = _sandbox_env(cfg, ws, "/usr/bin:/bin")
    assert env["AGENTKIT_AUTOMATED"] == "1"
    assert (
        bwrap_setenv_map(_bwrap_options(ws, tmp_path, (), env))["AGENTKIT_AUTOMATED"]
        == "1"
    )


@pytest.mark.usefixtures("require_bwrap")
@pytest.mark.parametrize("runner", RUNNER_NAMES)
def test_sandbox_run_end_to_end_stamps_automated_env(
    runner: RunnerName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)
    reply = run_sandbox_env_probe(
        runner,
        tmp_path,
        fake_cli,
        env_fields={"automated": "AGENTKIT_AUTOMATED"},
        extra_env={"AGENTKIT_AUTOMATED": "0"},
    )
    assert reply["automated"] == "1"
