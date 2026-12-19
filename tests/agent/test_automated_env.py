from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest

from agentkit.agent import HostWorkspace, LaunchConfig, SandboxWorkspace, Session, run
from agentkit.agent._host import _host_env
from agentkit.agent._sandbox import _bwrap_options, _sandbox_env

_Runner = Literal["claude", "codex", "agy"]
_RUNNERS: tuple[_Runner, ...] = ("claude", "codex", "agy")
_CODEX_TID = "019d0000-0000-7000-8000-000000000001"


def test_host_env_strips_outer_t3_and_memrun_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "T3CODE_THREAD_ID",
        "T3CODE_SESSION",
        "T3_ACP_MCP_ENDPOINT",
        "T3_ACP_MCP_TOKEN",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "MEMRUN_JOB",
    ):
        monkeypatch.setenv(key, "outer-val")
    env = _host_env(LaunchConfig(runner="claude", model="m"))
    for key in (
        "T3CODE_THREAD_ID",
        "T3CODE_SESSION",
        "T3_ACP_MCP_ENDPOINT",
        "T3_ACP_MCP_TOKEN",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "MEMRUN_JOB",
    ):
        assert key not in env
    assert env["AGENTKIT_AUTOMATED"] == "1"


@pytest.mark.parametrize("runner", _RUNNERS)
def test_host_run_and_session_stamp_automated_env(
    runner: _Runner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    script = fake_cli(
        tmp_path / "bin" / runner, env_fields={"automated": "AGENTKIT_AUTOMATED"}
    )

    cfg = LaunchConfig(
        runner=runner,
        model="m",
        binary_path=script,
        extra_env={"AGENTKIT_AUTOMATED": "0"},
    )
    ws = HostWorkspace(work)

    one_shot = run("hi", config=cfg, workspace=ws, ledger_path=None).record
    assert one_shot.ok, one_shot.error_message
    assert json.loads(one_shot.reply or "")["automated"] == "1"

    session = Session(cfg, ws, ledger_path=None)
    turn1 = session.turn("first").record
    assert turn1.ok, turn1.error_message
    assert json.loads(turn1.reply or "")["automated"] == "1"
    if runner == "codex":
        assert session.session_id == _CODEX_TID

    turn2 = session.turn("second").record
    assert turn2.ok, turn2.error_message
    assert json.loads(turn2.reply or "")["automated"] == "1"


@pytest.mark.parametrize("runner", _RUNNERS)
def test_sandbox_env_and_bwrap_options_stamp_automated(
    runner: _Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTKIT_AUTOMATED", "0")
    cfg = LaunchConfig(
        runner=runner,
        model="m",
        extra_env={"AGENTKIT_AUTOMATED": "0"},
    )
    ws = SandboxWorkspace({}, pass_env=["AGENTKIT_AUTOMATED"])
    env = _sandbox_env(cfg, ws, "/usr/bin:/bin")
    assert env["AGENTKIT_AUTOMATED"] == "1"

    options = _bwrap_options(ws, tmp_path, (), env)
    pairs = [
        (options[i + 1], options[i + 2])
        for i in range(len(options) - 2)
        if options[i] == "--setenv"
    ]
    assert ("AGENTKIT_AUTOMATED", "1") in pairs


@pytest.mark.usefixtures("require_bwrap")
@pytest.mark.parametrize("runner", _RUNNERS)
def test_sandbox_run_end_to_end_stamps_automated_env(
    runner: _Runner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)
    script = fake_cli(
        tmp_path / "tool" / "bin" / runner,
        env_fields={"automated": "AGENTKIT_AUTOMATED"},
    )
    cfg = LaunchConfig(
        runner=runner,
        model="m",
        binary_path=script,
        timeout_seconds=30,
        extra_env={"AGENTKIT_AUTOMATED": "0"},
    )
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    rec = run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    assert json.loads(rec.reply or "")["automated"] == "1"
