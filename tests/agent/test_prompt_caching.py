from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest

from agentkit.agent import (
    ConfigError,
    HostWorkspace,
    LaunchConfig,
    SandboxWorkspace,
    Session,
    run,
)
from agentkit.agent._host import _host_env
from agentkit.agent._sandbox import _bwrap_options, _sandbox_env

_Runner = Literal["claude", "codex", "agy"]
_RUNNERS: tuple[_Runner, ...] = ("claude", "codex", "agy")


def test_launch_config_prompt_caching_default_and_validation() -> None:
    assert LaunchConfig(runner="claude", model="m").prompt_caching is True
    assert (
        LaunchConfig(runner="claude", model="m", prompt_caching=False).prompt_caching
        is False
    )
    for bad in (0, 1, "false", None):
        bad_val: Any = bad
        with pytest.raises(ConfigError, match="prompt_caching"):
            LaunchConfig(runner="claude", model="m", prompt_caching=bad_val)


@pytest.mark.parametrize("runner", _RUNNERS)
def test_host_env_prompt_caching_across_providers(
    runner: _Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DISABLE_PROMPT_CACHING", raising=False)

    enabled = _host_env(LaunchConfig(runner=runner, model="m", prompt_caching=True))
    assert "DISABLE_PROMPT_CACHING" not in enabled

    disabled = _host_env(LaunchConfig(runner=runner, model="m", prompt_caching=False))
    if runner == "claude":
        assert disabled["DISABLE_PROMPT_CACHING"] == "1"
    else:
        assert "DISABLE_PROMPT_CACHING" not in disabled

    monkeypatch.setenv("DISABLE_PROMPT_CACHING", "0")
    disabled_over_outer = _host_env(
        LaunchConfig(runner=runner, model="m", prompt_caching=False)
    )
    if runner == "claude":
        assert disabled_over_outer["DISABLE_PROMPT_CACHING"] == "1"
    else:
        assert disabled_over_outer["DISABLE_PROMPT_CACHING"] == "0"

    explicit_override = _host_env(
        LaunchConfig(
            runner=runner,
            model="m",
            prompt_caching=False,
            extra_env={"DISABLE_PROMPT_CACHING": "0"},
        )
    )
    assert explicit_override["DISABLE_PROMPT_CACHING"] == "0"


def test_host_env_alternate_provider_agy_does_not_leak_claude_cache_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DISABLE_PROMPT_CACHING", raising=False)
    cfg = LaunchConfig(runner="claude", model="claude-opus-5-5", prompt_caching=False)
    routed_env = _host_env(cfg, runner="agy")
    assert "DISABLE_PROMPT_CACHING" not in routed_env


@pytest.mark.parametrize("runner", _RUNNERS)
def test_sandbox_env_prompt_caching_across_providers(
    runner: _Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_PROMPT_CACHING", "0")
    ws = SandboxWorkspace({}, pass_env=["DISABLE_PROMPT_CACHING"])

    disabled_cfg = LaunchConfig(runner=runner, model="m", prompt_caching=False)
    env = _sandbox_env(disabled_cfg, ws, "/usr/bin:/bin")
    options = _bwrap_options(ws, tmp_path, (), env)
    pairs = {
        options[i + 1]: options[i + 2]
        for i in range(len(options) - 2)
        if options[i] == "--setenv"
    }
    if runner == "claude":
        assert env["DISABLE_PROMPT_CACHING"] == "1"
        assert pairs["DISABLE_PROMPT_CACHING"] == "1"
    else:
        assert env["DISABLE_PROMPT_CACHING"] == "0"

    plain_ws = SandboxWorkspace({})
    plain_env = _sandbox_env(disabled_cfg, plain_ws, "/usr/bin:/bin")
    if runner == "claude":
        assert plain_env["DISABLE_PROMPT_CACHING"] == "1"
    else:
        assert "DISABLE_PROMPT_CACHING" not in plain_env

    routed_env = _sandbox_env(
        LaunchConfig(runner="claude", model="claude-opus-5-5", prompt_caching=False),
        plain_ws,
        "/usr/bin:/bin",
        runner="agy",
    )
    assert "DISABLE_PROMPT_CACHING" not in routed_env


@pytest.mark.parametrize("runner", _RUNNERS)
def test_host_run_and_session_propagate_prompt_caching_env(
    runner: _Runner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("DISABLE_PROMPT_CACHING", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    script = fake_cli(
        tmp_path / "bin" / runner,
        env_fields={"disable_cache": "DISABLE_PROMPT_CACHING"},
    )
    ws = HostWorkspace(work)

    cfg_off = LaunchConfig(
        runner=runner, model="m", binary_path=script, prompt_caching=False
    )
    one_shot = run("hi", config=cfg_off, workspace=ws, ledger_path=None).record
    assert one_shot.ok, one_shot.error_message
    expected = "1" if runner == "claude" else None
    assert json.loads(one_shot.reply or "")["disable_cache"] == expected

    sess = Session(cfg_off, ws, ledger_path=None)
    t1 = sess.turn("first").record
    assert t1.ok, t1.error_message
    assert json.loads(t1.reply or "")["disable_cache"] == expected
    t2 = sess.turn("second").record
    assert t2.ok, t2.error_message
    assert json.loads(t2.reply or "")["disable_cache"] == expected

    cfg_on = LaunchConfig(
        runner=runner, model="m", binary_path=script, prompt_caching=True
    )
    on_rec = run("hi", config=cfg_on, workspace=ws, ledger_path=None).record
    assert on_rec.ok, on_rec.error_message
    assert json.loads(on_rec.reply or "")["disable_cache"] is None


@pytest.mark.usefixtures("require_bwrap")
@pytest.mark.parametrize("runner", _RUNNERS)
def test_sandbox_run_propagates_prompt_caching_env(
    runner: _Runner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("DISABLE_PROMPT_CACHING", raising=False)
    script = fake_cli(
        tmp_path / "tool" / "bin" / runner,
        env_fields={"disable_cache": "DISABLE_PROMPT_CACHING"},
    )
    cfg = LaunchConfig(
        runner=runner,
        model="m",
        binary_path=script,
        timeout_seconds=30,
        prompt_caching=False,
    )
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    rec = run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    expected = "1" if runner == "claude" else None
    assert json.loads(rec.reply or "")["disable_cache"] == expected
