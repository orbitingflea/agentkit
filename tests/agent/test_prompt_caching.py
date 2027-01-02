from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from fakes import (
    RUNNER_NAMES,
    RunnerName,
    bwrap_setenv_map,
    run_host_env_probe,
    run_sandbox_env_probe,
)

from agentkit.agent import ConfigError, LaunchConfig, SandboxWorkspace, run
from agentkit.agent._host import _host_env
from agentkit.agent._sandbox import _bwrap_options, _sandbox_env


@pytest.mark.parametrize("runner", RUNNER_NAMES)
def test_host_env_prompt_caching_across_providers(
    runner: RunnerName, monkeypatch: pytest.MonkeyPatch
) -> None:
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


@pytest.mark.parametrize("runner", RUNNER_NAMES)
def test_sandbox_env_prompt_caching_across_providers(
    runner: RunnerName, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_PROMPT_CACHING", "0")
    ws = SandboxWorkspace({}, pass_env=["DISABLE_PROMPT_CACHING"])

    disabled_cfg = LaunchConfig(runner=runner, model="m", prompt_caching=False)
    env = _sandbox_env(disabled_cfg, ws, "/usr/bin:/bin")
    pairs = bwrap_setenv_map(_bwrap_options(ws, tmp_path, (), env))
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


@pytest.mark.parametrize("runner", RUNNER_NAMES)
def test_host_run_and_session_propagate_prompt_caching_env(
    runner: RunnerName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("DISABLE_PROMPT_CACHING", raising=False)
    one_shot, t1, t2, _sess, ws, script = run_host_env_probe(
        runner,
        tmp_path,
        fake_cli,
        env_fields={"disable_cache": "DISABLE_PROMPT_CACHING"},
        prompt_caching=False,
    )
    expected = "1" if runner == "claude" else None
    assert one_shot["disable_cache"] == expected
    assert t1["disable_cache"] == expected
    assert t2["disable_cache"] == expected

    cfg_on = LaunchConfig(
        runner=runner, model="m", binary_path=script, prompt_caching=True
    )
    on_rec = run("hi", config=cfg_on, workspace=ws, ledger_path=None).record
    assert on_rec.ok, on_rec.error_message
    assert json.loads(on_rec.reply or "")["disable_cache"] is None


@pytest.mark.usefixtures("require_bwrap")
@pytest.mark.parametrize("runner", RUNNER_NAMES)
def test_sandbox_run_propagates_prompt_caching_env(
    runner: RunnerName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.delenv("DISABLE_PROMPT_CACHING", raising=False)
    reply = run_sandbox_env_probe(
        runner,
        tmp_path,
        fake_cli,
        env_fields={"disable_cache": "DISABLE_PROMPT_CACHING"},
        prompt_caching=False,
    )
    expected = "1" if runner == "claude" else None
    assert reply["disable_cache"] == expected


_CACHE_VARS = (
    "DISABLE_PROMPT_CACHING",
    "FORCE_PROMPT_CACHING_5M",
    "ENABLE_PROMPT_CACHING_1H",
)


@pytest.mark.parametrize("runner", RUNNER_NAMES)
@pytest.mark.parametrize("inherited", [(), _CACHE_VARS])
@pytest.mark.parametrize(
    ("prompt_caching", "chosen"),
    [
        (False, "DISABLE_PROMPT_CACHING"),
        ("5m", "FORCE_PROMPT_CACHING_5M"),
        ("1h", "ENABLE_PROMPT_CACHING_1H"),
        (True, None),
    ],
)
def test_prompt_caching_choice_replaces_inherited_claude_settings(
    runner: RunnerName,
    inherited: tuple[str, ...],
    prompt_caching: bool | Literal["5m", "1h"],
    chosen: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in _CACHE_VARS:
        monkeypatch.delenv(name, raising=False)
    for name in inherited:
        monkeypatch.setenv(name, "1")
    config = LaunchConfig(runner=runner, model="m", prompt_caching=prompt_caching)
    workspace = SandboxWorkspace({}, pass_env=_CACHE_VARS)
    expected = {chosen} if runner == "claude" and chosen else set(inherited)
    for env in (_host_env(config), _sandbox_env(config, workspace, "/usr/bin:/bin")):
        assert {name for name in _CACHE_VARS if env.get(name) == "1"} == expected


@pytest.mark.parametrize("value", ["2h", "", 0, 1, None])
def test_launch_config_rejects_an_unknown_prompt_caching_value(value: Any) -> None:
    with pytest.raises(ConfigError, match="prompt_caching"):
        LaunchConfig(runner="claude", model="m", prompt_caching=value)
