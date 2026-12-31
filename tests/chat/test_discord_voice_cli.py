"""Tests for `agentkit chat discord-voice` config loading and CLI wiring."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from support.cli import stop_at_voice, write_config
from support.t3_server import FakeT3

from agentkit.chat import _discord_voice_cli
from agentkit.chat._app import ENV_T3_TOKEN
from agentkit.chat._discord_settings import ENV_DISCORD_TOKEN
from agentkit.chat._discord_voice_cli import load_config
from agentkit.chat._prompts import discord_voice_call_prompt
from agentkit.chat.discord_voice import (
    ENV_DISCORD_VOICE_CONFIG,
    DiscordVoiceAdapter,
    cli_entrypoint,
)

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "discord-voice.json"


@pytest.fixture
def config(tmp_path: Path) -> Iterator[dict[str, Any]]:
    # Short path under TMPDIR keeps AF_UNIX socket paths below the OS limit.
    sock_dir = Path(tempfile.mkdtemp(prefix="acdv-"))
    yield {
        **json.loads(_EXAMPLE.read_text()),
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(sock_dir / "bridge.sock"),
    }
    shutil.rmtree(sock_dir, ignore_errors=True)


def _write(tmp_path: Path, config: dict[str, Any]) -> str:
    return str(write_config(tmp_path, config))


def test_example_config_loads() -> None:
    config = load_config(_EXAMPLE)
    assert config.project == "discord-voice"
    assert config.allowed_user_ids is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"respond": "all"}, "unknown keys: respond"),
        ({"guild_ids": []}, "guild_ids"),
        ({"allowed_user_ids": []}, "allowed_user_ids"),
        ({"project": ""}, "project"),
        ({"t3code": []}, "t3code"),
        ({"use_t3_turn_endpoint": 1}, "use_t3_turn_endpoint"),
        ({"voice": {"pause_check_s": 9}}, "pause_check_s must not exceed"),
        ({"voice": {"sample_rate": 48000}}, "voice sample_rate must be 16000"),
    ],
)
def test_cli_reports_config_errors(
    tmp_path: Path,
    config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    message: str,
) -> None:
    monkeypatch.setenv(ENV_DISCORD_TOKEN, "secret-token")
    assert cli_entrypoint(["--config", _write(tmp_path, config | change)]) == 2
    err = capsys.readouterr().err
    assert message in err and "secret-token" not in err


def test_cli_reports_missing_config_token_and_extra(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(ENV_DISCORD_VOICE_CONFIG, raising=False)
    monkeypatch.delenv(ENV_DISCORD_TOKEN, raising=False)
    assert cli_entrypoint([]) == 2
    assert ENV_DISCORD_VOICE_CONFIG in capsys.readouterr().err
    assert cli_entrypoint(["--config", "x"]) == 2
    assert ENV_DISCORD_TOKEN in capsys.readouterr().err
    monkeypatch.setenv(ENV_DISCORD_TOKEN, "token")
    monkeypatch.setitem(sys.modules, "agentkit.chat._discord_voice_audio", None)
    assert cli_entrypoint(["--config", "x"]) == 2
    assert "'discord-voice' extra" in capsys.readouterr().err


def test_cli_runs_the_adapter_bound_to_the_router(
    tmp_path: Path, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setenv(ENV_DISCORD_TOKEN, "token")
    monkeypatch.setenv(ENV_T3_TOKEN, "t3-token")
    monkeypatch.setattr(DiscordVoiceAdapter, "bind", lambda *_: calls.append("bind"))
    monkeypatch.setattr(DiscordVoiceAdapter, "run", lambda *_: calls.append("run"))
    with closing(FakeT3()) as t3:
        config["t3code"]["base_url"] = t3.base_url
        assert cli_entrypoint(["--config", _write(tmp_path, config)]) == 0
    assert calls == ["bind", "run"]


def test_voice_settings_reach_the_adapter(
    tmp_path: Path, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    options: list[dict[str, Any]] = []

    def stop_before_serving(**given: Any) -> None:
        options.append(given)
        raise ValueError("stop here")

    monkeypatch.setattr(_discord_voice_cli, "DiscordVoiceAdapter", stop_before_serving)
    monkeypatch.setenv(ENV_DISCORD_TOKEN, "token")
    config["voice"] = {"silence_commit_s": 2}
    with closing(FakeT3()) as t3:
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)
        for enabled, base_url in (
            (True, t3.base_url),
            (True, "http://127.0.0.1:1"),
            (False, t3.base_url),
        ):
            config["use_t3_turn_endpoint"] = enabled
            config["t3code"]["base_url"] = base_url
            assert cli_entrypoint(["--config", _write(tmp_path, config)]) == 2
        assert t3.turn_endpoint_prepares == 1
    detectors = [given["turn_endpoint_fn"] for given in options]
    assert callable(detectors[0]) and detectors[1:] == [None, None]
    assert options[0]["voice_config"].silence_commit_s == 2.0


def test_the_bridge_tells_the_agents_how_to_speak(
    tmp_path: Path, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = stop_at_voice(monkeypatch)
    monkeypatch.setenv(ENV_DISCORD_TOKEN, "token")
    with closing(FakeT3()) as t3:
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)
        config["t3code"]["base_url"] = t3.base_url
        with pytest.raises(ValueError, match="stop here"):
            cli_entrypoint(["--config", _write(tmp_path, config)])
    assert prompts == [discord_voice_call_prompt(config["socket_path"])]
    assert "--file" in prompts[0] and "${" not in prompts[0]
