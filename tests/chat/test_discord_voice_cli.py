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
from support.t3_server import FakeT3

from agentkit.chat._discord_settings import ENV_DISCORD_TOKEN, ENV_T3_TOKEN
from agentkit.chat._discord_voice_cli import load_config
from agentkit.chat._prompts import discord_voice_system_prompt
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
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return str(path)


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


def test_prompt_does_not_offer_leaving_or_new_threads() -> None:
    prompt = discord_voice_system_prompt("/tmp/bridge.sock")
    assert "[voice]" in prompt
    assert "leave" not in prompt and "open-thread" not in prompt
