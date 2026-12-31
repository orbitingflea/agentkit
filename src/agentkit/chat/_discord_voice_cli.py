"""`agentkit chat discord-voice` config loading and CLI runner."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.chat._app import (
    CliError,
    chat_command,
    cli_errors,
    open_runtime,
    run_bridge,
)
from agentkit.chat._app_config import (
    load_object,
    parse_t3code,
    parse_voice,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._discord_settings import (
    ENV_DISCORD_TOKEN,
    check_snowflakes,
)
from agentkit.chat._prompts import (
    discord_voice_call_prompt,
    discord_voice_system_prompt,
)
from agentkit.chat._validate import opt_bool
from agentkit.chat._voice_connector import prepare_turn_endpoint
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat.discord_voice import ENV_DISCORD_VOICE_CONFIG, DiscordVoiceAdapter

_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "guild_ids",
        "allowed_user_ids",
        "use_t3_turn_endpoint",
        "voice",
        "t3code",
    }
)


@dataclass(frozen=True, slots=True)
class DiscordVoiceConfig:
    data_dir: str
    socket_path: str
    project: str
    guild_ids: frozenset[int]
    allowed_user_ids: frozenset[int] | None
    use_t3_turn_endpoint: bool
    voice: VoiceSegmenterConfig
    t3code: dict[str, Any]


def load_config(path: str | Path) -> DiscordVoiceConfig:
    """Load and validate an `agentkit chat discord-voice` JSON config file."""
    data = load_object(path)
    reject_unknown_keys(data, _CONFIG_KEYS, "config")
    allowed = data.get("allowed_user_ids")
    return DiscordVoiceConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        project=data.get("project", "discord-voice"),
        guild_ids=check_snowflakes(data.get("guild_ids"), "config.guild_ids"),
        allowed_user_ids=(
            None
            if allowed is None
            else check_snowflakes(allowed, "config.allowed_user_ids")
        ),
        use_t3_turn_endpoint=opt_bool(data, "use_t3_turn_endpoint"),
        voice=parse_voice(data.get("voice")),
        t3code=parse_t3code(data.get("t3code"), attach_only=False),
    )


@chat_command(
    "agentkit chat discord-voice",
    "Run the Discord voice channel to T3 Code bridge.",
    ENV_DISCORD_VOICE_CONFIG,
)
def run(config_path: str) -> None:
    """Run the bridge connecting Discord voice channels to T3 Code."""
    token = os.environ.get(ENV_DISCORD_TOKEN, "").strip()
    if not token:
        raise CliError(f"{ENV_DISCORD_TOKEN} must be set")
    try:
        importlib.import_module("agentkit.chat._discord_voice_audio")
    except ImportError as exc:
        raise CliError(f"install the 'discord-voice' extra ({exc})") from exc
    with cli_errors():
        config = load_config(config_path)
        prompt = discord_voice_system_prompt(config.socket_path)
        runtime = open_runtime(config, prompt)
        adapter = DiscordVoiceAdapter(
            token=token,
            guild_ids=config.guild_ids,
            allowed_user_ids=config.allowed_user_ids,
            project=config.project,
            voice_config=config.voice,
            turn_endpoint_fn=(
                prepare_turn_endpoint(runtime) if config.use_t3_turn_endpoint else None
            ),
        )
    run_bridge(
        config,
        adapter,
        runtime,
        prompt,
        voice_prompt=discord_voice_call_prompt(config.socket_path),
    )
