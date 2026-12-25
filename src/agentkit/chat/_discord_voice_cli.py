"""`agentkit chat discord-voice` config loading and CLI runner."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.chat._app import open_t3_stack
from agentkit.chat._app_config import (
    load_object,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._discord_settings import (
    ENV_DISCORD_TOKEN,
    ENV_T3_TOKEN,
    check_snowflakes,
)
from agentkit.chat._prompts import discord_voice_system_prompt, t3_reply_hint
from agentkit.chat.discord_voice import ENV_DISCORD_VOICE_CONFIG, DiscordVoiceAdapter
from agentkit.chat.t3code import T3Runtime

_PROG = "agentkit chat discord-voice"
_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "guild_ids",
        "allowed_user_ids",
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
        t3code=parse_t3code(data.get("t3code"), attach_only=False),
    )


def _fail(message: object) -> int:
    print(f"{_PROG}: {message}", file=sys.stderr)
    return 2


def run(argv: Sequence[str] | None = None) -> int:
    """Run the bridge connecting Discord voice channels to T3 Code."""
    parser = argparse.ArgumentParser(
        prog=_PROG, description="Run the Discord voice channel to T3 Code bridge."
    )
    parser.add_argument(
        "--config",
        help=f"Path to the JSON config file (defaults to {ENV_DISCORD_VOICE_CONFIG}).",
    )
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_DISCORD_VOICE_CONFIG, "")
    token = os.environ.get(ENV_DISCORD_TOKEN, "")
    if not config_path:
        return _fail(f"pass --config or set {ENV_DISCORD_VOICE_CONFIG}")
    if not token:
        return _fail(f"{ENV_DISCORD_TOKEN} must be set")
    try:
        importlib.import_module("agentkit.chat._discord_voice_audio")
    except ImportError as exc:
        return _fail(f"install the 'discord-voice' extra ({exc})")
    try:
        config = load_config(config_path)
        prompt = discord_voice_system_prompt(config.socket_path)
        t3_kwargs: dict[str, Any] = {
            "runtime_mode": "approval-required",
            **config.t3code,
        }
        runtime = T3Runtime(
            **t3_kwargs,
            token=os.environ.get(ENV_T3_TOKEN, ""),
            system_prompt=prompt,
            reply_hint=t3_reply_hint(config.socket_path),
        )
        adapter = DiscordVoiceAdapter(
            token=token,
            guild_ids=config.guild_ids,
            allowed_user_ids=config.allowed_user_ids,
            project=config.project,
        )
    except (OSError, TypeError, ValueError) as exc:
        return _fail(exc)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    with open_t3_stack(
        data_dir=config.data_dir,
        adapter=adapter,
        runtime=runtime,
        socket_path=config.socket_path,
        system_prompt=prompt,
        validate_bind_session=runtime.validate_session,
    ) as t3:
        adapter.bind(t3.router)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                adapter.run()
        except RuntimeError as exc:
            return _fail(exc)
    return 0
