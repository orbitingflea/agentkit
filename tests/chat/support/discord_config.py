"""Discord config dictionaries and files for tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from support.cli import bridge_config, write_config

__all__ = ["discord_config", "write_config"]


def discord_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    return (
        bridge_config(
            tmp_path,
            socket_name="b.sock",
            t3code_overrides={"project_id": "p", "model": "m"},
        )
        | {"guild_ids": [1]}
        | overrides
    )
