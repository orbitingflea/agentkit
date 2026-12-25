"""Discord config dictionaries and files for tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def discord_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    return {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "b.sock"),
        "guild_ids": [1],
        "t3code": {
            "base_url": "http://127.0.0.1:1",
            "project_id": "p",
            "provider": "codex",
            "model": "m",
        },
        **overrides,
    }


def write_config(tmp_path: Path, config: object) -> Path:
    path = tmp_path / "config.json"
    path.write_text(config if isinstance(config, str) else json.dumps(config))
    return path
