"""Read the module switches shared by commands, sync and helper workers."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MODULES = {
    "task": "Manage tasks.",
    "memory": "Store and retrieve project memory.",
    "doc": "Manage standalone documentation repositories.",
    "review": "Review changes.",
    "issue": "Track issues.",
    "chat": "Read and send messages.",
    "helper": "Run background helpers.",
    "store": "Store and retrieve artifacts.",
}

# The other modules, and "hooks", need POSIX.
WINDOWS_MODULES = frozenset({"issue", "review"})

BACKGROUND_COMMANDS = {
    "doc": frozenset({"patrol", "sync"}),
    "helper": frozenset({"sweep", "run"}),
    "memory": frozenset({"hook", "drain", "compact"}),
}


_GLOBAL_VALUE_FLAGS = {
    "doc": frozenset({"--config", "--state-dir"}),
}


def _subcommand(name: str, args: Sequence[str]) -> str | None:
    value_flags = _GLOBAL_VALUE_FLAGS.get(name, ())
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg in value_flags:
            idx += 2
            continue
        if any(arg.startswith(f"{flag}=") for flag in value_flags):
            idx += 1
            continue
        return arg
    return None


def is_background_command(name: str, args: Sequence[str]) -> bool:
    return (
        _subcommand(name, args) in BACKGROUND_COMMANDS.get(name, ())
        and "-h" not in args
        and "--help" not in args
    )


def enabled(home: Path) -> frozenset[str]:
    file = home / ".agentkit" / "config.json"
    try:
        config = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if file.is_symlink():
            raise ValueError(f"{file}: a link to nothing") from None
        return frozenset(MODULES)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{file}: {exc}") from exc
    switches = config.get("modules", {}) if isinstance(config, dict) else None
    if not isinstance(switches, dict):
        raise TypeError(f"{file}: expected an object with module switches")
    for name, value in switches.items():
        if name not in MODULES or not isinstance(value, bool):
            raise ValueError(f"{file}: invalid module switch {name!r}")
    return frozenset(name for name in MODULES if switches.get(name, True))


def helper_config(config: Mapping[str, Any], active: frozenset[str]) -> dict[str, Any]:
    disabled = MODULES.keys() - active
    entries = tuple(f"agentkit.{name}." for name in disabled)

    def keep_command(command: list[str]) -> bool:
        return not (
            len(command) >= 2
            and Path(command[0]).name == "agentkit"
            and command[1] in disabled
        )

    return {
        **config,
        "plugin": {
            name: row
            for name, row in config.get("plugin", {}).items()
            if not row.get("entry", "").startswith(entries)
        },
        "mcp": {
            name: row
            for name, row in config.get("mcp", {}).items()
            if keep_command(row.get("command", []))
        },
    }
