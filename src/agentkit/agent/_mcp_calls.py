# MCP tool calls in the event streams of the three built-in CLIs (claude, codex, agy).

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any


def _events(transcript: bytes) -> Iterator[Any]:
    for line in transcript.splitlines():
        try:
            yield json.loads(line)
        except (ValueError, RecursionError):
            continue


def _completed_calls(transcript: bytes) -> Iterator[tuple[str, str] | str]:
    calls: dict[str, str] = {}
    for event in _events(transcript):
        match event:
            case {
                "type": "assistant" | "user",
                "message": {"content": [*blocks]},
            }:
                for block in blocks:
                    match block:
                        case {"type": "tool_use", "id": str(call), "name": str(name)}:
                            calls[call] = name
                        case {"type": "tool_result", "is_error": True}:
                            pass
                        case {"type": "tool_result", "tool_use_id": str(call)}:
                            yield calls.get(call, "")
            case {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "status": "completed",
                    "server": str(server),
                    "tool": str(tool),
                },
            }:
                yield server, tool
            case {
                "step_update": {
                    "step_type": "tool",
                    "state": "DONE",
                    "tool_name": str(name),
                }
            }:
                yield name


def completed_mcp_tools(transcript: bytes, tools: Iterable[str]) -> frozenset[str]:
    """Return which of ``tools``, each ``server/tool``, ended a call without an error."""
    names: dict[tuple[str, str] | str, str] = {}
    for spec in tools:
        server, _, tool = spec.partition("/")
        names[server, tool] = spec
        names[f"mcp__{server}__{tool}"] = spec
        names[f"mcp_{server}_{tool}"] = spec
    return frozenset(
        names[call] for call in _completed_calls(transcript) if call in names
    )
