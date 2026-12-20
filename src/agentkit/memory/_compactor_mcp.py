"""Compactor stdio MCP tool declarations backed by `agentkit._mcp`."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

from agentkit._mcp import McpToolReply, McpToolSpec, serve_stdio_mcp
from agentkit.memory import AgentKitMemoryError
from agentkit.memory._compactor_tool_state import CompactorToolContext
from agentkit.memory._compactor_tools import CompactorToolSession
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._types import OrganizerMcpServer

SERVER_NAME = "agentkit-memory-compactor"
COMPACTOR_MCP_SERVER_NAME = "memory"
_Json = dict[str, Any]
_Handler = Callable[[CompactorToolSession, _Json], McpToolReply]


def _schema(properties: _Json, *, required: tuple[str, ...] = ()) -> _Json:
    out: _Json = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        out["required"] = list(required)
    return out


_TOOL_ENTRIES: tuple[tuple[McpToolSpec, _Handler], ...] = (
    (
        McpToolSpec(
            "list_channels",
            "List channels in the active pool with member counts, checked dates, small_streak, labels, buffer count, and open conflict count.",
            _schema({}),
        ),
        CompactorToolSession.list_channels,
    ),
    (
        McpToolSpec(
            "read_channel",
            "Read items, maintenance signals, and open conflicts for a channel slug (or '__buffer__' for unfiled L0 buffer items).",
            _schema(
                {
                    "slug": {
                        "type": "string",
                        "description": "Channel slug or '__buffer__'.",
                    },
                    "cursor_item_id": {
                        "type": "string",
                        "description": "Optional cursor item ID to read subsequent items.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Maximum items to return (default 40).",
                    },
                },
                required=("slug",),
            ),
        ),
        CompactorToolSession.read_channel,
    ),
    (
        McpToolSpec(
            "read_item",
            "Read one memory item card by ID (full body, sources, channels, conflicts, or redirect). Local pool may read synced items read-only.",
            _schema(
                {
                    "id": {
                        "type": "string",
                        "description": "Memory item ID (s-* or l-*).",
                    }
                },
                required=("id",),
            ),
        ),
        CompactorToolSession.read_item,
    ),
    (
        McpToolSpec(
            "verify_source",
            "Resolve and digest-verify anchored primary sources for item IDs, issuing unforgeable receipts required by the H7 conflict gate.",
            _schema(
                {
                    "ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 30,
                        "description": "Item IDs whose primary sources should be verified.",
                    }
                },
                required=("ids",),
            ),
        ),
        CompactorToolSession.verify_source,
    ),
    (
        McpToolSpec(
            "apply_operations",
            "Compile and commit Compactor operations transactionally through H1-H7, CAS, and WAL publish().",
            _schema(
                {
                    "operations": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of Compactor operation objects (file, update_item, merge, split_item, delete_item, create_channel, update_channel, delete_channel, record_conflict, resolve_conflict).",
                    },
                    "resolved_pairs": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "description": "Optional [id_a, id_b] conflict pairs resolved by this commit.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional brief note summarizing what changed.",
                    },
                },
                required=("operations",),
            ),
        ),
        CompactorToolSession.apply_operations,
    ),
)
COMPACTOR_TOOL_SPECS: tuple[McpToolSpec, ...] = tuple(spec for spec, _ in _TOOL_ENTRIES)
COMPACTOR_TOOL_NAMES: tuple[str, ...] = tuple(
    spec.name for spec in COMPACTOR_TOOL_SPECS
)
_HANDLERS: dict[str, _Handler] = {spec.name: handler for spec, handler in _TOOL_ENTRIES}


def serve_compactor_mcp(
    tools: CompactorToolSession,
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
) -> None:
    """Serve pool-isolated Compactor tools over stdio JSON-RPC 2.0."""

    def _call(name: str, arguments: _Json) -> McpToolReply:
        try:
            return _HANDLERS[name](tools, arguments)
        except (AgentKitMemoryError, OSError) as exc:
            return McpToolReply(text=_scrub_secret_text(str(exc)), is_error=True)

    serve_stdio_mcp(
        server_name=SERVER_NAME,
        tools=COMPACTOR_TOOL_SPECS,
        call_tool=_call,
        stdin=stdin,
        stdout=stdout,
    )


def compactor_mcp_server(context_path: Path) -> OrganizerMcpServer:
    """Build the stdio MCP server config for one Compactor context file."""
    return OrganizerMcpServer(
        name=COMPACTOR_MCP_SERVER_NAME,
        command=(
            sys.executable,
            "-m",
            "agentkit.memory._compactor_mcp",
            str(context_path),
        ),
        tool_names=COMPACTOR_TOOL_NAMES,
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(
            "usage: -m agentkit.memory._compactor_mcp <context.json>", file=sys.stderr
        )
        return 2
    ctx = CompactorToolContext.load(Path(args[0]))
    serve_compactor_mcp(CompactorToolSession(ctx))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
