"""Shared stdlib-only stdio JSON-RPC 2.0 MCP tool server."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, BinaryIO

from agentkit import __version__

PROTOCOL_VERSIONS: tuple[str, ...] = ("2024-11-05", "2025-03-26", "2025-06-18")
_BATCH_VERSIONS: frozenset[str] = frozenset({"2024-11-05", "2025-03-26"})

_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602

_Json = dict[str, Any]


@dataclass(frozen=True, slots=True)
class McpToolSpec:
    """Declarative MCP tool name, description, and JSON Schema."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class McpToolReply:
    """Text response returned by one MCP tool invocation."""

    text: str
    is_error: bool = False


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Session:
    def __init__(
        self,
        server_name: str,
        tools: Sequence[McpToolSpec],
        call_tool: Callable[[str, _Json], McpToolReply],
    ) -> None:
        self.server_name = server_name
        self.tools = tuple(tools)
        self.tool_names = frozenset(t.name for t in self.tools)
        self.call_tool = call_tool
        self.initialized_version: str | None = None


def _dispatch(
    session: _Session,
    method: str,
    message: _Json,
    *,
    in_batch: bool,
) -> _Json:
    if method not in ("initialize", "ping", "tools/list", "tools/call"):
        raise _RpcError(_METHOD_NOT_FOUND, "Method not found")
    if method == "initialize" and (in_batch or session.initialized_version is not None):
        raise _RpcError(
            _INVALID_REQUEST, "initialize must be a single standalone request"
        )
    params = (
        message.get("params") if method == "tools/call" else message.get("params", {})
    )
    if not isinstance(params, dict):
        raise _RpcError(_INVALID_PARAMS, "params must be an object")
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[-1]
        session.initialized_version = version
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": session.server_name, "version": __version__},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": dict(t.input_schema),
                }
                for t in session.tools
            ]
        }
    name = params.get("name")
    if not isinstance(name, str) or name not in session.tool_names:
        raise _RpcError(_INVALID_PARAMS, f"unknown tool: {name!r}")
    arguments = params.get("arguments", {})
    if not isinstance(arguments, dict):
        raise _RpcError(_INVALID_PARAMS, "arguments must be an object")
    reply = session.call_tool(name, arguments)
    return {
        "content": [{"type": "text", "text": reply.text}],
        "isError": reply.is_error,
    }


def _valid_id(value: Any) -> bool:
    return isinstance(value, str | int) and not isinstance(value, bool)


def _reject_constant(token: str) -> Any:
    raise ValueError(f"invalid JSON constant: {token}")


def _error(req_id: Any, code: int, message: str) -> _Json:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _handle(session: _Session, message: Any, *, in_batch: bool = False) -> _Json | None:
    if not isinstance(message, dict):
        return _error(None, _INVALID_REQUEST, "Invalid Request")
    has_id = "id" in message
    req_id = message["id"] if has_id and _valid_id(message["id"]) else None
    method = message.get("method")
    if (
        message.get("jsonrpc") != "2.0"
        or not isinstance(method, str)
        or (has_id and not _valid_id(message["id"]))
    ):
        return _error(req_id, _INVALID_REQUEST, "Invalid Request")
    if not has_id:
        return None
    try:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": _dispatch(session, method, message, in_batch=in_batch),
        }
    except _RpcError as exc:
        return _error(req_id, exc.code, str(exc))


def _handle_line(session: _Session, line: bytes) -> Any:
    try:
        payload = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return _error(None, _PARSE_ERROR, "Parse error")
    if not isinstance(payload, list):
        return _handle(session, payload, in_batch=False)
    if session.initialized_version not in _BATCH_VERSIONS or not payload:
        return _error(None, _INVALID_REQUEST, "Invalid Request")
    replies = [
        reply
        for item in payload
        if (reply := _handle(session, item, in_batch=True)) is not None
    ]
    return replies or None


def _encode(reply: Any) -> bytes:
    try:
        return json.dumps(reply, ensure_ascii=False).encode("utf-8") + b"\n"
    except UnicodeEncodeError:
        return json.dumps(reply).encode("ascii") + b"\n"


def serve_stdio_mcp(
    *,
    server_name: str,
    tools: Sequence[McpToolSpec],
    call_tool: Callable[[str, _Json], McpToolReply],
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
) -> None:
    """Serve MCP tools over newline-delimited JSON-RPC 2.0 stdio."""
    reader = sys.stdin.buffer if stdin is None else stdin
    writer = sys.stdout.buffer if stdout is None else stdout
    session = _Session(server_name, tools, call_tool)
    while line := reader.readline():
        if not line.strip():
            continue
        reply = _handle_line(session, line)
        if reply is not None:
            writer.write(_encode(reply))
            writer.flush()


__all__ = [
    "PROTOCOL_VERSIONS",
    "McpToolReply",
    "McpToolSpec",
    "serve_stdio_mcp",
]
