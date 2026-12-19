from __future__ import annotations

import importlib.metadata
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from agentkit.task._store import TaskStore
from agentkit.task._types import STATES, AgentKitTaskError, TaskEvent, ValidationError

PROTOCOL_VERSIONS: tuple[str, ...] = ("2024-11-05", "2025-03-26", "2025-06-18")
_BATCH_VERSIONS: frozenset[str] = frozenset({"2024-11-05", "2025-03-26"})
SERVER_NAME = "agentkit-task-state"


@dataclass
class _Session:
    initialized_version: str | None = None


_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602

_Json = dict[str, Any]
_Handler = Callable[[Path, _Json], Any]


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _server_version() -> str:
    try:
        return importlib.metadata.version("agentkit-task")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


def _string(description: str) -> _Json:
    return {"type": "string", "description": description}


def _state(description: str) -> _Json:
    return {"type": "string", "enum": list(STATES), "description": description}


def _schema(properties: _Json, *, required: tuple[str, ...] = ()) -> _Json:
    schema: _Json = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    schema["additionalProperties"] = False
    return schema


_TASK_ID = _string("Task ID (for example, t-1).")
_TYPE_NAMES: dict[type, str] = {bool: "boolean", int: "integer", str: "string"}


def _check_args(
    arguments: _Json, types: dict[str, type], *, required: tuple[str, ...] = ()
) -> None:
    unknown = sorted(set(arguments) - set(types))
    if unknown:
        raise ValidationError(f"unsupported argument(s): {', '.join(unknown)}")
    for key in required:
        if key not in arguments:
            raise ValidationError(f"missing required argument: {key}")
    for key, value in arguments.items():
        expected_type = types[key]
        if expected_type is int and isinstance(value, bool):
            raise ValidationError(f"argument {key} must be an integer")
        if not isinstance(value, expected_type):
            type_name = _TYPE_NAMES[expected_type]
            article = "an" if type_name[0] in "aeiou" else "a"
            raise ValidationError(f"argument {key} must be {article} {type_name}")


def _list_tasks(root: Path, arguments: _Json) -> Any:
    _check_args(
        arguments,
        {"include_done": bool, "state": str, "project": str, "thread_key": str},
    )
    tasks = TaskStore(root).list(**arguments)
    return [{k: v for k, v in task.to_dict().items() if k != "body"} for task in tasks]


def _show_task(root: Path, arguments: _Json) -> Any:
    _check_args(arguments, {"task_id": str}, required=("task_id",))
    return TaskStore(root).get(arguments["task_id"]).to_dict()


def _update_task_state(root: Path, arguments: _Json) -> Any:
    _check_args(
        arguments,
        {
            "task_id": str,
            "expected_revision": int,
            "state": str,
            "status": str,
            "clear_status": bool,
            "ask": str,
        },
        required=("task_id", "expected_revision"),
    )
    if arguments["expected_revision"] < 0:
        raise ValidationError("expected_revision must be a non-negative integer")
    kwargs: _Json = {
        k: arguments[k] for k in ("state", "status", "ask") if k in arguments
    }
    if arguments.get("clear_status", False):
        if "status" in arguments:
            raise ValidationError("clear_status cannot be combined with status")
        kwargs["status"] = None
    if not kwargs:
        raise ValidationError(
            "update_task_state requires state, status, clear_status, or ask"
        )
    events: list[TaskEvent] = []
    TaskStore(root, on_event=events.append).update(
        arguments["task_id"],
        expected_revision=arguments["expected_revision"],
        **kwargs,
    )
    return events[-1].to_dict()


_TOOLS: dict[str, tuple[str, _Json, _Handler]] = {
    "list_tasks": (
        (
            "List task summaries without body "
            "(hides done tasks by default; use show_task for body)."
        ),
        _schema(
            {
                "include_done": {
                    "type": "boolean",
                    "description": "Include done tasks.",
                },
                "state": _state("Filter by task state."),
                "project": _string("Filter by project label."),
                "thread_key": _string("Filter by thread key."),
            }
        ),
        _list_tasks,
    ),
    "show_task": (
        "Show one task by ID.",
        _schema({"task_id": _TASK_ID}, required=("task_id",)),
        _show_task,
    ),
    "update_task_state": (
        "Update only state, status (or clear_status), and ask on an existing task.",
        _schema(
            {
                "task_id": _TASK_ID,
                "expected_revision": {
                    "type": "integer",
                    "minimum": 0,
                    "description": (
                        "Require the task's current revision to match before updating."
                    ),
                },
                "state": _state("New task state."),
                "status": _string("Replacement one-line status."),
                "clear_status": {
                    "type": "boolean",
                    "description": "Clear status when true.",
                },
                "ask": _string("One-line ask (required when entering blocked)."),
            },
            required=("task_id", "expected_revision"),
        ),
        _update_task_state,
    ),
}


def _tool_result(text: str, *, is_error: bool) -> _Json:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _call_tool(root: Path, params: _Json) -> _Json:
    name = params.get("name")
    if not isinstance(name, str) or name not in _TOOLS:
        raise _RpcError(_INVALID_PARAMS, f"unknown tool: {name!r}")
    arguments = params.get("arguments", {})
    if not isinstance(arguments, dict):
        raise _RpcError(_INVALID_PARAMS, "arguments must be an object")
    try:
        payload = _TOOLS[name][2](root, arguments)
    except (AgentKitTaskError, OSError) as exc:
        return _tool_result(str(exc), is_error=True)
    return _tool_result(json.dumps(payload, ensure_ascii=False), is_error=False)


def _dispatch(
    root: Path,
    method: str,
    message: _Json,
    session: _Session,
    *,
    in_batch: bool,
) -> _Json:
    if method not in ("initialize", "ping", "tools/list", "tools/call"):
        raise _RpcError(_METHOD_NOT_FOUND, "Method not found")
    if method == "initialize" and (in_batch or session.initialized_version is not None):
        raise _RpcError(
            _INVALID_REQUEST, "initialize must be a single standalone request"
        )
    if method == "tools/call":
        params = message.get("params")
    else:
        params = message.get("params", {})
    if not isinstance(params, dict):
        raise _RpcError(_INVALID_PARAMS, "params must be an object")
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[-1]
        session.initialized_version = version
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": _server_version()},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        tools = [
            {"name": name, "description": desc, "inputSchema": schema}
            for name, (desc, schema, _) in _TOOLS.items()
        ]
        return {"tools": tools}
    return _call_tool(root, params)


def _valid_id(value: Any) -> bool:
    return isinstance(value, str | int) and not isinstance(value, bool)


def _reject_constant(token: str) -> Any:
    raise ValueError(f"invalid JSON constant: {token}")


def _error(req_id: Any, code: int, message: str) -> _Json:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _handle(
    root: Path, message: Any, session: _Session, *, in_batch: bool = False
) -> _Json | None:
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
            "result": _dispatch(root, method, message, session, in_batch=in_batch),
        }
    except _RpcError as exc:
        return _error(req_id, exc.code, str(exc))


def _handle_line(root: Path, line: bytes, session: _Session) -> Any:
    try:
        payload = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return _error(None, _PARSE_ERROR, "Parse error")
    if not isinstance(payload, list):
        return _handle(root, payload, session, in_batch=False)
    if session.initialized_version not in _BATCH_VERSIONS or not payload:
        return _error(None, _INVALID_REQUEST, "Invalid Request")
    replies = [
        reply
        for item in payload
        if (reply := _handle(root, item, session, in_batch=True)) is not None
    ]
    return replies or None


def _encode(reply: Any) -> bytes:
    try:
        return json.dumps(reply, ensure_ascii=False).encode("utf-8") + b"\n"
    except UnicodeEncodeError:
        return json.dumps(reply).encode("ascii") + b"\n"


def serve_state_mcp(
    root: Path, *, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None
) -> None:
    reader = sys.stdin.buffer if stdin is None else stdin
    writer = sys.stdout.buffer if stdout is None else stdout
    session = _Session()
    while line := reader.readline():
        if not line.strip():
            continue
        reply = _handle_line(root, line, session)
        if reply is not None:
            writer.write(_encode(reply))
            writer.flush()
