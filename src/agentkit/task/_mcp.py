"""Task state stdio MCP tool definitions backed by `agentkit._mcp`."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

from agentkit._mcp import McpToolReply, McpToolSpec, serve_stdio_mcp
from agentkit.task._store import TaskStore
from agentkit.task._types import STATES, AgentKitTaskError, ValidationError

SERVER_NAME = "agentkit-task-state"

_Json = dict[str, Any]
_Handler = Callable[[Path, _Json], Any]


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
_SCHEMA_TYPES: dict[str, tuple[type, str]] = {
    "boolean": (bool, "a boolean"),
    "integer": (int, "an integer"),
    "string": (str, "a string"),
}


def _check_args(arguments: _Json, schema: Mapping[str, Any]) -> None:
    props: Mapping[str, Any] = schema["properties"]
    unknown = sorted(set(arguments) - set(props))
    if unknown:
        raise ValidationError(f"unsupported argument(s): {', '.join(unknown)}")
    for key in schema.get("required", ()):
        if key not in arguments:
            raise ValidationError(f"missing required argument: {key}")
    for key, value in arguments.items():
        expected_type, label = _SCHEMA_TYPES[props[key]["type"]]
        if (expected_type is int and isinstance(value, bool)) or not isinstance(
            value, expected_type
        ):
            raise ValidationError(f"argument {key} must be {label}")


def _list_tasks(root: Path, arguments: _Json) -> Any:
    tasks = TaskStore(root).list(**arguments)
    return [{k: v for k, v in task.to_dict().items() if k != "body"} for task in tasks]


def _show_task(root: Path, arguments: _Json) -> Any:
    return TaskStore(root).get(arguments["task_id"]).to_dict()


def _update_task_state(root: Path, arguments: _Json) -> Any:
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
    return (
        TaskStore(root)
        .update(
            arguments["task_id"],
            expected_revision=arguments["expected_revision"],
            **kwargs,
        )
        .to_dict()
    )


_TOOL_ENTRIES: tuple[tuple[McpToolSpec, _Handler], ...] = (
    (
        McpToolSpec(
            "list_tasks",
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
        ),
        _list_tasks,
    ),
    (
        McpToolSpec(
            "show_task",
            "Show one task by ID.",
            _schema({"task_id": _TASK_ID}, required=("task_id",)),
        ),
        _show_task,
    ),
    (
        McpToolSpec(
            "update_task_state",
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
        ),
        _update_task_state,
    ),
)
_TOOL_SPECS: tuple[McpToolSpec, ...] = tuple(spec for spec, _ in _TOOL_ENTRIES)
_HANDLERS: dict[str, tuple[McpToolSpec, _Handler]] = {
    spec.name: (spec, handler) for spec, handler in _TOOL_ENTRIES
}


def serve_state_mcp(
    root: Path, *, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None
) -> None:
    """Serve task state tools over stdio JSON-RPC 2.0."""

    def _call(name: str, arguments: _Json) -> McpToolReply:
        try:
            spec, handler = _HANDLERS[name]
            _check_args(arguments, spec.input_schema)
            payload = handler(root, arguments)
        except (AgentKitTaskError, OSError) as exc:
            return McpToolReply(text=str(exc), is_error=True)
        return McpToolReply(
            text=json.dumps(payload, ensure_ascii=False), is_error=False
        )

    serve_stdio_mcp(
        server_name=SERVER_NAME,
        tools=_TOOL_SPECS,
        call_tool=_call,
        stdin=stdin,
        stdout=stdout,
    )
