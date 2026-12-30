"""Tests for reading MCP tool results from the event streams of the built-in CLIs."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fakes import claude_tool_call

from agentkit.agent import completed_mcp_tools

_TOOLS = ("review/read_file", "review/git_diff")


def _codex(status: str) -> str:
    item = {"type": "mcp_tool_call", "server": "review", "tool": "read_file"}
    return json.dumps({"type": "item.completed", "item": {**item, "status": status}})


def _agy(state: str) -> str:
    step = {"step_type": "tool", "tool_name": "mcp_review_read_file", "state": state}
    return json.dumps({"event": "step_update", "step_update": step})


@pytest.mark.parametrize(
    ("failed", "completed"),
    [
        (claude_tool_call("read_file", is_error=True), claude_tool_call("read_file")),
        (_codex("failed"), _codex("completed")),
        (_agy("ERROR"), _agy("DONE")),
    ],
    ids=["claude", "codex", "agy"],
)
def test_only_calls_without_an_error_count(failed: str, completed: str) -> None:
    assert completed_mcp_tools(failed.encode(), _TOOLS) == frozenset()
    both = f"{failed}\n{completed}\n".encode()
    assert completed_mcp_tools(both, _TOOLS) == {"review/read_file"}
    assert completed_mcp_tools(both, ("other/read_file",)) == frozenset()


@pytest.mark.parametrize(
    "line",
    ["", "not json", "{broken", '{"type":"user","message":"text"}', _agy("ACTIVE")],
)
def test_other_output_is_not_a_call(line: str) -> None:
    assert completed_mcp_tools(line.encode(), _TOOLS) == frozenset()


def test_reply_text_that_looks_like_an_event_is_not_a_call() -> None:
    reply: dict[str, Any] = {"type": "result", "result": _codex("completed")}
    assert completed_mcp_tools(json.dumps(reply).encode(), _TOOLS) == frozenset()
