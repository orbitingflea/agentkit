"""Contract tests for T3 user-channel classification, proxy unwrapping, and bounded walks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3
from fakes import codex_item as _codex
from fakes import jsonl as _jsonl

import agentkit.agent
from agentkit.agent._proc import ProcOutcome


def test_t3_user_channel_classification_and_pinned_notices() -> None:
    rows = [
        {
            "role": "user",
            "content": (
                "Context handoff (merge_back / fork_delta_summary):\n"
                "Prior summary.\n\nUser message:\nReal user follow-up"
            ),
        },
        {
            "role": "user",
            "content": (
                "Context handoff (manual_context):\nPrior.\n\nUser message:\n"
                '[T3 Code: the agent in T3 thread "p" sent this.]\n\nDo step 2'
            ),
        },
        {"role": "user", "content": "[T3 Code: automated wake]"},
        {
            "role": "user",
            "content": (
                "[T3 Code: server]\n\n"
                "You have unread inbox message(s). Check and address them."
            ),
        },
        {
            "role": "user",
            "content": "Delegated task node:1 (Build) [completed]:\nVERDICT: PASS",
        },
        {
            "role": "user",
            "content": "Delegated task node:2 [failed]. Use task_status.",
        },
        {
            "role": "user",
            "content": "Delegated task node:3 [cancelled]: stopped",
        },
        {
            "role": "user",
            "content": "Delegated task node:4 [interrupted]: timeout",
        },
        {
            "role": "user",
            "content": "Delegated task node:5 reached a terminal state.",
        },
        {
            "role": "user",
            "content": "Delegated tasks t-1, t-2 reached terminal states. Use task_status.",
        },
        {
            "role": "user",
            "content": "Delegated task t-1 asked a question and is still working.",
        },
        {
            "role": "user",
            "content": "Delegated task t-1 is blocked on a question and cannot continue until it is answered.",
        },
        {
            "role": "user",
            "content": "[T3 Code: server]\n\nDelegated task t-9 [completed]: ok",
        },
        {"role": "user", "content": "Delegated task tests are failing."},
        {"role": "user", "content": "Literal tag </runtime_info>"},
    ]
    events = agentkit.agent.decode_transcript_bytes(_jsonl(rows))
    assert [e.text for e in events if e.kind == "user"] == [
        "Real user follow-up",
        "Delegated task tests are failing.",
        "Literal tag </runtime_info>",
    ]
    assert [e.text for e in events if e.kind == "agent_message"] == [
        '[T3 Code: the agent in T3 thread "p" sent this.]\n\nDo step 2'
    ]
    notices = [e for e in events if e.kind == "notice"]
    assert len(notices) == 9
    controls = [e for e in events if e.kind == "control"]
    assert len(controls) == 4


def test_proxy_tool_unwrapping_across_three_clis() -> None:
    rows = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "t3-code",
                        "ToolName": "delegate_task",
                        "Arguments": {"task": "Run tests", "mode": "wait"},
                    },
                },
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "t3-code",
                        "ToolName": "tool_call",
                        "Arguments": json.dumps(
                            {
                                "name": "t3_thread_read",
                                "arguments": {"threadId": "abc", "view": "messages"},
                            }
                        ),
                    },
                },
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "demo",
                        "ToolName": "ping",
                        "Arguments": {"x": 1},
                    },
                },
                {
                    "name": "mcp_t3-code_tool_call",
                    "args": {
                        "name": " pull_request_create ",
                        "arguments": {"title": "t"},
                    },
                },
                {
                    "name": "mcp_t3_code_tool_call",
                    "args": {"name": "tool_call", "arguments": {"name": "nested"}},
                },
                {
                    "name": "mcp_t3_code_tool_call",
                    "args": {"name": "tool_search", "arguments": {}},
                },
                {
                    "name": "mcp_t3_code_tool_call",
                    "args": {"name": "valid", "arguments": None},
                },
            ],
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "c1",
                        "name": "mcp__t3-code__tool_call",
                        "input": {"name": "t3_thread_list"},
                    }
                ],
            },
        },
        _codex(
            {
                "type": "function_call",
                "call_id": "x1",
                "name": "mcp__T3_CODE__tool_call",
                "arguments": json.dumps(
                    {"name": "t3_thread_send", "arguments": {"message": "hi"}}
                ),
            }
        ),
    ]
    calls = [
        e
        for e in agentkit.agent.decode_transcript_bytes(_jsonl(rows))
        if e.kind == "tool_call"
    ]
    assert [(c.tool_name, c.proxy_name, c.args) for c in calls] == [
        ("delegate_task", "call_mcp_tool", {"task": "Run tests", "mode": "wait"}),
        (
            "t3_thread_read",
            "call_mcp_tool/tool_call",
            {"threadId": "abc", "view": "messages"},
        ),
        ("demo/ping", "call_mcp_tool", {"x": 1}),
        ("pull_request_create", "mcp_t3-code_tool_call", {"title": "t"}),
        (
            "mcp_t3_code_tool_call",
            None,
            {"name": "tool_call", "arguments": {"name": "nested"}},
        ),
        ("mcp_t3_code_tool_call", None, {"name": "tool_search", "arguments": {}}),
        ("mcp_t3_code_tool_call", None, {"name": "valid", "arguments": None}),
        ("t3_thread_list", "mcp__t3-code__tool_call", {}),
        ("t3_thread_send", "mcp__T3_CODE__tool_call", {"message": "hi"}),
    ]


def test_fault_isolation_and_bounded_tail_walk() -> None:
    deep = ("[" * 5000) + ("]" * 5000)
    raw = (
        b"\xff\xfe\n"
        + deep.encode("ascii")
        + b"\n"
        + _jsonl(
            [
                ["not-a-dict"],
                {"type": ["user"], "message": {"content": "bad"}},
                {"role": {"k": "v"}, "content": "bad"},
                {"role": "user", "content": "line 6"},
                {"role": "user", "content": "line 7"},
            ],
            trailing_newline=True,
        )
        + b'{"role":"user","content":"incomplete"}'
    )
    events = agentkit.agent.decode_transcript_bytes(raw)
    assert [(e.line, e.text) for e in events] == [(6, "line 6"), (7, "line 7")]

    assert (
        agentkit.agent.decode_transcript_bytes(b'{"role":"user","content":"no nl"}')
        == ()
    )


@pytest.mark.parametrize("view", ["messages", "trace", "activity"])
def test_a_live_t3_thread_looks_like_its_saved_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, view: Any
) -> None:
    call = {"kind": "tool_call", "toolName": "Bash", "text": "raw", "output": "why"}
    items = [
        {"kind": "user", "text": "Fix it"},
        {"kind": "thinking", "text": "hm"},
        {**call, "status": "completed", "isError": False},
        {**call, "status": "failed", "isError": False},
        {"kind": "assistant", "text": "Done"},
        {"kind": "thinking", "text": "ok"},
    ]
    items = [{"position": at, **item} for at, item in enumerate(items)]
    data = json.dumps({"thread": {"threadId": "t"}, "items": items}).encode()
    serve_t3(monkeypatch, lambda cmd, **_: ProcOutcome(0, data, b"", False, False))

    read = agentkit.agent.read_session_view
    for limit in (1, 2, None):
        live = read(thread_id="t", base_dir=tmp_path, view=view, limit=limit)
        saved = agentkit.agent.decode_t3_session_view(data, view=view, limit=limit)
        assert live.events == saved.events
    calls = [event for event in live.events if event.kind == "tool_call"]
    expected = {"messages": [], "trace": [None, "why"], "activity": ["why", "why"]}
    assert [event.output for event in calls] == expected[view]
    assert [event.is_error for event in calls] == [False, True][: len(calls)]


def test_a_very_long_number_does_not_hide_the_session(tmp_path: Path) -> None:
    digits = "9" * 5000
    call = (
        f'{{"type":"tool_use","id":"x","name":"Bash","input":{{"n":{digits},"m":7}}}}'
    )
    path = tmp_path / "bbbb1111-1111-4111-8111-111111111111.jsonl"
    path.write_text(
        f'{{"type":"assistant","message":{{"role":"assistant","content":[{call}]}}}}\n'
    )
    (event,) = agentkit.agent.read_session_view(path=path).events
    assert event.args == {"n": digits, "m": 7}


def test_decode_render_codex_tools_agy_response_unhashable_and_budget_fallback() -> (
    None
):
    def _trace(data: bytes, *, max_chars: int = 6000) -> str:
        return agentkit.agent.render_session_view(
            agentkit.agent.decode_transcript_bytes(data),
            view="trace",
            max_chars=max_chars,
            user_max_chars=800,
            assistant_max_chars=400,
            preserve_last_user=True,
        )

    codex_tools = _jsonl(
        [
            _codex(
                {"type": "custom_tool_call", "name": "exec", "input": "ruff check src"}
            ),
            _codex(
                {
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"type": "search", "query": "pyrefly strict mode"},
                }
            ),
            _codex(
                {
                    "type": "local_shell_call",
                    "status": "completed",
                    "action": {
                        "type": "exec",
                        "command": ["bash", "-lc", "pytest -q"],
                        "working_directory": "/repo",
                    },
                }
            ),
            _codex(
                {
                    "type": "custom_tool_call_output",
                    "output": [{"type": "input_text", "text": "NORMAL CODEX"}],
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "output": "Script running "
                    + json.dumps(
                        {
                            "chunk_id": "c1",
                            "wall_time_seconds": 0.2,
                            "exit_code": 1,
                            "original_token_count": 12,
                            "output": "   ",
                        }
                    ),
                }
            ),
        ]
    )
    codex_lines = _trace(codex_tools).splitlines()
    assert codex_lines[:3] == [
        "Tool: exec(ruff check src)",
        "Tool: web_search_call(query=pyrefly strict mode)",
        "Tool: local_shell_call(command=bash -lc pytest -q, working_directory=/repo)",
    ]
    assert codex_lines[3].startswith('ToolError: {"chunk_id": "c1"')

    agy_resp = _jsonl(
        [
            {"type": "USER_INPUT", "content": "Open README"},
            {"type": "PLANNER_RESPONSE", "response": "Reading README now."},
        ]
    )
    assert _trace(agy_resp).splitlines() == [
        "User: Open README",
        "Assistant: Reading README now.",
    ]

    unhashable_and_empty_cmd = _jsonl(
        [
            {"type": ["user"], "message": {"content": "bad list type"}},
            {"type": {"nested": "obj"}, "role": ["assistant"], "content": "bad"},
            {"role": {"k": "v"}, "content": "bad role dict"},
            _codex({"type": ["function_call"]}),
            _codex({"type": {}, "role": []}),
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": "<command-name>  </command-name><command-args>skip</command-args>",
                },
            },
            {
                "role": "user",
                "content": (
                    "<t3_code_instructions>rules</t3_code_instructions>\n"
                    "<user_request>Case 1</user_request>"
                    "<runtime_info>meta</runtime_info><t3_chat_mode>default</t3_chat_mode>"
                ),
            },
            {"role": "user", "content": "<user_request>Unmatched</runtime_info>"},
            {"role": "user", "content": "Literal tag </runtime_info>"},
            {
                "role": "user",
                "content": '[T3 Code: the agent in T3 thread "p" sent this.]\n\nImplement X',
            },
        ]
    )
    assert _trace(unhashable_and_empty_cmd).splitlines() == [
        "User: Case 1",
        "User: <user_request>Unmatched</runtime_info>",
        "User: Literal tag </runtime_info>",
        'AgentMessage: [T3 Code: the agent in T3 thread "p" sent this.] Implement X',
    ]

    big_user = _jsonl(
        [
            {"role": "user", "content": "u" * 60},
            {"role": "assistant", "content": "short"},
        ]
    )
    assert _trace(big_user, max_chars=40) == "Assistant: short"
