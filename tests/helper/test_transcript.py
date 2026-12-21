"""Behavioral and boundary tests for trace decoding and rendering."""

from __future__ import annotations

import json
from typing import Any

from agentkit.agent import decode_transcript_bytes, render_session_view


def extract_delta_bytes(data: bytes, *, max_chars: int = 6000, **limits: Any) -> str:
    return (
        render_session_view(
            decode_transcript_bytes(data, **limits),
            view="trace",
            max_chars=max_chars,
            user_max_chars=800,
            assistant_max_chars=400,
            preserve_last_user=True,
        )
        if max_chars > 0
        else ""
    )


def _jsonl_bytes(rows: list[Any], *, trailing_newline: bool = True) -> bytes:
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    joined = "\n".join(lines) + ("\n" if trailing_newline else "")
    return joined.encode("utf-8")


def test_extracts_claude_codex_agy_and_fallback_formats() -> None:
    claude = _jsonl_bytes(
        [
            "{malformed json",
            {"type": "user", "message": {"role": "user", "content": "Run pytest"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "hidden thought"},
                        {"type": "text", "text": "Running tests now."},
                        {
                            "type": "tool_use",
                            "name": "Bash",
                            "input": {"command": "pytest -q"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "is_error": False,
                            "content": "BULKY NORMAL OUTPUT",
                        },
                        {
                            "type": "tool_result",
                            "is_error": True,
                            "content": "AssertionError: test failed",
                        },
                    ],
                },
            },
        ]
    )
    out_claude = extract_delta_bytes(claude)
    assert out_claude.splitlines() == [
        "User: Run pytest",
        "Assistant: Running tests now.",
        "Tool: Bash(command=pytest -q)",
        "ToolError: AssertionError: test failed",
    ]

    codex = _jsonl_bytes(
        [
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "SYSTEM SKIP"}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Check lint"}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "exec",
                    "input": "ruff check src",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"type": "search", "query": "pyrefly strict mode"},
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "local_shell_call",
                    "status": "completed",
                    "action": {
                        "type": "exec",
                        "command": ["bash", "-lc", "pytest -q"],
                        "working_directory": "/repo",
                    },
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call_output",
                    "output": [{"type": "input_text", "text": "NORMAL CODEX"}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "output": "Process exited with code 1: ruff error F401",
                },
            },
        ]
    )
    out_codex = extract_delta_bytes(codex)
    assert out_codex.splitlines() == [
        "User: Check lint",
        "Tool: exec(ruff check src)",
        "Tool: web_search_call(query=pyrefly strict mode)",
        "Tool: local_shell_call(command=bash -lc pytest -q, working_directory=/repo)",
        "ToolError: Process exited with code 1: ruff error F401",
    ]

    agy = _jsonl_bytes(
        [
            {"type": "SYSTEM_MESSAGE", "content": "IGNORE SYSTEM"},
            {"type": "USER_INPUT", "content": "Open README"},
            {
                "type": "PLANNER_RESPONSE",
                "response": "Reading README now.",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": '"/repo/README.md"'}}
                ],
            },
            {"type": "GENERIC", "status": "DONE", "content": "BULKY AGY OUTPUT"},
            {"type": "GENERIC", "status": "ERROR", "error": "file does not exist"},
        ]
    )
    out_agy = extract_delta_bytes(agy)
    assert out_agy.splitlines() == [
        "User: Open README",
        "Assistant: Reading README now.",
        "Tool: read_file(Path=/repo/README.md)",
        "ToolError: file does not exist",
    ]

    fallback = _jsonl_bytes(
        [
            {"role": "user", "content": "Hello fallback"},
            {"role": "assistant", "content": "Hi there"},
        ]
    )
    assert extract_delta_bytes(fallback) == "User: Hello fallback\nAssistant: Hi there"


def test_step_a_complete_line_framing_and_bounded_tail_walk() -> None:
    # Missing newline or non-positive limits -> empty.
    assert extract_delta_bytes(b'{"role":"user","content":"no newline"}') == ""
    valid = _jsonl_bytes([{"role": "user", "content": "ok"}])
    assert extract_delta_bytes(valid, max_tail_lines=0) == ""
    assert extract_delta_bytes(valid, max_line_bytes=0) == ""
    assert extract_delta_bytes(valid, max_scan_bytes=0) == ""
    assert extract_delta_bytes(valid, max_chars=0) == ""
    assert extract_delta_bytes(valid, start_line=2) == ""

    # Incomplete trailing line is ignored; start_line <= 0 clamps to 1.
    partial = (
        _jsonl_bytes(
            [
                {"role": "user", "content": "one"},
                {"role": "user", "content": "two"},
            ]
        )
        + b'{"role":"user","content":"incomplete"}'
    )
    assert extract_delta_bytes(partial, start_line=0) == "User: one\nUser: two"
    assert extract_delta_bytes(partial, start_line=2) == "User: two"

    # Oversized line is skipped (counting toward max_tail_lines) without breaking older lines.
    rows = [
        {"role": "user", "content": "old"},
        {"role": "user", "content": "x" * 300},
        {"role": "user", "content": "new"},
    ]
    raw = _jsonl_bytes(rows)
    assert (
        extract_delta_bytes(raw, max_tail_lines=3, max_line_bytes=120)
        == "User: old\nUser: new"
    )
    # With max_tail_lines=2, visiting "new" + oversized skips "old".
    assert extract_delta_bytes(raw, max_tail_lines=2, max_line_bytes=120) == "User: new"

    # max_scan_bytes breaks on first non-oversized line that would exceed budget (contiguous suffix).
    l1 = json.dumps({"role": "user", "content": "a"}).encode()
    l2 = json.dumps({"role": "user", "content": "b" * 35}).encode()
    l3 = json.dumps({"role": "user", "content": "c"}).encode()
    data = b"\n".join([l1, l2, l3]) + b"\n"
    # Budget fits l3 + l1 individually, but NOT l3 + l2; must break at l2 and NOT include l1.
    assert extract_delta_bytes(data, max_scan_bytes=len(l3) + len(l1) + 5) == "User: c"


def test_fault_isolation_malformed_unhashable_and_deep_nesting() -> None:
    deep = ("[" * 5000) + ("]" * 5000)
    data = (
        b"\xff\xfe\n"
        + deep.encode("ascii")
        + b"\n"
        + _jsonl_bytes(
            [
                ["not", "a", "mapping"],
                {"type": ["user"], "message": {"content": "bad list type"}},
                {"type": {"nested": "obj"}, "role": ["assistant"], "content": "bad"},
                {"role": {"k": "v"}, "content": "bad role dict"},
                {"type": "response_item", "payload": {"type": ["function_call"]}},
                {"type": "response_item", "payload": {"type": {}, "role": []}},
                {"type": "user", "message": {"role": "user", "content": "Valid turn"}},
            ]
        )
    )
    assert extract_delta_bytes(data) == "User: Valid turn"


def test_claude_user_filtering_commands_and_sibling_tool_error() -> None:
    def _u(content: Any, **extra: Any) -> dict[str, Any]:
        return {
            "type": "user",
            **extra,
            "message": {"role": "user", "content": content},
        }

    data = _jsonl_bytes(
        [
            _u("skip meta", isMeta=True),
            _u("skip compact", isCompactSummary=True),
            _u("skip transcript only", isVisibleInTranscriptOnly=True),
            _u(
                [
                    {"type": "text", "text": "<local-command-stdout>out"},
                    {"type": "text", "text": "<bash-stdout>ok"},
                    {"type": "text", "text": "<bash-stderr>warn"},
                    {
                        "type": "text",
                        "text": "[Request interrupted by user for tool use]",
                    },
                    {
                        "type": "tool_result",
                        "is_error": True,
                        "content": "sibling error kept",
                    },
                ]
            ),
            _u("<command-name>  </command-name><command-args>skip</command-args>"),
            _u("<command-name>/commit</command-name><command-args>  </command-args>"),
            _u(
                "<command-message>review</command-message><command-name>/review</command-name>"
            ),
            _u(
                "<command-name>/fix</command-name><command-args>lint errors</command-args>"
            ),
            _u(
                "<command-message>test</command-message><command-args>-q</command-args><command-name>/pytest</command-name>"
            ),
        ]
    )
    assert extract_delta_bytes(data).splitlines() == [
        "ToolError: sibling error kept",
        "User: /commit",
        "User: /review",
        "User: /fix lint errors",
        "User: /pytest -q",
    ]


def _codex_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response_item", "payload": payload}


def test_codex_envelopes_exec_errors_and_raw_decode_cap() -> None:
    env_fail = {
        "chunk_id": "c1",
        "wall_time_seconds": 0.2,
        "exit_code": 2,
        "original_token_count": 12,
        "output": "pytest failed on line 9",
    }
    env_ok = {**env_fail, "exit_code": 0, "output": "all green"}
    env_bool = {**env_fail, "exit_code": True, "output": "bool is not nonzero int"}
    env_empty = {**env_fail, "exit_code": 1, "output": "   "}
    data = _jsonl_bytes(
        [
            _codex_item(
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "# AGENTS.md instructions\n..."},
                        {"type": "input_text", "text": "<environment_context>x"},
                        {"type": "input_text", "text": "<permissions instructions>x"},
                        {"type": "input_text", "text": "<collaboration_mode>x"},
                        {"type": "input_text", "text": "<turn_aborted>x"},
                        {"type": "input_text", "text": "<codex_internal_context>x"},
                        {"type": "input_text", "text": "<hook_prompt id='1'>x"},
                        {"type": "input_text", "text": "Real codex ask"},
                    ],
                }
            ),
            _codex_item(
                {
                    "type": "function_call_output",
                    "output": "Chunk ID: a\nWall time: 0.1s\nProcess exited with code 0\nExit code: 1",
                }
            ),
            _codex_item(
                {
                    "type": "function_call_output",
                    "output": "Chunk ID: a\nWall time: 0.1s\nScript failed: boom",
                }
            ),
            _codex_item(
                {
                    "type": "function_call_output",
                    "output": f"Script completed in 0.1s\nOutput:\n{json.dumps(env_ok)}",
                }
            ),
            _codex_item(
                {
                    "type": "function_call_output",
                    "output": f"Script completed in 0.1s\nOutput:\n{json.dumps(env_bool)}",
                }
            ),
            _codex_item(
                {
                    "type": "function_call_output",
                    "output": (
                        "Script completed in 0.3s\nOutput:\n"
                        + json.dumps(
                            [
                                {"status": "fulfilled", "value": env_ok},
                                {"status": "fulfilled", "value": env_fail},
                            ]
                        )
                    ),
                }
            ),
            _codex_item(
                {
                    "type": "function_call_output",
                    "output": f"Script running {json.dumps(env_empty)}",
                }
            ),
            _codex_item(
                {
                    "type": "function_call_output",
                    "output": "Script completed\nOutput:\n"
                    + "{" * 100
                    + json.dumps(env_fail),
                }
            ),
        ]
    )
    lines = extract_delta_bytes(data).splitlines()
    assert lines[0] == "User: Real codex ask"
    assert lines[1] == "ToolError: Chunk ID: a Wall time: 0.1s Script failed: boom"
    assert lines[2] == "ToolError: pytest failed on line 9"
    assert lines[3].startswith('ToolError: {"chunk_id": "c1"')
    # 100 malformed '{' exceeds the 64-failure raw_decode cap, so line 8 is skipped cleanly.
    assert len(lines) == 4


def test_agy_user_wrapper_and_generic_exit_errors() -> None:
    data = _jsonl_bytes(
        [
            {
                "type": "USER_INPUT",
                "content": (
                    "<USER_REQUEST>\n"
                    "<t3_code_instructions>rules</t3_code_instructions>\n"
                    "<user_request>Ship feature</user_request>"
                    "<runtime_info>meta</runtime_info><t3_chat_mode>default</t3_chat_mode>\n"
                    "</USER_REQUEST><ADDITIONAL_METADATA>ignored</ADDITIONAL_METADATA>"
                ),
            },
            {
                "type": "GENERIC",
                "status": "DONE",
                "content": "Created At: 1\nCommand exited with code 0.\nCommand exited with code 1.",
            },
            {
                "type": "GENERIC",
                "status": "DONE",
                "content": (
                    "Created At: 1\nCompleted At: 2\nDuration: 1s\n"
                    "The tool's output was truncated due to being too long. extra\n\n"
                    "Here is a preview with the middle of the output truncated:\n"
                    "Duration: 1s\n"
                    "Command exited with code 2.\nAssertionError"
                ),
            },
        ]
    )
    lines = extract_delta_bytes(data).splitlines()
    assert lines[0] == "User: Ship feature"
    assert len(lines) == 2
    assert lines[1].startswith("ToolError: Created At: 1")
    assert "Command exited with code 2." in lines[1]


def test_shared_user_cleanup_unmatched_tags_and_t3_drops() -> None:
    data = _jsonl_bytes(
        [
            {
                "role": "user",
                "content": (
                    "<t3_code_instructions>rules</t3_code_instructions>\n"
                    "<user_request>Case 1</user_request>"
                    "<runtime_info>meta</runtime_info><t3_chat_mode>default</t3_chat_mode>"
                ),
            },
            # Unmatched closing </runtime_info> terminates cleanly without hanging.
            {
                "role": "user",
                "content": "<user_request>Unmatched</runtime_info>",
            },
            # Plain message ending in </runtime_info> without wrapper is left intact.
            {"role": "user", "content": "Literal tag </runtime_info>"},
            # T3 empty banner, unread inbox banner, and delegated notifications are dropped.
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
                "content": "Delegated task t-1 (Build) [completed]:\nVERDICT: PASS",
            },
            {
                "role": "user",
                "content": "Delegated tasks t-1, t-2 reached terminal states. Use task_status.",
            },
            {
                "role": "user",
                "content": "Delegated task t-1 is blocked on a question and cannot continue until it is answered.",
            },
            # Real agent-to-agent message with [T3 Code: ...] banner is distinct from User.
            {
                "role": "user",
                "content": '[T3 Code: the agent in T3 thread "p" sent this.]\n\nImplement X',
            },
        ]
    )
    assert extract_delta_bytes(data).splitlines() == [
        "User: Case 1",
        "User: <user_request>Unmatched</runtime_info>",
        "User: Literal tag </runtime_info>",
        'AgentMessage: [T3 Code: the agent in T3 thread "p" sent this.] Implement X',
    ]


def test_step_c_budget_preserves_latest_user_and_strict_cap() -> None:
    rows = [
        {"role": "user", "content": "First ask"},
        {"role": "user", "content": "Latest ask"},
        {"role": "assistant", "content": "a" * 60},
        {"role": "assistant", "content": "b" * 60},
        {"role": "assistant", "content": "c" * 30},
    ]
    data = _jsonl_bytes(rows)
    out = extract_delta_bytes(data, max_chars=80)
    assert len(out) <= 80
    assert out.splitlines() == [
        "User: Latest ask",
        "Assistant: " + "c" * 30,
    ]

    # When latest user alone does not leave room for "\n" + tail, fall back to tail.
    rows_big_user = [
        {"role": "user", "content": "u" * 60},
        {"role": "assistant", "content": "short"},
    ]
    out_fb = extract_delta_bytes(_jsonl_bytes(rows_big_user), max_chars=40)
    assert len(out_fb) <= 40
    assert out_fb == "Assistant: short"

    # Single entry exceeding max_chars is compacted cleanly.
    out_one = extract_delta_bytes(
        _jsonl_bytes([{"role": "user", "content": "z" * 100}]), max_chars=20
    )
    assert len(out_one) <= 20
    assert "\n" not in out_one
