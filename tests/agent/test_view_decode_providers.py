"""Contract tests for Claude, Codex, and Antigravity JSONL transcript decoding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent


def _jsonl(rows: list[Any], *, trailing_newline: bool = True) -> bytes:
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    joined = "\n".join(lines) + ("\n" if trailing_newline else "")
    return joined.encode("utf-8")


def _claude_user(content: Any, **extra: Any) -> dict[str, Any]:
    return {"type": "user", **extra, "message": {"role": "user", "content": content}}


def _codex(
    payload: dict[str, Any], *, ts: str = "2026-12-09T10:00:00Z"
) -> dict[str, Any]:
    return {"type": "response_item", "timestamp": ts, "payload": payload}


def test_claude_decoding_and_traps() -> None:
    data = _jsonl(
        [
            {"type": "api-request", "sessionId": "s1"},
            _claude_user("meta nudge", isMeta=True, timestamp="2026-12-09T01:00:00Z"),
            _claude_user("compact summary", isCompactSummary=True),
            _claude_user("transcript only", isVisibleInTranscriptOnly=True),
            _claude_user("sidechain msg", isSidechain=True),
            _claude_user("<command-name>/clear</command-name>"),
            _claude_user(
                "<command-name>/compact</command-name><command-args></command-args>"
            ),
            _claude_user("<command-name>/compact</command-name>"),
            _claude_user(
                "<command-name>/commit</command-name><command-args>  </command-args>"
            ),
            _claude_user(
                "<command-message>review</command-message><command-name>/review</command-name>"
            ),
            _claude_user(
                "<command-message>test</command-message><command-args>-q</command-args>"
                "<command-name>/pytest</command-name>"
            ),
            _claude_user("<task-notification>bg task done</task-notification>"),
            _claude_user(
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
                        "tool_use_id": "tu-1",
                        "is_error": True,
                        "content": "sibling error preserved",
                    },
                ]
            ),
            {
                "type": "assistant",
                "timestamp": "2026-12-09T01:00:05Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "check tests first"},
                        {"type": "text", "text": "Running pytest now."},
                        {
                            "type": "tool_use",
                            "id": "tu-2",
                            "name": "Bash",
                            "input": {"command": "pytest -q"},
                        },
                    ],
                },
            },
            _claude_user(
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-2",
                        "is_error": False,
                        "content": "10 passed",
                    }
                ]
            ),
        ]
    )

    events = agentkit.agent.decode_transcript_bytes(data)
    kinds = [(e.kind, e.line) for e in events]
    for expected_line in range(2, 9):
        assert ("control", expected_line) in kinds

    users = [e.text for e in events if e.kind == "user"]
    assert users == ["/commit", "/review", "/pytest -q"]

    notices = [e.text for e in events if e.kind == "notice"]
    assert notices == ["<task-notification>bg task done</task-notification>"]

    tool_results = [e for e in events if e.kind == "tool_result"]
    assert len(tool_results) == 2
    assert tool_results[0].call_id == "tu-1"
    assert tool_results[0].is_error is True
    assert tool_results[0].output == "sibling error preserved"
    assert tool_results[1].call_id == "tu-2"
    assert tool_results[1].is_error is False
    assert tool_results[1].output == "10 passed"

    assert any(e.kind == "thinking" and e.text == "check tests first" for e in events)
    assert any(
        e.kind == "assistant" and e.text == "Running pytest now." for e in events
    )
    assert any(
        e.kind == "tool_call"
        and e.tool_name == "Bash"
        and e.call_id == "tu-2"
        and e.args == {"command": "pytest -q"}
        for e in events
    )


def test_codex_decoding_controls_and_code_mode_errors() -> None:
    env_fail = {
        "chunk_id": "c1",
        "wall_time_seconds": 0.2,
        "exit_code": 2,
        "original_token_count": 12,
        "output": "pytest failed on line 9",
    }
    env_ok = {**env_fail, "exit_code": 0, "output": "all green"}
    env_bool = {**env_fail, "exit_code": True, "output": "bool ignored"}
    env_empty = {**env_fail, "exit_code": 1, "output": "   "}

    data = _jsonl(
        [
            _codex(
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "system dev"}],
                }
            ),
            _codex(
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
                        {
                            "type": "input_text",
                            "text": "<hook_prompt id='1'><user_request>quoted</user_request></hook_prompt>",
                        },
                        {"type": "input_text", "text": "Real codex request"},
                    ],
                }
            ),
            _codex(
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "plan steps"}],
                }
            ),
            _codex(
                {
                    "type": "function_call",
                    "call_id": "fc-1",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": "ruff check src"}),
                }
            ),
            _codex(
                {
                    "type": "web_search_call",
                    "call_id": "ws-1",
                    "status": "completed",
                    "action": {"type": "search", "query": "pyrefly"},
                }
            ),
            _codex(
                {
                    "type": "local_shell_call",
                    "call_id": "ls-1",
                    "status": "completed",
                    "action": {"type": "exec", "command": ["pytest", "-q"]},
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-1",
                    "output": "Chunk ID: a\nWall time: 0.1s\nProcess exited with code 0\nExit code: 1",
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-2",
                    "output": "Chunk ID: a\nWall time: 0.1s\nScript failed: boom",
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-3",
                    "output": f"Script completed in 0.1s\nOutput:\n{json.dumps(env_ok)}",
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-4",
                    "output": f"Script completed in 0.1s\nOutput:\n{json.dumps(env_bool)}",
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-5",
                    "output": "Script completed\nOutput:\n"
                    + json.dumps(
                        [
                            {"status": "fulfilled", "value": env_ok},
                            {"status": "fulfilled", "value": env_fail},
                        ]
                    ),
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-6",
                    "output": f"Script running {json.dumps(env_empty)}",
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-7",
                    "output": "Script completed\nOutput:\n"
                    + "{" * 100
                    + json.dumps(env_fail),
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "fc-8",
                    "output": "Exit code: 3\nstderr detail",
                }
            ),
        ]
    )

    events = agentkit.agent.decode_transcript_bytes(data)
    assert [e.text for e in events if e.kind == "user"] == ["Real codex request"]
    assert [e.text for e in events if e.kind == "thinking"] == ["plan steps"]

    by_cid = {e.call_id: e for e in events if e.kind == "tool_result"}
    assert by_cid["fc-1"].is_error is False and by_cid["fc-1"].exit_code == 0
    assert by_cid["fc-2"].is_error is True and by_cid["fc-2"].exit_code is None
    assert by_cid["fc-3"].is_error is False
    assert by_cid["fc-4"].is_error is False
    assert by_cid["fc-5"].is_error is True and by_cid["fc-5"].exit_code == 2
    assert by_cid["fc-5"].text == "pytest failed on line 9"
    assert by_cid["fc-6"].is_error is True and by_cid["fc-6"].exit_code == 1
    assert by_cid["fc-7"].is_error is False
    assert by_cid["fc-8"].is_error is True and by_cid["fc-8"].exit_code == 3


def test_agy_decoding_wrappers_exit_headers_and_partial_call_id() -> None:
    data = _jsonl(
        [
            {
                "step_index": 0,
                "source": "SYSTEM_SDK",
                "type": "SYSTEM_MESSAGE",
                "status": "DONE",
                "created_at": "2026-12-09T02:00:00Z",
                "content": "[inbox:123] PreInvocation context",
            },
            {
                "step_index": 1,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": "2026-12-09T02:00:01Z",
                "content": (
                    "<USER_REQUEST>\n"
                    "<t3_code_instructions>rules</t3_code_instructions>\n"
                    "<user_request>Ship feature with literal </USER_REQUEST> note</user_request>"
                    "<runtime_info>meta</runtime_info><t3_chat_mode>default</t3_chat_mode>\n"
                    "</USER_REQUEST>"
                    "<ADDITIONAL_METADATA>ts</ADDITIONAL_METADATA>"
                    "<USER_SETTINGS_CHANGE>model</USER_SETTINGS_CHANGE>"
                ),
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-09T02:00:02Z",
                "thinking": "verify headers",
                "content": "Running checks.",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": '"/repo/a.py"'}},
                    {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
                ],
            },
            {
                "step_index": 3,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-09T02:00:03Z",
                "content": "Created At: 1\nCommand exited with code 0.\nCommand exited with code 1.",
            },
            {
                "step_index": 4,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-09T02:00:04Z",
                "content": (
                    "Created At: 1\nCompleted At: 2\nCreated At: 3\nCompleted At: 4\nDuration: 1s\n"
                    "The tool's output was truncated due to being too long. extra\n\n"
                    "Here is a preview with the middle of the output truncated:\n"
                    "Duration: 1s\n"
                    "Command exited with code 2.\nAssertionError"
                ),
            },
        ]
    )

    events = agentkit.agent.decode_transcript_bytes(data)
    assert events[0].kind == "control" and events[0].line == 1
    assert events[1].kind == "user"
    assert events[1].text == "Ship feature with literal </USER_REQUEST> note"
    assert events[2].kind == "thinking" and events[2].text == "verify headers"
    assert events[3].kind == "assistant" and events[3].text == "Running checks."
    assert events[4].kind == "tool_call" and events[4].call_id == "agy:3:0"
    assert events[4].args == {"Path": "/repo/a.py"}
    assert events[5].kind == "tool_call" and events[5].call_id == "agy:3:1"
    assert events[6].kind == "tool_result" and events[6].call_id == "agy:3:0"
    assert events[6].is_error is False and events[6].exit_code == 0
    assert events[7].kind == "tool_result" and events[7].call_id == "agy:3:1"
    assert events[7].is_error is True and events[7].exit_code == 2
    assert events[7].status == "DONE"

    partial = agentkit.agent.decode_transcript_bytes(data, start_line=4)
    assert [e.line for e in partial] == [4, 5]
    assert [e.call_id for e in partial] == [None, None]


def test_compact_antigravity_fails_loud_and_never_switches(tmp_path: Path) -> None:
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    compact.write_bytes(
        _jsonl([{"step_index": 0, "type": "USER_INPUT", "content": "hello"}])
    )
    full.write_bytes(
        _jsonl([{"step_index": 0, "type": "USER_INPUT", "content": "hello full"}])
    )

    with pytest.raises(agentkit.agent.SessionViewError, match="transcript_full.jsonl"):
        agentkit.agent.read_session_view(path=compact)

    renamed = tmp_path / "copied.jsonl"
    renamed.write_bytes(
        _jsonl(
            [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "content": "cut",
                    "truncated_fields": ["content"],
                }
            ]
        )
    )
    with pytest.raises(agentkit.agent.SessionViewError, match="truncated_fields"):
        agentkit.agent.read_session_view(path=renamed)

    with pytest.raises(agentkit.agent.SessionViewError, match="truncated_fields"):
        agentkit.agent.decode_transcript_bytes(renamed.read_bytes())

    claude_named = tmp_path / "claude" / "transcript.jsonl"
    claude_named.parent.mkdir()
    claude_named.write_bytes(_jsonl([_claude_user("Claude ok")]))
    view = agentkit.agent.read_session_view(path=claude_named, view="messages")
    assert [e.text for e in view.events] == ["Claude ok"]


def test_agy_pending_call_id_preserved_across_non_object_json_lines() -> None:
    data = _jsonl(
        [
            {
                "step_index": 0,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {"id": "call-1", "name": "read_file", "args": {"Path": '"/a.py"'}},
                    {"id": "call-2", "name": "read_file", "args": {"Path": '"/b.py"'}},
                ],
            },
            "[1, 2, 3]",
            "42",
            '"scalar"',
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "content": "ok-1",
            },
            "{malformed json",
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "content": "ok-2",
            },
        ]
    )
    events = agentkit.agent.decode_transcript_bytes(data)
    results = [e for e in events if e.kind == "tool_result"]
    assert [r.call_id for r in results] == ["call-1", None]


def test_agy_wrapped_instructions_do_not_inflate_user_work() -> None:
    prefix = "<external_t3_agy_bash_trial>setup</external_t3_agy_bash_trial>"
    wrapped = (
        f"{prefix}\n<t3_code_instructions>rules</t3_code_instructions>\n"
        "<user_request>inspect changes</user_request><runtime_info>info</runtime_info>"
    )
    literal = f"{prefix} belongs in this document"
    events = agentkit.agent.decode_transcript_bytes(
        _jsonl(
            [
                {"type": "USER_INPUT", "content": f"<USER_REQUEST>{msg}</USER_REQUEST>"}
                for msg in (wrapped, literal)
            ]
        )
    )
    assert [(e.kind, e.text) for e in events] == [
        ("user", "inspect changes"),
        ("user", literal),
    ]


def test_agy_separate_external_blocks_keep_user_prose() -> None:
    text = (
        "<external_note>A</external_note>Compare with <external_note>B</external_note>"
        "<t3_code_instructions>rules</t3_code_instructions>"
    )
    row = {"type": "USER_INPUT", "content": f"<USER_REQUEST>{text}</USER_REQUEST>"}
    (event,) = agentkit.agent.decode_transcript_bytes(_jsonl([row]))
    assert event.text == text
