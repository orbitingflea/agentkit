import json

import pytest

from agentkit.agent import (
    SessionEvent,
    decode_transcript_bytes,
    filter_session_events,
)


def test_agentkit_chat_turns_with_retries_and_edits() -> None:
    command = "agentkit chat t3 --socket '/path with spaces' "
    received = (
        "You are communicating through agentkit chat. Instructions\n\n"
        "Other open threads in this project:\n- [topic] another title\n\n"
        '[m-1-aaa111 -> m-9-abcd00 "Quote [link] text"] why?\n'
        "  \n  [m-2-abcd00] continuation\n\n"
        "[m-2-bbb222] hello"
    )
    records = [
        {"type": "USER_INPUT", "content": "T3"},
        {"type": "USER_INPUT", "content": received},
        {"type": "USER_INPUT", "content": "[m-2-bbb222] hello"},
        {
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-01T00:00:00Z",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": json.dumps(
                            command + "post --after m-2-bbb222 - <<'MSG'\nfirst\nMSG"
                        )
                    },
                }
            ],
        },
        {
            "type": "GENERIC",
            "status": "DONE",
            "content": "Created At: 1\nDuration: 1s\nCommand exited with code 0.\nm-3-cccccc\n",
        },
        {"type": "USER_INPUT", "content": "[thread 9] [m-4-dddddd] details?"},
        {
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {"CommandLine": command + "edit m-3-cccccc 'second'"},
                },
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": command
                        + "edit --last - <<'MSG'\n**final**\n\n  `$HOME`\nMSG\n"
                    },
                },
            ],
        },
        {"type": "GENERIC", "status": "DONE", "content": "m-3-cccccc"},
        {"type": "GENERIC", "status": "DONE", "content": "m-3-cccccc"},
    ]
    raw = decode_transcript_bytes(
        b"".join(json.dumps(record).encode() + b"\n" for record in records)
    )
    messages = filter_session_events(raw, "messages")
    assert [e.text for e in messages] == [
        "T3",
        '[agentkit chat m-1-aaa111 -> m-9-abcd00 "Quote [link] text"] why?\n\n[m-2-abcd00] continuation',
        "[agentkit chat m-2-bbb222] hello",
        "[agentkit chat m-3-cccccc] **final**\n\n  `$HOME`",
        "[agentkit chat m-4-dddddd] details?",
    ]
    assert messages[3] == SessionEvent(
        "assistant", messages[3].text, 4, "2026-12-01T00:00:00Z"
    )


def test_inline_and_paired_calls_keep_direct_dialogue() -> None:
    user = SessionEvent("user", "An example:\n[m-2-abcd00] test")
    assistant = SessionEvent("assistant", "Direct")
    other = SessionEvent("agent_message", "Other agent")
    events = [
        user,
        SessionEvent("control", "omit"),
        SessionEvent("thinking", "omit"),
        SessionEvent(
            "tool_call",
            tool_name="command_execution",
            args={"command": 'agentkit chat post --after=none --file f "first post"'},
            output="m-1-012345",
            exit_code=0,
        ),
        assistant,
        SessionEvent(
            "tool_call",
            tool_name="exec_command",
            args={
                "cmd": "agentkit chat t3 post --thread ABC --after none 'second post'"
            },
            call_id="codex",
        ),
        SessionEvent(
            "tool_call",
            tool_name="Bash",
            args={"command": "agentkit chat post --after none 'failed'"},
            call_id="claude",
        ),
        SessionEvent(
            "tool_result", call_id="claude", output="m-8-abcdef", is_error=True
        ),
        SessionEvent(
            "tool_result",
            call_id="codex",
            output="Chunk ID: 1\nWall time: 1s\nProcess exited with code 0\nOriginal token count: 5\nOutput:\nm-2-aaaaaa\n",
        ),
        other,
        SessionEvent(
            "tool_call",
            tool_name="Bash",
            args={"command": "agentkit chat edit --last 'third post'"},
            call_id="other",
        ),
        SessionEvent(
            "tool_result", call_id="other", output="m-3-111111", is_error=False
        ),
    ]
    assert filter_session_events(events, "messages") == (
        user,
        SessionEvent("assistant", "[agentkit chat m-1-012345] first post"),
        assistant,
        SessionEvent("assistant", "[agentkit chat m-2-aaaaaa] second post"),
        other,
        SessionEvent("assistant", "[agentkit chat m-3-111111] third post"),
    )


@pytest.mark.parametrize(
    "command",
    [
        "agentkit chat post --after none --file f",
        "agentkit chat post --after none - < message",
        "echo 'agentkit chat post --after none example'",
        'agentkit chat post --after none "$body"',
        "agentkit chat post --after none - <<E\n$(cat private)\nE",
        "agentkit chat post --after none - <<'E'\npartial",
        "agentkit chat post --after none - <<'E'\nfirst\nE\nother\nE",
        "agentkit chat post --after none draft || echo m-1-aaaaaa",
        "agentkit chat post --after none draft\nother",
        "agentkit chat edit m-8-aaaaaa wrong",
        "agentkit chat read",
        "other_script",
    ],
)
def test_ambiguous_commands_are_never_messages(command: str) -> None:
    call = SessionEvent(
        "tool_call", tool_name="Bash", args={"command": command}, output="m-1-aaaaaa"
    )
    assert filter_session_events([call], "messages") == ()


@pytest.mark.parametrize(
    "result",
    [
        SessionEvent("tool_result", output="m-1-aaaaaa"),
        SessionEvent("tool_result", call_id="x", output="m-1-aaaaaa", status="failed"),
        SessionEvent("tool_result", call_id="x", output="m-1-aaaaaa", exit_code=1),
        SessionEvent("tool_result", call_id="x", output="m-1-aaaaaa\nm-2-bbbbbb"),
        SessionEvent("tool_result", call_id="x", output="post rejected: m-1-aaaaaa"),
        SessionEvent(
            "tool_result", call_id="x", output="Command exited with code 1.\nm-1-aaaaaa"
        ),
        SessionEvent("tool_result", call_id="x", output="[m-1-aaaaaa] user: Hello"),
        SessionEvent("tool_result", call_id="x", output=""),
    ],
)
def test_drafts_need_matching_receipts(result: SessionEvent) -> None:
    call = SessionEvent(
        "tool_call",
        call_id="x",
        tool_name="Bash",
        args={"command": "agentkit chat post --after none draft"},
    )
    assert filter_session_events([call, result], "messages") == ()


def test_rebuilt_history_and_continuation_lines() -> None:
    history = SessionEvent(
        "user",
        "[Session rebuilt after reset. Use `agentkit chat read` to inspect earlier messages if needed.]"
        "\n\nRecent messages:\n[m-1-000000] user: Hi\n[m-2-aaaaaa] agent: Morning"
        "\n\n[thread 9] [m-3-000000 reply a reference] more\n  lines\n    indented",
    )
    fresh = SessionEvent("user", "[m-3-000000] more\n  lines\n    indented")
    assert filter_session_events([history, fresh], "messages") == (
        SessionEvent("user", "[agentkit chat m-1-000000] Hi"),
        SessionEvent("agent_message", "[agentkit chat m-2-aaaaaa] Morning"),
        SessionEvent(
            "user",
            "[agentkit chat m-3-000000 reply a reference] more\nlines\n  indented",
        ),
    )


def test_mixed_prose_is_untouched() -> None:
    message = SessionEvent("user", "[m-3-000000] Example\nWhat is this?")
    assert filter_session_events([message], "messages") == (message,)


def test_markdown_divider_is_body_and_confirmed_replies_follow_receipt_order() -> None:
    post = SessionEvent(
        "tool_call",
        tool_name="Bash",
        call_id="1",
        ts="10:01",
        args={"command": "agentkit chat post --after none - <<'MD'\n---\n# Header\nMD"},
    )
    direct = SessionEvent("user", "T3", ts="10:02")
    receipt = SessionEvent("tool_result", call_id="1", output="m-1-aa1234", ts="10:03")
    assert filter_session_events([post, direct, receipt], "messages") == (
        direct,
        SessionEvent(
            "assistant", "[agentkit chat m-1-aa1234] ---\n# Header", ts="10:03"
        ),
    )


def test_shared_session_keeps_only_delivered_messages() -> None:
    prefix = (
        "[thread t1] Other open threads in this project:\n- [other] other title\n\n"
    )
    notice = SessionEvent("user", prefix)
    delivery = SessionEvent("user", prefix + "[m-1-ffeedd] question")
    assert filter_session_events([notice, delivery], "messages") == (
        SessionEvent("user", "[agentkit chat m-1-ffeedd] question"),
    )


@pytest.mark.parametrize(
    "shell",
    ["bash -lc 'agentkit chat post ok'", ["/bin/sh", "-c", "agentkit chat post ok"]],
)
def test_shell_call(shell: str | list[str]) -> None:
    event = SessionEvent(
        "tool_call", tool_name="shell", args={"command": shell}, output="m-1-aabbcc"
    )
    assert filter_session_events([event], "messages") == (
        SessionEvent("assistant", "[agentkit chat m-1-aabbcc] ok"),
    )


def test_legacy_post_with_literal_stdin_and_receipt() -> None:
    call = SessionEvent(
        "tool_call",
        tool_name="Bash",
        args={"command": "agentkit chat t3 post --thread abc123 <<'EOF'\nlegacy\nEOF"},
        output="m-2",
    )
    assert filter_session_events([call], "messages") == (
        SessionEvent("assistant", "[agentkit chat m-2] legacy"),
    )


def test_legacy_ids_are_local_to_the_topic() -> None:
    direct = SessionEvent(
        "user", "Other open threads in this project: how do I close them?"
    )
    events = [
        direct,
        SessionEvent("user", "[thread A] [m-1] a"),
        SessionEvent("user", "[thread B] [m-1] b"),
        SessionEvent(
            "tool_call",
            tool_name="Bash",
            args={"command": "agentkit chat edit --thread B m-1 fixed"},
            output="m-1",
        ),
    ]
    assert [e.text for e in filter_session_events(events, "messages")] == [
        direct.text,
        "[agentkit chat m-1] a",
        "[agentkit chat m-1] fixed",
    ]
