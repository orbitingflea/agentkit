from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import _view
from agentkit.agent._cli import main
from agentkit.agent._proc import ProcOutcome


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "userdata" / "statev2.sqlite"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE orchestration_v2_projection_turn_items
                (thread_id, turn_item_id, run_id, ordinal, type, status, payload_json);
            CREATE TABLE fork_tree_chat_nodes
                (thread_id, id, seq, role, text, quote, parents_json, consolidated_from_json,
                 consolidated_by_id, created_at, done_override);
            INSERT INTO fork_tree_chat_nodes VALUES
                ('demo', 'a', 1, 'user', '## Title
**original**', NULL, '[]', NULL, 'c', '2026-01-01', NULL),
                ('demo', 'b', 2, 'assistant', 'first answer', NULL, '["a"]', NULL, 'c', '2026-01-02', NULL),
                ('demo', 'c', 3, 'assistant', 'inner summary', NULL, '[]', '["a","b"]', 'e', '2026-01-03', NULL),
                ('demo', 'd', 4, 'user', 'follow up', NULL, '["c"]', NULL, 'e', '2026-01-04', NULL),
                ('demo', 'e', 5, 'assistant', 'outer summary', NULL, '[]', '["c","d"]', NULL, '2026-01-05', NULL),
                ('other', 'x', 1, 'user', 'wrong tree', NULL, '[]', NULL, NULL, '2026-01-01', NULL);
        """)
    return path


def _live(monkeypatch: pytest.MonkeyPatch, *items: dict[str, Any]) -> None:
    payload = json.dumps({"thread": {"threadId": "demo"}, "items": items}).encode()
    monkeypatch.setattr(
        _view,
        "run_process",
        lambda *a, **kw: ProcOutcome(0, payload, b"", False, False),
    )


def test_tree_only_messages(
    state: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _live(monkeypatch)
    assert main(["view", "demo", "--view", "messages"]) == 0
    text = capsys.readouterr().out
    assert "Design Tree" in text
    assert "wrong tree" not in text
    assert main(["view", "demo", "--view", "messages", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["events"] == []
    assert data["thread"]["design_tree_markdown"].rstrip() == text.rstrip()
    assert "Design Tree" not in agentkit.agent.render_session_view(
        agentkit.agent.read_session_view(thread_id="demo", view="activity")
    )


def test_merge_verified_replies_before_limit(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with closing(sqlite3.connect(state)) as db, db:
        for ordinal, (thread, action, body, status) in enumerate(
            [
                ("demo", "post --after m-1-aabbcc", "early", "completed"),
                ("demo", "edit --last", "final version", "completed"),
                ("demo", "edit --last", "failed edit", "failed"),
                ("other", "edit --last", "wrong reply", "completed"),
            ],
            start=1,
        ):
            command = f"agentkit chat t3 --socket /tmp/test.sock {action} - <<'MSG'\n{body}\nMSG"
            raw = json.dumps(
                {
                    "type": "command_execution",
                    "input": command,
                    "output": "Command exited with code 0.\n\nCommand output:\nm-2-112233\n",
                    "exitCode": 0,
                    "startedAt": f"2026-01-02T00:00:0{ordinal}Z",
                }
            )
            db.execute(
                "INSERT INTO orchestration_v2_projection_turn_items VALUES (?,?,?,?,?,?,?)",
                (
                    thread,
                    str(ordinal),
                    "run",
                    ordinal,
                    "command_execution",
                    status,
                    raw,
                ),
            )
    _live(
        monkeypatch,
        {"kind": "user", "ts": "2026-01-02T00:00:00Z", "text": "[m-1-aabbcc] question"},
        {"kind": "assistant", "ts": "2026-01-02T00:00:06Z", "text": "ordinary"},
    )
    result = agentkit.agent.read_session_view(thread_id="demo", view="messages")
    assert [e.kind for e in result.events] == ["user", "assistant", "assistant"]
    assert "question" in result.events[0].text
    assert "final version" in result.events[1].text
    assert result.events[2].text == "ordinary"
    text = agentkit.agent.render_session_view(result)
    assert text.index("ordinary") < text.index("Design Tree")
    assert "failed edit" not in text and "wrong reply" not in text
    limited = agentkit.agent.read_session_view(
        thread_id="demo", view="messages", limit=2
    )
    assert limited.events == result.events[-2:]
    assert limited.design_tree_markdown == result.design_tree_markdown
    remote = agentkit.agent.read_session_view(
        thread_id="demo", view="messages", environment_id="remote"
    )
    assert len(remote.events) == 2
    assert "design_tree_markdown" not in remote.to_dict()["thread"]


def test_archive_thread_uses_embedded_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import test_view_archive_t3 as t3

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    (tmp_path / ".agentkit").mkdir()
    (tmp_path / ".agentkit/config.json").write_text(
        '{"transcriptArchive":{"index":"~/index.tsv","packDir":"~"}}'
    )
    fixture = t3.fixture()
    turn = fixture["tables"][t3.PREFIX + "turn_items"][1]
    turn["payload_json"] = json.dumps(
        {
            "type": "command_execution",
            "input": "agentkit chat t3 post --after m-3-abcdef 'archived reply'",
            "output": "m-4-fedcba\n",
            "exitCode": 0,
        }
    )
    nested = {
        **turn,
        "ordinal": 99,
        "turn_item_id": "nested",
        "payload_json": json.dumps(
            {
                "type": "command_execution",
                "parentItemId": "parent",
                "input": "agentkit chat post --after none 'child reply'",
                "output": "m-5-abcdef",
            }
        ),
    }
    fixture["tables"][t3.PREFIX + "turn_items"].append(nested)
    t3.write(tmp_path, fixture)
    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert "archived reply" in messages.events[1].text
    assert messages.events[1].kind == "assistant"
    assert len(messages.events) == 3
    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.events[1].kind == "tool_call"


def test_cli_native_transcript(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "transcript_full.jsonl"
    records = [
        {
            "type": "USER_INPUT",
            "content": (
                "You are communicating through agentkit chat. Your raw output stays private; "
                "use the chat client.\n\n[m-1-abc123] hello"
            ),
        },
        {
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": "agentkit chat t3 --socket /tmp/chat.sock post --after m-1-abc123 - <<'MSG'\n**reply**\nMSG"
                    },
                }
            ],
        },
        {
            "type": "GENERIC",
            "status": "DONE",
            "content": "Created At: 2026-01-01\nCompleted At: 2026-01-01\nCommand exited with code 0.\n\nCommand output:\nm-2-aa2211\r\n",
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert main(["view", str(path), "--view", "messages"]) == 0
    text = capsys.readouterr().out
    assert text.count("hello") == text.count("**reply**") == 1
    assert "stays private" not in text and "CommandLine" not in text
    assert main(["view", str(path), "--view", "messages", "--limit", "1"]) == 0
    tail = capsys.readouterr().out
    assert "hello" not in tail and "**reply**" in tail


def test_cli_provider_receipts(tmp_path: Path) -> None:
    command = "agentkit chat t3 post --after none - <<'MSG'\nliteral $body\nMSG"
    claude = [
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call",
                        "name": "Bash",
                        "input": {"command": command},
                    }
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
                        "tool_use_id": "call",
                        "content": "m-1-00abcd",
                    }
                ],
            },
        },
    ]
    codex = [
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": command}),
                "call_id": "call",
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "call",
                "output": "Process exited with code 0\nOutput:\nm-1-00abcd\n",
            },
        },
    ]
    for records in (claude, codex):
        path = tmp_path / "chat.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        messages = agentkit.agent.read_session_view(path=path, view="messages")
        assert len(messages.events) == 1
        assert messages.events[0].kind == "assistant"
        assert "literal $body" in messages.events[0].text
        assert "agentkit chat t3" not in messages.events[0].text
        assert [e.kind for e in agentkit.agent.read_session_view(path=path).events] == [
            "tool_call"
        ]


def test_old_transcript_without_random_message_suffix() -> None:
    events = (
        agentkit.agent.SessionEvent(
            "user",
            "You are communicating through agentkit chat. Your raw output stays private.\n\n"
            "[m-1] first line\nsecond line",
        ),
        agentkit.agent.SessionEvent(
            "tool_call",
            tool_name="Bash",
            args={"command": "agentkit chat t3 post 'hello'"},
            output="m-2",
            exit_code=0,
        ),
    )
    text = agentkit.agent.render_session_view(events, view="messages")
    assert "first line\nsecond line" in text
    assert "stays private" not in text
    assert "hello" in text


def test_local_limit_after_repeated_deliveries(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def show(cmd: list[str], **kwargs: Any) -> ProcOutcome:
        items = [
            {"kind": "user", "text": text}
            for text in ("direct", "[m-2-ffaa00] hello", "[m-2-ffaa00] hello")
        ]
        if "--messages" in cmd:
            items = items[-int(cmd[cmd.index("--messages") + 1]) :]
        return ProcOutcome(0, json.dumps({"items": items}).encode(), b"", False, False)

    monkeypatch.setattr(_view, "run_process", show)
    view = agentkit.agent.read_session_view(thread_id="demo", view="messages", limit=2)
    assert [e.text for e in view.events] == [
        "direct",
        "[agentkit chat m-2-ffaa00] hello",
    ]


def test_local_delivery_after_command_start(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = json.dumps(
        {
            "type": "command_execution",
            "input": "agentkit chat post --after none reply",
            "output": "m-1-abcdef",
            "startedAt": "2026-01-01T00:00:01Z",
            "completedAt": "2026-01-01T00:00:03Z",
        }
    )
    with closing(sqlite3.connect(state)) as db, db:
        db.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('demo','t','r',1,'command_execution','completed',?)",
            (command,),
        )
    _live(
        monkeypatch, {"kind": "user", "ts": "2026-01-01T00:00:02Z", "text": "incoming"}
    )
    view = agentkit.agent.read_session_view(thread_id="demo", view="messages", limit=1)
    assert [e.text for e in view.events] == ["[agentkit chat m-1-abcdef] reply"]
