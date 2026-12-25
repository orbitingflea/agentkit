from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import test_view_archive_t3 as t3

import agentkit.agent
from agentkit._source_hash import parse_source_locator
from agentkit.agent._cli import main
from agentkit.agent._errors import SessionViewError

PENDING = "[Voice message: transcription pending]"
FAILED = "[Voice message: transcription failed]"
TREE_TABLE = "fork_tree_chat_nodes"


def _configure_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    (tmp_path / ".agentkit").mkdir(exist_ok=True)
    (tmp_path / ".agentkit/config.json").write_text(
        '{"transcriptArchive":{"index":"~/index.tsv","packDir":"~"}}'
    )


def _tree_row(
    card_id: str,
    seq: int,
    *,
    role: str = "user",
    text: str = "",
    voice_attachment: dict[str, Any] | None = None,
    parents: list[str] | None = None,
    consolidated_by: str | None = None,
    consolidated_from: list[str] | None = None,
    thread_id: str = t3.THREAD,
) -> dict[str, Any]:
    return {
        "id": card_id,
        "thread_id": thread_id,
        "role": role,
        "text": text,
        "quote": None,
        "parents_json": json.dumps(parents or []),
        "seq": seq,
        "consolidated_by_id": consolidated_by,
        "consolidated_from_json": (
            json.dumps(consolidated_from) if consolidated_from is not None else None
        ),
        "voice_attachment_json": (
            json.dumps(voice_attachment, ensure_ascii=False)
            if voice_attachment is not None
            else None
        ),
    }


def _silent_voice_rows(
    card_id: str,
    attachment_id: str,
    entry: dict[str, Any],
    *,
    ordinal: int,
    thread_id: str = t3.THREAD,
) -> tuple[dict[str, Any], dict[str, Any]]:
    msg_id = f"message:silent:tree-chat:{card_id}"
    trigger_text = f"[Tree Chat] User added card {card_id}"
    payload = {
        "id": msg_id,
        "threadId": thread_id,
        "role": "user",
        "createdBy": "user",
        "text": trigger_text,
        "attachments": [
            {
                "type": "file",
                "id": attachment_id,
                "name": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 128,
            }
        ],
        "voiceTranscripts": {attachment_id: entry},
    }
    msg_row = {
        "thread_id": thread_id,
        "message_id": msg_id,
        "role": "user",
        "created_at": f"2026-12-20T12:00:0{ordinal}Z",
        "payload_json": json.dumps(payload, ensure_ascii=False),
    }
    turn_row = {
        "thread_id": thread_id,
        "turn_item_id": f"ti-silent-{ordinal}",
        "type": "user_message",
        "ordinal": ordinal,
        "payload_json": json.dumps(
            {"type": "user_message", "messageId": msg_id, "text": trigger_text},
            ensure_ascii=False,
        ),
    }
    return msg_row, turn_row


def _voice_meta(attachment_id: str) -> dict[str, Any]:
    return {
        "attachmentId": attachment_id,
        "fileName": "Voice.wav",
        "mimeType": "audio/wav",
        "sizeBytes": 128,
    }


def test_archived_tree_voice_hydrates_transcripts_and_hides_silent_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    msg_rows: list[dict[str, Any]] = [
        {
            "thread_id": t3.THREAD,
            "message_id": "m-chat-1",
            "role": "user",
            "created_at": "2026-12-20T12:00:00Z",
            "payload_json": json.dumps(
                {
                    "id": "m-chat-1",
                    "threadId": t3.THREAD,
                    "role": "user",
                    "text": "Chat hello",
                }
            ),
        }
    ]
    turn_rows: list[dict[str, Any]] = [
        {
            "thread_id": t3.THREAD,
            "turn_item_id": "ti-1",
            "type": "user_message",
            "ordinal": 1,
            "payload_json": json.dumps(
                {"type": "user_message", "messageId": "m-chat-1", "text": "Chat hello"}
            ),
        }
    ]
    silent_specs = [
        ("c2", "att-c2", {"status": "completed", "transcript": "hidden voice"}),
        ("c5", "att-c5", {"status": "pending", "updatedAt": "2026-12-20T12:00:02Z"}),
        (
            "c6",
            "att-c6",
            {
                "status": "failed",
                "error": "timeout",
                "updatedAt": "2026-12-20T12:00:03Z",
            },
        ),
        (
            "c7",
            "att-c7",
            {
                "status": "completed",
                "transcript": "树语音转写",
                "updatedAt": "2026-12-20T12:00:04Z",
            },
        ),
        (
            "c8",
            "att-c8",
            {
                "status": "completed",
                "transcript": "Ship Friday.",
                "updatedAt": "2026-12-20T12:00:05Z",
            },
        ),
    ]
    for offset, (card_id, att_id, entry) in enumerate(silent_specs, start=2):
        mrow, trow = _silent_voice_rows(card_id, att_id, entry, ordinal=offset)
        msg_rows.append(mrow)
        turn_rows.append(trow)

    fixture["tables"][t3.PREFIX + "messages"] = msg_rows
    fixture["tables"][t3.PREFIX + "turn_items"] = turn_rows
    fixture["tables"][TREE_TABLE] = [
        _tree_row("c1", 1, text="root text"),
        _tree_row(
            "c2",
            2,
            text="",
            parents=["c1"],
            consolidated_by="c4",
            voice_attachment=_voice_meta("att-c2"),
        ),
        _tree_row(
            "c4",
            4,
            role="assistant",
            text="summary card",
            parents=["c1"],
            consolidated_from=["c2"],
        ),
        _tree_row(
            "c5", 5, text="", parents=["c2"], voice_attachment=_voice_meta("att-c5")
        ),
        _tree_row(
            "c6",
            6,
            text="typed",
            parents=["c5"],
            voice_attachment=_voice_meta("att-c6"),
        ),
        _tree_row(
            "c7", 7, text="", parents=["c6"], voice_attachment=_voice_meta("att-c7")
        ),
        _tree_row(
            "c8", 8, text="Note", parents=["c7"], voice_attachment=_voice_meta("att-c8")
        ),
        _tree_row(
            "c9",
            9,
            text="",
            parents=["c8"],
            voice_attachment=_voice_meta("att-missing"),
        ),
    ]
    t3.write(tmp_path, fixture)

    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert [(e.kind, e.text, e.from_voice) for e in messages.events] == [
        ("user", "Chat hello", None)
    ]
    assert messages.design_tree_markdown == (
        "## Design Tree\n\n"
        "### User `c1`\n\n"
        "root text\n\n"
        "### Assistant `c4` · Reply to `c1` · Consolidates `c2`\n\n"
        "summary card\n\n"
        "### User `c5` · Reply to `c4`\n\n"
        f"{PENDING}\n\n"
        "### User `c6` · Reply to `c5`\n\n"
        f"typed\n\n{FAILED}\n\n"
        "### User `c7` · Reply to `c6`\n\n"
        "树语音转写\n\n"
        "### User `c8` · Reply to `c7`\n\n"
        "Note\n\nShip Friday.\n\n"
        "### User `c9` · Reply to `c8`\n\n"
        f"{PENDING}"
    )

    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert [(e.kind, e.text) for e in trace.events] == [("user", "Chat hello")]
    assert trace.design_tree_markdown is None

    activity = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="activity")
    silent_events = [e for e in activity.events if e.kind == "control"]
    assert len(silent_events) == len(silent_specs)


@pytest.mark.parametrize("raw_voice", ["[]", "{}", '{"attachmentId": ""}'])
def test_malformed_tree_voice_attachment_json_fails_on_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_voice: str
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    row = _tree_row("c1", 1, text="")
    row["voice_attachment_json"] = raw_voice
    fixture["tables"][TREE_TABLE] = [row]
    t3.write(tmp_path, fixture)

    assert agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace").events
    with pytest.raises(SessionViewError):
        agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")


def test_turn_only_silent_tree_trigger_is_hidden_and_hydrates_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    fixture["tables"][t3.PREFIX + "messages"] = []
    fixture["tables"][t3.PREFIX + "turn_items"] = [
        {
            "thread_id": t3.THREAD,
            "turn_item_id": "turn-item:message:message:silent:tree-chat:card-123",
            "type": "user_message",
            "ordinal": 1,
            "payload_json": json.dumps(
                {
                    "id": "turn-item:message:message:silent:tree-chat:card-123",
                    "type": "user_message",
                    "messageId": "message:silent:tree-chat:card-123",
                    "text": "[Tree Chat] User added card card-123",
                    "voiceTranscripts": {
                        "att-123": {
                            "status": "completed",
                            "transcript": "Spoken from turn item",
                        }
                    },
                }
            ),
        }
    ]
    fixture["tables"][TREE_TABLE] = [
        _tree_row(
            "card-123",
            1,
            text="typed caption",
            voice_attachment=_voice_meta("att-123"),
        )
    ]
    t3.write(tmp_path, fixture)

    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert messages.events == ()
    assert messages.design_tree_markdown == (
        "## Design Tree\n\n### User `card-123`\n\ntyped caption\n\nSpoken from turn item"
    )
    activity = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="activity")
    assert [e.kind for e in activity.events] == ["control"]


def test_raw_bytes_do_not_depend_on_the_design_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsysbinary: pytest.CaptureFixture[bytes],
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    fixture["tables"][TREE_TABLE] = [{**_tree_row("c1", 1), "parents_json": "{"}]
    raw = t3.write(tmp_path, fixture)
    command = ["view", t3.THREAD, "--source", "t3", "--view", "messages"]
    assert main([*command, "--raw"]) == 0
    assert capsysbinary.readouterr().out == raw
    assert main(command) == 1


def test_a_source_in_a_damaged_thread_is_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    fixture = t3.fixture()
    fixture["tables"][t3.PREFIX + "turn_items"][0]["payload_json"] = "{"
    t3.write(tmp_path, fixture)
    with pytest.raises(SessionViewError):
        agentkit.agent.read_session_view(thread_id=t3.THREAD, view="activity")
    source = parse_source_locator(f"t3:{t3.THREAD}#item:a#sha:{'0' * 12}")
    found = agentkit.agent.resolve_session_source_excerpt(source, base_dir=tmp_path)
    assert (found.found, found.reason) == (False, "source_not_found")


@pytest.mark.parametrize("message_id", ["b", "message:silent:tree-chat:card"])
@pytest.mark.parametrize("stored", [None, {}, {"v": {"status": "pending"}}])
def test_a_finished_recording_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message_id: str, stored: Any
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    message, turn = _silent_voice_rows(
        "card", "v", {"status": "completed", "transcript": "Spoken"}, ordinal=1
    )
    payload = json.loads(message["payload_json"])
    record = {**payload, "id": message_id, "messageId": message_id, "text": ""}
    turn["payload_json"] = json.dumps({**record, "type": "user_message"})
    message["payload_json"] = json.dumps({**record, "voiceTranscripts": stored})
    message["message_id"] = message_id
    fixture = t3.fixture()
    fixture["tables"][t3.PREFIX + "messages"] = [message]
    fixture["tables"][t3.PREFIX + "turn_items"] = [turn]
    fixture["tables"][TREE_TABLE] = [
        _tree_row("card", 1, voice_attachment=_voice_meta("v"))
    ]
    t3.write(tmp_path, fixture)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    if message_id == "b":
        assert "Spoken" in [event.text for event in view.events]
    else:
        assert view.thread and "Spoken" in view.thread["design_tree_markdown"]


def test_a_silent_message_of_the_system_is_a_control_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_archive(tmp_path, monkeypatch)
    message, turn = _silent_voice_rows("card", "v", {}, ordinal=1)
    payload = {**json.loads(message["payload_json"]), "createdBy": "system"}
    message["payload_json"] = json.dumps(payload)
    fixture = t3.fixture()
    fixture["tables"][t3.PREFIX + "messages"] = [message]
    fixture["tables"][t3.PREFIX + "turn_items"] = [turn]
    t3.write(tmp_path, fixture)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="activity")
    kinds = [event.kind for event in view.events if event.text == payload["text"]]
    assert kinds == ["control"]
