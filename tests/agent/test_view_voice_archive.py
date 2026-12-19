from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import test_view_archive_t3 as t3

import agentkit.agent
from agentkit.agent._cli import main

archive = t3.archive

NATIVE_CODEX_VOICE = (
    '{"type":"response_item","payload":{"type":"message","role":"user","content":['
    '{"type":"input_text","text":"[File: Voice; ref=file_v1]\\n<t3_context version=\\"1\\"></t3_context>"},'
    '{"type":"input_text","text":"<audio name=[Audio #1] path=\\"/tmp/voice.wav\\">"},'
    '{"type":"input_audio","audio_url":"data:audio/wav;base64,AAAA"},'
    '{"type":"input_text","text":"</audio>"}'
    "]}}\n"
    '{"type":"response_item","payload":{"type":"message","role":"assistant","content":['
    '{"type":"output_text","text":"ok"}'
    "]}}\n"
)


def _write_native_codex(
    home: Path, uid: str = t3.NATIVE, data: str = NATIVE_CODEX_VOICE
) -> Path:
    file = home / f"rollout-2026-01-01-{uid}.jsonl"
    file.write_text(data, encoding="utf-8")
    with (home / "index.tsv").open("a", encoding="utf-8") as out:
        print(f"{file}\tcodex\t{uid}\towner\tverified\t", file=out)
    return file


def _set_user_message(
    data: dict[str, Any],
    *,
    text: str,
    voice_transcripts: list[dict[str, Any]] | None = None,
    context_records: list[dict[str, Any]] | None = None,
    turn_text: str | None = None,
    turn_voice_transcripts: list[dict[str, Any]] | None = None,
) -> None:
    msg_payload: dict[str, Any] = {
        "id": "b",
        "threadId": data["thread_id"],
        "role": "user",
        "text": text,
    }
    if voice_transcripts is not None:
        msg_payload["voiceTranscripts"] = voice_transcripts
    if context_records is not None:
        msg_payload["context"] = {"version": 1, "records": context_records}
    data["tables"][t3.PREFIX + "messages"][1]["payload_json"] = t3.encode(msg_payload)

    turn_payload: dict[str, Any] = {
        "type": "user_message",
        "threadId": data["thread_id"],
        "messageId": "b",
        "text": text if turn_text is None else turn_text,
    }
    if turn_voice_transcripts is not None:
        turn_payload["voiceTranscripts"] = turn_voice_transcripts
    elif voice_transcripts is not None:
        turn_payload["voiceTranscripts"] = voice_transcripts
    data["tables"][t3.PREFIX + "turn_items"][0]["payload_json"] = t3.encode(
        turn_payload
    )


def _tree_row(
    uid: str,
    node_id: str,
    seq: int,
    role: str,
    text: str,
    *,
    parents: list[str] | None = None,
    quote: str | None = None,
    consolidated_from: list[str] | None = None,
    consolidated_by: str | None = None,
    voice: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "thread_id": uid,
        "seq": seq,
        "role": role,
        "text": text,
        "quote": quote,
        "parents_json": t3.encode(parents or []),
        "consolidated_from_json": (
            t3.encode(consolidated_from) if consolidated_from is not None else None
        ),
        "consolidated_by_id": consolidated_by,
        "voice_json": t3.encode(voice) if voice is not None else None,
    }


def test_t3_archive_completed_voice_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text="帮我把转写结果显示出来",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "contextId": "file_v1",
                "status": "completed",
                "text": "帮我把转写结果显示出来",
                "updatedAt": t3.STAMP,
            }
        ],
    )
    t3.write(tmp_path, data)
    assert main(["view", t3.THREAD, "--view", "messages"]) == 0
    out = capsys.readouterr().out
    assert "User: 帮我把转写结果显示出来" in out
    assert out.count("帮我把转写结果显示出来") == 1
    assert "transcription pending" not in out


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("pending", "[Voice message: transcription pending]"),
        ("failed", "[Voice message: transcription failed]"),
    ],
)
def test_t3_archive_unresolved_voice_status_and_mixed_text(
    tmp_path: Path, status: str, expected: str
) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text="补充说明：\n[Voice](t3-context://v1/file/file_v1)",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "status": status,
                "error": "timeout" if status == "failed" else None,
                "updatedAt": t3.STAMP,
            }
        ],
        context_records=[{"attachmentId": "att-1", "contextId": "file_v1"}],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.events[0].text == f"补充说明：\n{expected}"
    assert "t3-context://" not in view.events[0].text


def test_t3_archive_multiple_voice_entries_partial_completion(tmp_path: Path) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text="第一段语音转写\n[Voice 2](t3-context://v1/file/file_v2)",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "contextId": "file_v1",
                "status": "completed",
                "text": "第一段语音转写",
                "updatedAt": t3.STAMP,
            },
            {
                "attachmentId": "att-2",
                "fileName": "Voice 2.wav",
                "contextId": "file_v2",
                "status": "failed",
                "error": "network",
                "updatedAt": t3.STAMP,
            },
        ],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.events[0].text == (
        "第一段语音转写\n[Voice message: transcription failed]"
    )


def test_t3_archive_empty_text_pending_voice_never_drops(tmp_path: Path) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text="",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "status": "pending",
                "updatedAt": t3.STAMP,
            }
        ],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.events[0].text == "[Voice message: transcription pending]"
    rendered = agentkit.agent.render_session_view(view)
    assert "User: [Voice message: transcription pending]" in rendered


def test_t3_archive_design_tree_voice_and_consolidation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = t3.fixture()
    data["tables"]["fork_tree_chat_nodes"] = [
        _tree_row(
            t3.THREAD,
            "n1",
            1,
            "user",
            "第一条语音节点",
            consolidated_by="s1",
            voice={
                "attachmentId": "att-t1",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "completed",
                "updatedAt": t3.STAMP,
            },
        ),
        _tree_row(
            t3.THREAD,
            "s1",
            2,
            "assistant",
            "合并摘要",
            consolidated_from=["n1"],
        ),
        _tree_row(
            t3.THREAD,
            "n2",
            3,
            "user",
            "追问语音内容",
            parents=["n1"],
            quote="合并摘要",
            voice={
                "attachmentId": "att-t2",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "completed",
                "updatedAt": t3.STAMP,
            },
        ),
        _tree_row(
            t3.THREAD,
            "n3",
            4,
            "user",
            "[Voice](t3-context://v1/file/file_t3)",
            parents=["n2"],
            voice={
                "attachmentId": "att-t3",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "pending",
                "updatedAt": t3.STAMP,
            },
        ),
        _tree_row(
            t3.THREAD,
            "n4",
            5,
            "user",
            "",
            parents=["n2"],
            voice={
                "attachmentId": "att-t4",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "failed",
                "error": "unavailable",
                "updatedAt": t3.STAMP,
            },
        ),
    ]
    t3.write(tmp_path, data)
    assert main(["view", t3.THREAD, "--view", "messages", "--limit", "1"]) == 0
    rendered = capsys.readouterr().out
    assert "Assistant: ok" in rendered
    assert "User:" not in rendered
    assert "## Design Tree" in rendered
    assert "### Assistant `s1` · Consolidates `n1`\n\n合并摘要" in rendered
    assert "### User `n1`" not in rendered
    assert "### User `n2` · Reply to `s1`\n\n> 合并摘要\n\n追问语音内容" in rendered
    assert (
        "### User `n3` · Reply to `n2`\n\n[Voice message: transcription pending]"
        in rendered
    )
    assert (
        "### User `n4` · Reply to `n2`\n\n[Voice message: transcription failed]"
        in rendered
    )
    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.design_tree_markdown is None


def test_t3_archive_prefers_t3_voice_over_native_jsonl_for_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = t3.fixture()
    data["metadata"]["aliases"] = [["codex", t3.NATIVE]]
    data["tables"][t3.PREFIX + "provider_threads"] = [
        {
            "thread_id": t3.THREAD,
            "provider_thread_id": "pt",
            "driver": "codex",
            "payload_json": t3.encode(
                {
                    "nativeThreadRef": {
                        "driver": "codex",
                        "nativeId": t3.NATIVE,
                        "strength": "strong",
                    }
                }
            ),
        }
    ]
    data["tables"][t3.PREFIX + "run_attempts"] = []
    data["tables"][t3.PREFIX + "subagents"] = []
    _set_user_message(
        data,
        text="这是转写后的文字",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "contextId": "file_v1",
                "status": "completed",
                "text": "这是转写后的文字",
                "updatedAt": t3.STAMP,
            }
        ],
    )
    data["tables"]["fork_tree_chat_nodes"] = [
        _tree_row(
            t3.THREAD,
            "t1",
            1,
            "user",
            "树上语音转写",
            voice={
                "attachmentId": "att-t1",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "completed",
                "updatedAt": t3.STAMP,
            },
        )
    ]
    t3.write(tmp_path, data)
    _write_native_codex(tmp_path)
    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}]},
    )

    messages = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert messages.provider == "t3"
    assert [e.text for e in messages.events] == ["这是转写后的文字", "ok"]
    assert messages.design_tree_markdown is not None
    assert "树上语音转写" in messages.design_tree_markdown
    rendered = agentkit.agent.render_session_view(messages)
    assert "这是转写后的文字" in rendered
    assert "树上语音转写" in rendered
    assert "<audio" not in rendered

    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.provider == "codex"
    assert any("<audio" in e.text for e in trace.events)


def test_messages_prefer_t3_archive_and_live_tree_wins_over_archived_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = t3.fixture()
    data["metadata"]["aliases"] = [["codex", t3.NATIVE]]
    data["tables"][t3.PREFIX + "provider_threads"] = [
        {
            "thread_id": t3.THREAD,
            "provider_thread_id": "pt",
            "driver": "codex",
            "payload_json": t3.encode(
                {
                    "nativeThreadRef": {
                        "driver": "codex",
                        "nativeId": t3.NATIVE,
                        "strength": "strong",
                    }
                }
            ),
        }
    ]
    data["tables"][t3.PREFIX + "run_attempts"] = []
    data["tables"][t3.PREFIX + "subagents"] = []
    data["tables"]["fork_tree_chat_nodes"] = [
        _tree_row(
            t3.THREAD,
            "t1",
            1,
            "user",
            "树上语音卡片",
            voice={
                "attachmentId": "att-t1",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "completed",
                "updatedAt": t3.STAMP,
            },
        )
    ]
    t3.write(tmp_path, data)
    plain_codex = (
        '{"type":"response_item","payload":{"type":"message","role":"user",'
        '"content":[{"type":"input_text","text":"native ask"}]}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant",'
        '"content":[{"type":"output_text","text":"native reply"}]}}\n'
    )
    _write_native_codex(tmp_path, data=plain_codex)
    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}]},
    )

    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.provider == "t3"
    assert [e.text for e in view.events] == ["问\n?", "ok"]
    assert view.design_tree_markdown is not None
    assert "树上语音卡片" in view.design_tree_markdown

    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.provider == "codex"
    assert [e.text for e in trace.events] == ["native ask", "native reply"]

    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {
            "nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}],
            "designTreeMarkdown": "## Design Tree\n\n### User `live`\n\nlive tree",
        },
    )
    live_tree = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert live_tree.design_tree_markdown is not None
    assert "live tree" in live_tree.design_tree_markdown
    assert "树上语音卡片" not in live_tree.design_tree_markdown


def test_t3_archive_tree_only_thread(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = t3.fixture()
    data["tables"][t3.PREFIX + "messages"] = []
    data["tables"][t3.PREFIX + "turn_items"] = []
    data["tables"]["fork_tree_chat_nodes"] = [
        _tree_row(
            t3.THREAD,
            "t1",
            1,
            "user",
            "仅树语音",
            voice={
                "attachmentId": "att-t1",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "completed",
                "updatedAt": t3.STAMP,
            },
        )
    ]
    t3.write(tmp_path, data)
    assert main(["view", t3.THREAD, "--view", "messages"]) == 0
    out = capsys.readouterr().out
    assert "## Design Tree" in out and "仅树语音" in out
    assert main(["view", t3.THREAD, "--view", "messages", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["events"] == []
    assert "仅树语音" in payload["thread"]["design_tree_markdown"]


@pytest.mark.parametrize("bad", ["status", "type", "tree_voice", "tree_dup"])
def test_t3_archive_rejects_invalid_voice_and_tree_fields(
    tmp_path: Path, bad: str
) -> None:
    data = t3.fixture()
    if bad == "status":
        _set_user_message(
            data,
            text="hi",
            voice_transcripts=[{"attachmentId": "a1", "status": "unknown"}],
        )
    elif bad == "type":
        data["tables"][t3.PREFIX + "messages"][1]["payload_json"] = t3.encode(
            {
                "id": "b",
                "threadId": t3.THREAD,
                "role": "user",
                "text": "hi",
                "voiceTranscripts": "bad",
            }
        )
    elif bad == "tree_voice":
        data["tables"]["fork_tree_chat_nodes"] = [
            _tree_row(t3.THREAD, "n1", 1, "user", "hi", voice={"status": "bogus"})
        ]
    elif bad == "tree_dup":
        row = _tree_row(t3.THREAD, "n1", 1, "user", "hi")
        data["tables"]["fork_tree_chat_nodes"] = [row, row]
    t3.write(tmp_path, data)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")


def test_t3_archive_unmatched_bracket_and_non_voice_file_link_preserved(
    tmp_path: Path,
) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text=(
            "check array[0]\n"
            "[spec.pdf](t3-context://v1/file/file_doc)\n"
            "[Voice](t3-context://v1/file/file_v1)"
        ),
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "status": "pending",
                "updatedAt": t3.STAMP,
            }
        ],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.events[0].text == (
        "check array[0]\n"
        "[spec.pdf](t3-context://v1/file/file_doc)\n"
        "[Voice message: transcription pending]"
    )


def test_t3_archive_completed_transcript_with_empty_text(tmp_path: Path) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text="",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "status": "completed",
                "text": "空文本兜底转写",
                "updatedAt": t3.STAMP,
            }
        ],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.events[0].text == "空文本兜底转写"


def test_t3_archive_invalid_tree_does_not_block_trace_or_raw(tmp_path: Path) -> None:
    data = t3.fixture()
    data["tables"]["fork_tree_chat_nodes"] = [
        _tree_row(t3.THREAD, "n1", 1, "user", "hi", voice={"status": "bogus"})
    ]
    t3.write(tmp_path, data)
    trace = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="trace")
    assert trace.events[0].text == "问\n?"
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")


def test_direct_native_lookup_ignores_ambiguous_t3_aliases_in_messages(
    tmp_path: Path,
) -> None:
    t3.write(tmp_path, t3.fixture())
    t3.write(tmp_path, t3.fixture("second"))
    plain_codex = (
        '{"type":"response_item","payload":{"type":"message","role":"user",'
        '"content":[{"type":"input_text","text":"exact native"}]}}\n'
    )
    _write_native_codex(tmp_path, uid=t3.NATIVE, data=plain_codex)
    view = agentkit.agent.read_session_view(thread_id=t3.NATIVE, view="messages")
    assert view.provider == "codex"
    assert [e.text for e in view.events] == ["exact native"]
