from __future__ import annotations

from pathlib import Path

import pytest
import test_view_archive_t3 as t3
from test_view_voice_archive import (
    _set_user_message,
    _tree_row,
    _write_native_codex,
)

import agentkit.agent

archive = t3.archive

_PLAIN_CODEX = (
    '{"type":"response_item","payload":{"type":"message","role":"user",'
    '"content":[{"type":"input_text","text":"native question"}]}}\n'
    '{"type":"response_item","payload":{"type":"message","role":"assistant",'
    '"content":[{"type":"output_text","text":"native answer"}]}}\n'
)


def _link_codex(data: dict[str, object]) -> None:
    meta = data["metadata"]
    assert isinstance(meta, dict)
    meta["aliases"] = [["codex", t3.NATIVE]]
    tables = data["tables"]
    assert isinstance(tables, dict)
    tables[t3.PREFIX + "provider_threads"] = [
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
    tables[t3.PREFIX + "run_attempts"] = []
    tables[t3.PREFIX + "subagents"] = []


@pytest.mark.parametrize("with_tree", [False, True])
def test_empty_or_tree_only_t3_archive_preserves_linked_native_dialogue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_tree: bool
) -> None:
    data = t3.fixture()
    _link_codex(data)
    data["tables"][t3.PREFIX + "messages"] = []
    data["tables"][t3.PREFIX + "turn_items"] = []
    if with_tree:
        data["tables"]["fork_tree_chat_nodes"] = [
            _tree_row(
                t3.THREAD,
                "t1",
                1,
                "user",
                "typed note",
                voice={
                    "attachmentId": "att-t1",
                    "fileName": "Voice.wav",
                    "mimeType": "audio/wav",
                    "sizeBytes": 64044,
                    "status": "pending",
                    "updatedAt": t3.STAMP,
                },
            )
        ]
    t3.write(tmp_path, data)
    _write_native_codex(tmp_path, data=_PLAIN_CODEX)
    t3.public_view(
        monkeypatch,
        t3.THREAD,
        {"nativeSessions": [{"provider": "codex", "sessionId": t3.NATIVE}]},
    )

    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.provider == "codex"
    assert [e.text for e in view.events] == ["native question", "native answer"]
    if with_tree:
        assert view.design_tree_markdown is not None
        assert "typed note\n[Voice message: transcription pending]" in (
            view.design_tree_markdown
        )
    else:
        assert view.design_tree_markdown is None


@pytest.mark.parametrize(
    ("status", "label"),
    [
        ("pending", "[Voice message: transcription pending]"),
        ("failed", "[Voice message: transcription failed]"),
    ],
)
def test_two_same_status_recordings_inline_and_detached_both_appear(
    tmp_path: Path, status: str, label: str
) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text="![Voice](t3-context://v1/file/file_v1)",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "contextId": "file_v1",
                "status": status,
                "updatedAt": t3.STAMP,
            },
            {
                "attachmentId": "att-2",
                "fileName": "Voice 2.wav",
                "status": status,
                "updatedAt": t3.STAMP,
            },
        ],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.events[0].text == f"{label}\n{label}"


def test_markdown_code_blocks_and_inline_code_keep_voice_links_literal(
    tmp_path: Path,
) -> None:
    body = (
        "已转写文本\n\n"
        "> ```md\n"
        "> [Voice](t3-context://v1/file/file_v1)\n"
        "> ```\n\n"
        "inline `[Voice](t3-context://v1/file/file_v1)` stays"
    )
    data = t3.fixture()
    _set_user_message(
        data,
        text=body,
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "contextId": "file_v1",
                "status": "completed",
                "text": "已转写文本",
                "updatedAt": t3.STAMP,
            }
        ],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert view.events[0].text == body


def test_longer_closing_fence_restores_pending_voice_substitution(
    tmp_path: Path,
) -> None:
    data = t3.fixture()
    _set_user_message(
        data,
        text="```\nexample\n````\n[Voice](t3-context://v1/file/file_v1)",
        voice_transcripts=[
            {
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "contextId": "file_v1",
                "status": "pending",
                "updatedAt": t3.STAMP,
            }
        ],
    )
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    assert (
        view.events[0].text
        == "```\nexample\n````\n[Voice message: transcription pending]"
    )


def test_mixed_tree_voice_preserves_typed_text_and_normalizes_status(
    tmp_path: Path,
) -> None:
    data = t3.fixture()
    data["tables"]["fork_tree_chat_nodes"] = [
        _tree_row(
            t3.THREAD,
            "m1",
            1,
            "user",
            "typed prefix",
            voice={
                "attachmentId": "att-1",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "failed",
                "updatedAt": t3.STAMP,
            },
        ),
        _tree_row(
            t3.THREAD,
            "m2",
            2,
            "user",
            "typed prefix\n\n转写完成内容",
            voice={
                "attachmentId": "att-2",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "completed",
                "updatedAt": t3.STAMP,
            },
        ),
        _tree_row(
            t3.THREAD,
            "m3",
            3,
            "user",
            "[Voice message: transcription pending]",
            voice={
                "attachmentId": "att-3",
                "fileName": "Voice.wav",
                "mimeType": "audio/wav",
                "sizeBytes": 64044,
                "status": "failed",
                "updatedAt": t3.STAMP,
            },
        ),
    ]
    t3.write(tmp_path, data)
    view = agentkit.agent.read_session_view(thread_id=t3.THREAD, view="messages")
    tree = view.design_tree_markdown
    assert tree is not None
    assert (
        "### User `m1`\n\ntyped prefix\n[Voice message: transcription failed]" in tree
    )
    assert "### User `m2`\n\ntyped prefix\n\n转写完成内容" in tree
    assert "### User `m3`\n\n[Voice message: transcription failed]" in tree
    assert "[Voice message: transcription pending]" not in tree
