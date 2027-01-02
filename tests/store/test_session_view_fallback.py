from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import (
    PACK_AGY,
    PACK_CLAUDE,
    PACK_CODEX,
    PACK_NATIVE,
    T3_NATIVE,
    T3_THREAD,
    t3_encode,
    t3_fixture,
    t3_public_view,
    t3_write,
)

from agentkit._source_hash import full_excerpt_sha256
from agentkit.agent import SessionViewError, read_session_view
from agentkit.agent._view_archive_config import (
    ARCHIVE_CACHE_DIR_ENV,
    ARCHIVE_CACHE_MAX_BYTES_ENV,
    ARCHIVE_DIR_ENV,
    ARCHIVE_INDEX_ENV,
    ArchiveConfig,
)
from agentkit.agent._view_archive_t3 import read_t3_archive
from agentkit.memory import resolve_source
from agentkit.store import (
    JSONL_TRANSCRIPT_CONTENT_TYPE,
    T3_ARCHIVE_CONTENT_TYPE,
    T3_TRANSCRIPT_CONTENT_TYPE,
    StoreClient,
    StoreError,
    decode_stored_transcript,
    write_client_config,
)

LEGACY = (t3_encode(t3_fixture()) + "\n").encode()
MODERN = json.dumps(
    {
        "thread": {"threadId": T3_THREAD},
        "items": [
            {
                "position": 0,
                "itemId": "i",
                "kind": "user",
                "text": "new",
                "finalized": True,
            }
        ],
    }
).encode()

Put = Callable[[str, bytes, str], object]


@pytest.fixture
def put(
    running_server: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Put:
    """Connect a machine without local sessions to a store, and return its upload."""
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in (
        ARCHIVE_DIR_ENV,
        ARCHIVE_INDEX_ENV,
        ARCHIVE_CACHE_DIR_ENV,
        ARCHIVE_CACHE_MAX_BYTES_ENV,
        "T3CODE_BASE_DIR",
        "T3CODE_HOME",
    ):
        monkeypatch.delenv(var, raising=False)
    config = tmp_path / "store.json"
    write_client_config(config, running_server["url"], running_server["alice"])
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(config))
    running_server["server"].max_bytes = 1 << 20
    client = StoreClient.from_config()
    t3_public_view(monkeypatch, "another thread", {})
    return lambda alias, data, content_type: client.upsert_bytes_by_aliases(
        [alias], data, content_type=content_type
    )


@pytest.mark.parametrize("view", ["messages", "trace", "activity"])
def test_legacy_thread_reads_like_the_archive(tmp_path: Path, view: Any) -> None:
    raw = t3_write(tmp_path, t3_fixture())
    config = ArchiveConfig(
        archive_dir=None, archive_index=tmp_path / "index.tsv", pack_dir=tmp_path
    )
    archived = read_t3_archive(config, T3_THREAD, view=view, limit=2)
    assert archived is not None
    stored = decode_stored_transcript(raw, T3_ARCHIVE_CONTENT_TYPE, view=view, limit=2)
    assert stored == archived.view and stored.events


@pytest.mark.parametrize(
    "data",
    [
        b"{",
        b"[]",
        b"{}",
        MODERN,
        LEGACY.replace(b"t3thread1", b"t3thread2"),
        (t3_encode({**t3_fixture(), "version": 0}) + "\n").encode(),
        (t3_encode({**t3_fixture(), "version": -1}) + "\n").encode(),
        (t3_encode({**t3_fixture(), "version": "1"}) + "\n").encode(),
        (t3_encode({**t3_fixture(), "version": True}) + "\n").encode(),
        (t3_encode({**t3_fixture(), "version": 1.5}) + "\n").encode(),
    ],
)
def test_other_content_is_not_a_legacy_thread(data: bytes) -> None:
    with pytest.raises(SessionViewError, match="t3thread1"):
        decode_stored_transcript(data, T3_ARCHIVE_CONTENT_TYPE)


def test_lines_of_a_stored_thread_are_refused() -> None:
    with pytest.raises(StoreError, match="no lines"):
        decode_stored_transcript(MODERN, T3_TRANSCRIPT_CONTENT_TYPE, start_line=2)


def test_memory_source_in_a_legacy_thread(put: Put) -> None:
    put(f"t3thread1:{T3_THREAD}", LEGACY, T3_ARCHIVE_CONTENT_TYPE)
    command = "Tool: command_execution(command=pwd)"
    for anchor, text in (
        ("item:2", command),
        ("pos:1-2", f"{command}\nAssistant: ok"),
    ):
        sha = full_excerpt_sha256(text)[:12]
        found = resolve_source(f"t3:{T3_THREAD}#{anchor}#sha:{sha}")
        assert (found.verified, found.excerpt) == (True, text)
        assert found.resolved_path == f"store:t3thread1:{T3_THREAD}"
    past_end = resolve_source(f"t3:{T3_THREAD}#pos:1-3#sha:{'0' * 12}")
    assert past_end.reason == "excerpt_not_in_store"


def test_missing_thread_is_read_from_the_store(put: Put) -> None:
    put(f"t3thread1:{T3_THREAD}", LEGACY, T3_ARCHIVE_CONTENT_TYPE)
    view = read_session_view(thread_id=T3_THREAD, view="messages")
    assert [ev.text for ev in view.events] == ["问\n?", "ok"]
    put(f"t3-trace:{T3_THREAD}", MODERN, T3_TRANSCRIPT_CONTENT_TYPE)
    view = read_session_view(thread_id=T3_THREAD, view="messages")
    assert [ev.text for ev in view.events] == ["new"]
    with pytest.raises(SessionViewError) as error:
        read_session_view(thread_id="unknown")
    assert "store" not in str(error.value)


def test_missing_native_session_is_read_from_the_store(
    put: Put, tmp_path: Path
) -> None:
    data = PACK_CLAUDE.encode()
    put(f"native-trace:{PACK_NATIVE}", data, JSONL_TRANSCRIPT_CONTENT_TYPE)
    by_id = read_session_view(thread_id=PACK_NATIVE)
    assert [ev.text for ev in by_id.events] == ["ask", "reply"]
    project = tmp_path / ".claude" / "projects" / "p"
    by_path = read_session_view(path=project / f"{PACK_NATIVE}.jsonl", start_line=2)
    assert [ev.text for ev in by_path.events] == ["reply"]
    child = project / PACK_NATIVE / "subagents" / "agent-1.jsonl"
    with pytest.raises(SessionViewError):
        read_session_view(path=child)


def test_pruned_thread_is_read_from_the_store(
    put: Put, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = [{"provider": "claude", "sessionId": T3_NATIVE}]
    t3_public_view(monkeypatch, T3_THREAD, {"nativeSessions": refs})
    with pytest.raises(SessionViewError, match=T3_NATIVE):
        read_session_view(thread_id=T3_THREAD)
    put(f"claude:{T3_NATIVE}", PACK_CLAUDE.encode(), JSONL_TRANSCRIPT_CONTENT_TYPE)
    view = read_session_view(thread_id=T3_THREAD)
    assert [ev.text for ev in view.events] == ["ask", "reply"]
    put(f"t3thread1:{T3_THREAD}", LEGACY, T3_ARCHIVE_CONTENT_TYPE)
    assert read_session_view(thread_id=T3_THREAD).provider == "t3"


def test_configured_archive_is_used_instead_of_the_store(
    put: Put, tmp_path: Path
) -> None:
    put(f"t3thread1:{T3_THREAD}", LEGACY, T3_ARCHIVE_CONTENT_TYPE)
    index = tmp_path / "index.tsv"
    index.write_text("")
    with pytest.raises(SessionViewError):
        read_session_view(thread_id=T3_THREAD, archive_index=index)


def test_store_failure_is_reported(put: Put, tmp_path: Path) -> None:
    write_client_config(tmp_path / "store.json", "http://127.0.0.1:9", "wrong")
    with pytest.raises(SessionViewError, match="could not read the artifact store"):
        read_session_view(thread_id=T3_THREAD)


def test_pruned_thread_rejects_wrong_native_provider(
    put: Put, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    refs = [{"provider": "claude", "sessionId": T3_NATIVE}]
    t3_public_view(monkeypatch, T3_THREAD, {"nativeSessions": refs})
    put(f"native-trace:{T3_NATIVE}", PACK_CODEX.encode(), JSONL_TRANSCRIPT_CONTENT_TYPE)
    with pytest.raises(SessionViewError, match=T3_NATIVE):
        read_session_view(thread_id=T3_THREAD)

    claude_path = tmp_path / ".claude" / "projects" / "p" / f"{T3_NATIVE}.jsonl"
    with pytest.raises(SessionViewError):
        read_session_view(path=claude_path)
    with pytest.raises(SessionViewError):
        read_session_view(path=claude_path, start_line=5)

    put(f"claude:{T3_NATIVE}", PACK_CODEX.encode(), JSONL_TRANSCRIPT_CONTENT_TYPE)
    with pytest.raises(SessionViewError, match=T3_NATIVE):
        read_session_view(thread_id=T3_THREAD)

    put(f"claude:{T3_NATIVE}", PACK_CLAUDE.encode(), JSONL_TRANSCRIPT_CONTENT_TYPE)
    view = read_session_view(thread_id=T3_THREAD)
    assert view.provider == "claude"
    assert [ev.text for ev in view.events] == ["ask", "reply"]

    by_path = read_session_view(path=claude_path, start_line=5)
    assert by_path.events == () and by_path.total_lines == 2

    agy_refs = [{"provider": "antigravity", "sessionId": PACK_NATIVE}]
    t3_public_view(monkeypatch, T3_THREAD, {"nativeSessions": agy_refs})
    put(f"native-trace:{PACK_NATIVE}", PACK_AGY.encode(), JSONL_TRANSCRIPT_CONTENT_TYPE)
    agy_view = read_session_view(thread_id=T3_THREAD)
    assert agy_view.provider == "agy"
    assert [ev.text for ev in agy_view.events] == ["ask", "reply"]


def test_mismatched_t3_alias_is_ignored(
    put: Put, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_modern = json.dumps(
        {
            "thread": {"threadId": "other-thread"},
            "items": [
                {
                    "position": 0,
                    "itemId": "o",
                    "kind": "user",
                    "text": "wrong",
                    "finalized": True,
                }
            ],
        }
    ).encode()
    other_legacy = (t3_encode(t3_fixture("other-thread")) + "\n").encode()
    put(f"t3-trace:{T3_THREAD}", other_modern, T3_TRANSCRIPT_CONTENT_TYPE)
    put(f"t3thread1:{T3_THREAD}", other_legacy, T3_ARCHIVE_CONTENT_TYPE)

    t3_public_view(monkeypatch, T3_THREAD, {"empty": True})
    live_empty = read_session_view(thread_id=T3_THREAD)
    assert live_empty.source == "t3" and not live_empty.events

    t3_public_view(monkeypatch, "another thread", {})
    with pytest.raises(SessionViewError):
        read_session_view(thread_id=T3_THREAD)

    put(f"t3thread1:{T3_THREAD}", LEGACY, T3_ARCHIVE_CONTENT_TYPE)
    view = read_session_view(thread_id=T3_THREAD, view="messages")
    assert view.provider == "t3"
    assert [ev.text for ev in view.events] == ["问\n?", "ok"]


def test_memory_source_checks_digest_across_t3_aliases(put: Put) -> None:
    newer = json.dumps(
        {
            "thread": {"threadId": T3_THREAD},
            "items": [
                {
                    "position": 0,
                    "itemId": "0",
                    "kind": "user",
                    "text": "zero",
                    "finalized": True,
                },
                {
                    "position": 1,
                    "itemId": "1",
                    "kind": "user",
                    "text": "rewritten one",
                    "finalized": True,
                },
                {
                    "position": 2,
                    "itemId": "2",
                    "kind": "assistant",
                    "text": "rewritten two",
                    "finalized": True,
                },
            ],
        }
    ).encode()
    put(f"t3-trace:{T3_THREAD}", newer, T3_TRANSCRIPT_CONTENT_TYPE)
    put(f"t3thread1:{T3_THREAD}", LEGACY, T3_ARCHIVE_CONTENT_TYPE)

    text = "Tool: command_execution(command=pwd)\nAssistant: ok"
    sha = full_excerpt_sha256(text)[:12]
    found = resolve_source(f"t3:{T3_THREAD}#pos:1-2#sha:{sha}")
    assert (found.verified, found.excerpt) == (True, text)
    assert found.resolved_path == f"store:t3thread1:{T3_THREAD}"

    mismatch = resolve_source(f"t3:{T3_THREAD}#pos:1-2#sha:{'0' * 12}")
    assert (mismatch.verified, mismatch.reason) == (False, "digest_mismatch")
