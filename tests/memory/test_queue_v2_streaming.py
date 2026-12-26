"""Streaming, cursor advance, rewrite recovery, and slot-wait tests for Area 3 drain."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import agentkit._slots as slots_mod
from agentkit.agent import FileSessionCursor, FileSessionTarget
from agentkit.agent import _session_stream_file as stream
from agentkit.memory import (
    OrganizerRequest,
    OrganizerResult,
    Pool,
    drain_all,
    extract_session,
    init_v3_pool,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    load_bookmark,
    record_target_trigger,
    record_written_item,
    target_key,
)
from agentkit.memory._drain import _drain_transcript
from tests.memory._support import host_config


def _message(provider: str, text: str) -> bytes:
    row = {
        "claude": {"type": "user", "message": {"role": "user", "content": text}},
        "codex": {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        },
        "agy": {"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": text},
    }[provider]
    return (json.dumps(row, ensure_ascii=False) + "\n").encode()


@contextmanager
def _changing_file() -> Generator[None]:
    """Answer as if the file changed during each read."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stream, "read_answer", lambda _: None)
        yield


def test_reader_notices_a_write_mid_read(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    path.write_bytes(_message("claude", "first") + b"\n" * 5_000_000)
    is_done = threading.Event()

    def change() -> None:
        step = path.stat().st_mtime_ns
        while not is_done.is_set():
            step += 1
            os.utime(path, ns=(step, step))

    writer = threading.Thread(target=change)
    writer.start()
    try:
        read = FileSessionTarget.from_input(path).read
        assert any(read() is None for _ in range(50))
    finally:
        is_done.set()
        writer.join()


class _Conversation:
    def __init__(self, root: Path, data: bytes):
        synced = root / "synced"
        init_v3_pool(synced, Pool.SYNCED)
        self.state = root / "state"
        self.cfg = host_config(
            self.state,
            synced=synced,
            extractor={"idle_fallback_seconds": 600, "max_concurrency": 0},
        )
        self.path = root / "transcript_full.jsonl"
        self.path.write_bytes(data)
        self.target = FileSessionTarget.from_input(self.path)
        self.key = record_target_trigger(
            self.state,
            self.cfg.paths.layout,
            self.target,
            session="old",
            force_extract=True,
            now=100,
        )
        self.prompts: list[str] = []
        self.sessions: list[str | None] = []

    def append(self, data: bytes) -> None:
        with self.path.open("ab") as f:
            f.write(data)

    def _run(self, req: OrganizerRequest) -> OrganizerResult:
        self.sessions.append(req.session)
        self.prompts.append(req.prompt.split("[NEW CONTENT TO EXTRACT]")[-1])
        return OrganizerResult(reply="[]")

    def check(self, now: float = 100) -> None:
        result = _drain_transcript(
            self.key,
            state_dir=self.state,
            config=self.cfg,
            runner_override={"fake": self._run},
            now_fn=lambda: now,
        )
        assert result.status == "noop"

    def due(self, now: float) -> bool:
        return self.key in drain_all(self.state, spawn=False, now=now)["spawned"]


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
def test_recheck_only_unprocessed_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    ask = stream.read_answer
    reads: list[str] = []

    def observe(request: Mapping[str, Any]) -> Any:
        reads.append(request["op"])
        return ask(request)

    monkeypatch.setattr(stream, "read_answer", observe)

    chat = _Conversation(tmp_path, _message(provider, "old 消息" * 300) * 8)
    chat.check()
    assert len(chat.prompts) == 1
    record_target_trigger(
        chat.state, chat.cfg.paths.layout, chat.target, stop_at=101, now=101
    )
    for text in ("first", "second", "third", "fourth"):
        chat.append(_message(provider, text))
        reads.clear()
        chat.check(102)
        assert reads == ["unread_work"]
        assert len(chat.prompts) == 1
    reads.clear()
    chat.check(701)
    assert len(chat.prompts) == 2 and len(reads) == 1
    assert "[L9]" in chat.prompts[-1] and "[L12]" in chat.prompts[-1]
    assert "old" not in chat.prompts[-1]


@pytest.mark.parametrize("change", ["replace", "shorten", "middle"])
def test_rewritten_transcript_restarts_then_resumes(
    tmp_path: Path, change: str
) -> None:
    old = _message("claude", "old")
    new = _message("claude", "new")
    chat = _Conversation(tmp_path, old * 3)
    chat.check()
    path = tmp_path / "new" if change == "replace" else chat.path
    path.write_bytes(new if change == "shorten" else old + new + old)
    if change == "replace":
        path.replace(chat.path)
    for _ in range(2):
        record_target_trigger(
            chat.state, chat.cfg.paths.layout, chat.target, force_extract=True
        )
        chat.check()
    assert len(chat.prompts) == 2
    assert "[L1]" in chat.prompts[-1] and "new" in chat.prompts[-1]


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
@pytest.mark.parametrize("first", [True, False])
def test_force_waits_for_the_last_newline_without_another_hook(
    tmp_path: Path, provider: str, first: bool
) -> None:
    prefix = _message(provider, "first") if first else b""
    chat = _Conversation(tmp_path, prefix + _message(provider, "second")[:-1])
    chat.check()
    assert len(chat.prompts) == int(first)
    if first:
        assert "first" in chat.prompts[0] and "second" not in chat.prompts[0]
    assert not chat.due(100)
    chat.append(b"\n")
    assert chat.due(101)
    chat.check(101)
    assert len(chat.prompts) == int(first) + 1
    assert "second" in chat.prompts[-1] and "first" not in chat.prompts[-1]
    assert not chat.due(102)


@pytest.mark.parametrize("notify", [True, False])
def test_late_append_during_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, notify: bool
) -> None:
    chat = _Conversation(tmp_path, _message("claude", "first"))

    run = chat._run
    appended = False

    def append_during_run(req: OrganizerRequest) -> OrganizerResult:
        nonlocal appended
        if not appended:
            appended = True
            chat.append(_message("claude", "second"))
            if notify:
                record_target_trigger(
                    chat.state,
                    chat.cfg.paths.layout,
                    chat.target,
                    session="new",
                    host_config=tmp_path / "new.toml",
                    force_extract=True,
                    now=99,
                )
        assert (
            _drain_transcript(chat.key, state_dir=chat.state, config=chat.cfg).status
            == "busy"
        )
        return run(req)

    with monkeypatch.context() as patch:
        patch.setattr(chat, "_run", append_during_run)
        chat.check()
    assert "first" in chat.prompts[0] and "second" not in chat.prompts[0]
    bm = load_bookmark(bookmark_path(chat.state, chat.key))
    assert bm and isinstance(bm.cursor, FileSessionCursor)
    if notify:
        assert bm.host_config_path == tmp_path / "new.toml" and not bm.force_extract
        assert bm.cursor.byte_offset == len(
            _message("claude", "first") + _message("claude", "second")
        )
    else:
        assert chat.sessions == ["old"]
        assert bm.cursor.byte_offset == len(_message("claude", "first"))
        assert not chat.due(101)
        chat.check(700)
        assert len(chat.prompts) == 1
        chat.check(701)
    assert chat.sessions == ["old", "new" if notify else "old"]
    assert "second" in chat.prompts[1] and "first" not in chat.prompts[1]
    assert not chat.due(702)


def test_no_acknowledgement_for_an_unstable_read(tmp_path: Path) -> None:
    chat = _Conversation(tmp_path, _message("codex", "first"))
    bookmark = bookmark_path(chat.state, chat.key)
    before = bookmark.read_bytes()
    with _changing_file():
        chat.check()
    assert not chat.prompts and bookmark.read_bytes() == before
    chat.append(_message("codex", "second"))
    chat.check()
    assert len(chat.prompts) == 1
    assert "first" in chat.prompts[0] and "second" in chat.prompts[0]


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
def test_legacy_line_count_cannot_hide_an_append_before_upgrade(
    tmp_path: Path, provider: str
) -> None:
    chat = _Conversation(tmp_path, _message(provider, "first\u2028part"))
    bookmark = bookmark_path(chat.state, chat.key)
    bookmark.write_text(
        json.dumps(
            {
                "path": str(chat.path),
                "synced": str(tmp_path / "synced"),
                "stop_at": 100,
                "extracted_through_line": len(chat.path.read_text().splitlines()),
            }
        )
    )
    chat.append(_message(provider, "new"))
    record_target_trigger(
        chat.state, chat.cfg.paths.layout, chat.target, stop_at=100, now=100
    )
    chat.check()
    assert not chat.prompts
    chat.check(700)
    assert len(chat.prompts) == 1 and "[L2]" in chat.prompts[0]
    assert "new" in chat.prompts[0]


def test_cleanup_keeps_the_publishers_lock(tmp_path: Path) -> None:
    chat = _Conversation(tmp_path, _message("claude", "first"))
    lock = bookmark_path(chat.state, chat.key).with_suffix(".lock")
    original = lock.stat()
    chat.path.unlink()
    assert drain_all(chat.state, spawn=False)["cleaned_bookmarks"] == 1
    assert os.path.samestat(original, lock.stat())


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
def test_upgrade_replays_replacement_once(tmp_path: Path, provider: str) -> None:
    chat = _Conversation(tmp_path, _message(provider, "old"))
    path = bookmark_path(chat.state, chat.key)
    path.write_text(json.dumps({"path": str(chat.path), "extracted_through_line": 1}))
    chat.path.write_bytes(_message(provider, "replacement"))
    for _ in range(2):
        record_target_trigger(
            chat.state, chat.cfg.paths.layout, chat.target, force_extract=True
        )
        chat.check()
    assert len(chat.prompts) == 1 and "replacement" in chat.prompts[0]


def test_manual_extraction_updates_the_next_scheduled_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = _Conversation(tmp_path, _message("claude", "initial"))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "manual.jsonl"
    for session in ("manual", "later"):
        with path.open("ab") as out:
            out.write(_message("claude", session))
        extract_session(
            Path("synced"),
            None,
            targets=[FileSessionTarget.from_input(path)],
            session=session,
            state_dir=chat.state,
            config=chat.cfg,
            runner_override={"fake": chat._run},
            host_config=Path(session + ".toml"),
        )
    monkeypatch.chdir(chat.state)
    key = target_key(chat.cfg.paths.layout, FileSessionTarget.from_input(path))
    bm = load_bookmark(bookmark_path(chat.state, key))
    assert bm and bm.layout == chat.cfg.paths.layout
    assert bm.session == "later" and bm.host_config_path == tmp_path / "later.toml"
    with path.open("ab") as out:
        out.write(_message("claude", "automatic"))
    chat.key = key
    chat.check()
    chat.check(701)
    assert chat.sessions == ["manual", "later", "later"]
    assert "automatic" in chat.prompts[-1]


def test_first_manual_read_interrupted_by_a_write_is_retried(tmp_path: Path) -> None:
    chat = _Conversation(tmp_path, _message("claude", "initial"))
    path = tmp_path / "manual.jsonl"
    path.write_bytes(_message("claude", "first"))
    with _changing_file():
        extract_session(
            tmp_path / "synced",
            None,
            targets=[FileSessionTarget.from_input(path)],
            session="manual",
            state_dir=chat.state,
            config=chat.cfg,
            runner_override={"fake": chat._run},
        )
    assert not chat.prompts
    with path.open("ab") as out:
        out.write(_message("claude", "second"))
    chat.key = target_key(chat.cfg.paths.layout, FileSessionTarget.from_input(path))
    assert chat.due(101)
    chat.check(101)
    assert len(chat.prompts) == 1
    assert "first" in chat.prompts[0] and "second" in chat.prompts[0]


@pytest.mark.parametrize("notify", [True, False])
def test_waiting_drainer_opens_the_transcript_only_after_getting_a_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, notify: bool
) -> None:
    chat = _Conversation(tmp_path, _message("claude", "first"))
    opened = []
    ask = stream.read_answer

    def observe(request: Mapping[str, Any]) -> Any:
        opened.append(request["path"])
        return ask(request)

    def acquire(*args: Any, **kwargs: Any) -> slots_mod.SlotLease:
        assert not opened
        chat.append(_message("claude", "second"))
        if notify:
            record_target_trigger(
                chat.state,
                chat.cfg.paths.layout,
                chat.target,
                session="new",
                force_extract=True,
            )
        return slots_mod.acquire_slot_blocking(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(stream, "read_answer", observe)
        patch.setattr("agentkit.memory._drain.acquire_slot_blocking", acquire)
        chat.check()
    assert opened
    assert chat.sessions == ["new" if notify else "old"]
    assert len(chat.prompts) == 1
    assert "first" in chat.prompts[0] and "second" in chat.prompts[0]
    assert not chat.due(101)


def test_concurrent_write_summary_survives_in_progress_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = _Conversation(tmp_path, _message("claude", "first"))
    bm_file = bookmark_path(chat.state, chat.key)
    seen_full_prompts: list[str] = []

    def run_during_write(req: OrganizerRequest) -> OrganizerResult:
        seen_full_prompts.append(req.prompt)
        if len(seen_full_prompts) == 1:
            record_written_item(
                bm_file, chat.target, item_id="s-written", summary="Ship on Tuesday"
            )
        return OrganizerResult(reply="[]")

    monkeypatch.setattr(chat, "_run", run_during_write)
    chat.check()
    bm = load_bookmark(bm_file)
    assert bm is not None
    assert bm.extracted_summaries == [{"id": "s-written", "summary": "Ship on Tuesday"}]

    chat.append(_message("claude", "second"))
    record_target_trigger(
        chat.state, chat.cfg.paths.layout, chat.target, force_extract=True
    )
    chat.check(101)
    assert len(seen_full_prompts) == 2
    assert "s-written: Ship on Tuesday" in seen_full_prompts[1]


def test_write_during_slot_wait_is_visible_to_current_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = _Conversation(tmp_path, _message("claude", "first"))
    bm_file = bookmark_path(chat.state, chat.key)
    seen_full_prompts: list[str] = []

    def acquire(*args: Any, **kwargs: Any) -> slots_mod.SlotLease:
        record_written_item(
            bm_file, chat.target, item_id="s-slot", summary="Written during slot wait"
        )
        return slots_mod.acquire_slot_blocking(*args, **kwargs)

    def run(req: OrganizerRequest) -> OrganizerResult:
        seen_full_prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    with monkeypatch.context() as patch:
        patch.setattr("agentkit.memory._drain.acquire_slot_blocking", acquire)
        patch.setattr(chat, "_run", run)
        chat.check()

    assert len(seen_full_prompts) == 1
    assert "s-slot: Written during slot wait" in seen_full_prompts[0]
    bm = load_bookmark(bm_file)
    assert bm is not None
    assert bm.extracted_summaries == [
        {"id": "s-slot", "summary": "Written during slot wait"}
    ]
