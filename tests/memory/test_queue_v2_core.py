"""Core tests for simplified Area 3 bookmarks, per-transcript locks, slots, and drain."""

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
    AgentKitMemoryError,
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    StoreLayout,
    ValidationError,
    drain_all,
    init_v3_pool,
    nudge_organizer,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    capture_batch,
    iter_bookmarks,
    load_bookmark,
    record_target_trigger,
    record_written_item,
    target_key,
)
from agentkit.memory._drain import _drain_transcript, _run_lock_path
from agentkit.memory._locks import _probe_run_lock, _trylock_run, _unlock_and_unlink
from tests.memory._support import host_config


def _cfg(
    synced: Path, state: Path, *, max_concurrency: int = 0, idle: float = 0
) -> HostConfig:
    return host_config(
        state,
        synced=synced,
        extractor={"idle_fallback_seconds": idle, "max_concurrency": max_concurrency},
    )


@pytest.mark.parametrize("stop, now", [(130, 130), (100, 110), (100, 90)])
def test_bookmark_trigger_merge_advance_and_clear(
    tmp_path: Path, stop: float, now: float
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    state = tmp_path / "state"
    layout = StoreLayout(synced=synced)
    tr = tmp_path / "sess.jsonl"
    message = b'{"role":"user","content":"hello"}\n'
    tr.write_bytes(message * 6)

    tgt = FileSessionTarget.from_input(tr)
    k1 = record_target_trigger(
        state, layout, tgt, session="s1", stop_at=100.0, reason="stop", now=100.0
    )
    k2 = record_target_trigger(
        state,
        layout,
        tgt,
        session="s1",
        force_extract=True,
        reason="compact",
        now=110.0,
    )
    assert k1 == k2 == target_key(layout, tgt)
    bm_file = bookmark_path(state, k1)
    bm = load_bookmark(bm_file)
    assert bm is not None
    assert bm.stop_at == 100.0 and bm.force_extract is True and bm.reason == "compact"

    batch = capture_batch(bm_file, bm)
    assert batch is not None
    batch.publish(5, [{"id": "s-1", "summary": "Summary A"}])
    bm2 = load_bookmark(bm_file)
    assert bm2 is not None and isinstance(bm2.cursor, FileSessionCursor)
    assert bm2.cursor.byte_offset == len(message) * 5
    assert "extracted_through_line" not in json.loads(bm_file.read_text())
    assert bm2.extracted_summaries == [{"id": "s-1", "summary": "Summary A"}]
    assert bm2.force_extract is True and bm2.updated_at == 110.0

    batch.publish(6)
    bm_cleared = load_bookmark(bm_file)
    assert (
        bm_cleared is not None
        and bm_cleared.stop_at is None
        and bm_cleared.force_extract is False
    )

    record_target_trigger(
        state, layout, tgt, session="s2", stop_at=stop, force_extract=True, now=now
    )
    batch.publish()
    bm3 = load_bookmark(bm_file)
    assert bm3 is not None and bm3.stop_at == stop and bm3.force_extract is True
    assert bm3.session == "s2" and bm3.updated_at == now


def test_per_transcript_run_lock_and_invalid_key_rejection(tmp_path: Path) -> None:
    state = tmp_path / "state"
    key = "a" * 64
    lp = _run_lock_path(state, key)
    fd = _trylock_run(lp)
    assert fd is not None
    assert _trylock_run(lp) is None
    assert not _probe_run_lock(lp) and lp.exists()
    _unlock_and_unlink(lp, fd)
    assert _probe_run_lock(lp)

    with pytest.raises(ValidationError):
        _drain_transcript("../escape", state_dir=state)


def test_179_182_slots_readonly_repair_and_unusable_slot_fallback(
    tmp_path: Path,
) -> None:
    slots_dir = tmp_path / "slots"
    slots_dir.mkdir(mode=0o700)

    # #182: readonly slot file is safely repaired via FD fchmod to 0o600.
    slot0 = slots_dir / "slot-0.lock"
    slot0.write_bytes(b"")
    os.chmod(slot0, 0o400)
    lease = slots_mod.acquire_slot_blocking(slots_dir, cap=1, poll_interval=0.01)
    try:
        assert lease.slot == 0
        assert (os.lstat(slot0).st_mode & 0o777) == 0o600
    finally:
        lease.release()

    # #179: symlinked/unusable slot-0 is skipped cleanly and slot-1 is acquired!
    slot0.unlink()
    slot0.symlink_to(tmp_path / "evil")
    lease2 = slots_mod.acquire_slot_blocking(slots_dir, cap=2, poll_interval=0.01)
    try:
        assert lease2.slot == 1
    finally:
        lease2.release()

    # If ALL slots are unusable, acquire_slot_blocking raises OSError instead of spinning!
    with pytest.raises(OSError):
        slots_mod.acquire_slot_blocking(slots_dir, cap=1, poll_interval=0.01)

    # cap <= 0 is unlimited (slot=-1, no files created).
    unlim = slots_mod.acquire_slot_blocking(tmp_path / "empty_slots", cap=0)
    assert unlim.slot == -1
    unlim.release()


def test_170_172_iter_bookmarks_and_drain_all_fail_closed_on_symlink_and_single_pass(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    state = tmp_path / "state"
    tr = tmp_path / "live.jsonl"
    tr.write_text(
        json.dumps({"role": "user", "content": "Fact."}) + "\n", encoding="utf-8"
    )
    nudge_organizer(
        synced,
        session="s-ok",
        targets=[FileSessionTarget.from_input(tr)],
        state_dir=state,
        spawn=False,
        now=100.0,
    )

    # #170: symlinked bookmark file raises AgentKitMemoryError (fail-closed) in iter_bookmarks & drain_all!
    bm_dir = state / "bookmarks"
    evil = bm_dir / ("f" * 64 + ".json")
    evil.symlink_to(tr)
    with pytest.raises(AgentKitMemoryError, match="symlink"):
        iter_bookmarks(state)
    with pytest.raises(AgentKitMemoryError, match="symlink"):
        drain_all(state, spawn=False, now=100.0)
    evil.unlink()

    # Single-pass drain_all picks up valid pending bookmark cleanly.
    summary = drain_all(state, spawn=False, now=100.0)
    key = target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr))
    assert summary["spawned"] == [key]
    assert summary["cleaned_bookmarks"] == 0

    out = _drain_transcript(
        key,
        state_dir=state,
        config=_cfg(synced, state),
        runner_override={"fake": lambda _r: OrganizerResult(reply="[]")},
        now_fn=lambda: 100.0,
    )
    assert out.status == "noop"
    # Caught-up transcript is no longer spawned by drain_all.
    summary2 = drain_all(state, spawn=False, now=110.0)
    assert summary2["spawned"] == []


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
        # Some reads end before any write.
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
        self.cfg = _cfg(synced, self.state, idle=600)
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

    def append_during_run(req: OrganizerRequest) -> OrganizerResult:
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
    assert chat.sessions == ["old"]
    assert "first" in chat.prompts[0] and "second" not in chat.prompts[0]
    bm = load_bookmark(bookmark_path(chat.state, chat.key))
    assert (
        bm
        and isinstance(bm.cursor, FileSessionCursor)
        and bm.cursor.byte_offset == len(_message("claude", "first"))
    )
    if notify:
        assert bm.host_config_path == tmp_path / "new.toml" and bm.force_extract
        chat.check(101)
    else:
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
    from agentkit.memory import extract_session

    chat = _Conversation(tmp_path, _message("claude", "initial"))
    monkeypatch.chdir(tmp_path)
    for session in ("manual", "later"):
        path = tmp_path / "manual.jsonl"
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
    from agentkit.memory import extract_session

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
    if notify:
        assert not chat.prompts and chat.due(101)
        chat.check(101)
    assert chat.sessions == ["new" if notify else "old"]
    assert "first" in chat.prompts[0] and "second" in chat.prompts[0]
    assert not chat.due(102)


def test_write_only_bookmark_is_pruned_after_transcript_deletion(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    state = tmp_path / "state"
    layout = StoreLayout(synced=synced)
    tr = tmp_path / "written-only.jsonl"
    tr.write_bytes(_message("claude", "Ship on Tuesday."))
    target = FileSessionTarget.from_input(tr)
    key = target_key(layout, target)
    bm_file = bookmark_path(state, key)

    record_written_item(bm_file, target, item_id="s-1", summary="Ship on Tuesday")
    bm = load_bookmark(bm_file)
    assert bm is not None and bm.request_id == 0 and bm.is_quiet()
    assert bm.claim(bm_file, 100.0) == "skip"
    bm_after_claim = load_bookmark(bm_file)
    assert bm_after_claim is not None and bm_after_claim.stop_at is None
    assert drain_all(state, spawn=False, now=100.0)["cleaned_bookmarks"] == 0
    assert (
        _drain_transcript(key, state_dir=state, config=_cfg(synced, state)).status
        == "noop"
    )
    assert bm_file.exists()

    tr.unlink()
    bm_missing = load_bookmark(bm_file)
    assert bm_missing is not None and not bm_missing.is_quiet()
    summary = drain_all(state, spawn=False, now=110.0)
    assert summary["spawned"] == [] and summary["cleaned_bookmarks"] == 1
    assert not bm_file.exists()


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


def test_publish_drop_ids_and_restart_preserve_concurrent_writes(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    state = tmp_path / "state"
    layout = StoreLayout(synced=synced)
    tr = tmp_path / "sess.jsonl"
    tr.write_bytes(_message("claude", "one") + _message("claude", "two"))
    target = FileSessionTarget.from_input(tr)
    key = record_target_trigger(state, layout, target, force_extract=True, now=100.0)
    bm_file = bookmark_path(state, key)
    bm = load_bookmark(bm_file)
    assert bm is not None

    batch = capture_batch(bm_file, bm)
    assert batch is not None
    batch.publish(1, [{"id": "s-queued", "summary": "Queued card"}])
    record_written_item(bm_file, target, item_id="s-concurrent", summary="Kept write")
    batch.publish(1, drop_ids={"s-queued"})
    bm_after_drop = load_bookmark(bm_file)
    assert bm_after_drop is not None
    assert bm_after_drop.extracted_summaries == [
        {"id": "s-concurrent", "summary": "Kept write"}
    ]
    assert batch.summaries == [{"id": "s-concurrent", "summary": "Kept write"}]
    batch.publish()

    # Rewrite transcript from line 1: old summary is cleared, concurrent write kept.
    tr.write_bytes(_message("claude", "fresh"))
    record_target_trigger(state, layout, target, force_extract=True, now=110.0)
    bm_before_restart = load_bookmark(bm_file)
    assert bm_before_restart is not None
    restart_batch = capture_batch(bm_file, bm_before_restart)
    assert restart_batch is not None
    record_written_item(bm_file, target, item_id="s-fresh-write", summary="Fresh write")
    restart_batch.publish()
    bm_restarted = load_bookmark(bm_file)
    assert bm_restarted is not None
    assert bm_restarted.extracted_summaries == [
        {"id": "s-fresh-write", "summary": "Fresh write"}
    ]
