"""Core tests for simplified Area 3 bookmarks, per-transcript locks, slots, and drain."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import agentkit._slots as slots_mod
from agentkit.agent import FileSessionCursor, FileSessionTarget
from agentkit.memory import (
    AgentKitMemoryError,
    HostConfig,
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


def _claude_msg(text: str) -> bytes:
    row = {"type": "user", "message": {"role": "user", "content": text}}
    return (json.dumps(row, ensure_ascii=False) + "\n").encode()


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

    slot0 = slots_dir / "slot-0.lock"
    slot0.write_bytes(b"")
    os.chmod(slot0, 0o400)
    lease = slots_mod.acquire_slot_blocking(slots_dir, cap=1, poll_interval=0.01)
    try:
        assert lease.slot == 0
        assert (os.lstat(slot0).st_mode & 0o777) == 0o600
    finally:
        lease.release()

    slot0.unlink()
    slot0.symlink_to(tmp_path / "evil")
    lease2 = slots_mod.acquire_slot_blocking(slots_dir, cap=2, poll_interval=0.01)
    try:
        assert lease2.slot == 1
    finally:
        lease2.release()

    with pytest.raises(OSError):
        slots_mod.acquire_slot_blocking(slots_dir, cap=1, poll_interval=0.01)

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

    bm_dir = state / "bookmarks"
    evil = bm_dir / ("f" * 64 + ".json")
    evil.symlink_to(tr)
    with pytest.raises(AgentKitMemoryError, match="symlink"):
        iter_bookmarks(state)
    with pytest.raises(AgentKitMemoryError, match="symlink"):
        drain_all(state, spawn=False, now=100.0)
    evil.unlink()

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
    summary2 = drain_all(state, spawn=False, now=110.0)
    assert summary2["spawned"] == []


def test_write_only_bookmark_is_pruned_after_transcript_deletion(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    state = tmp_path / "state"
    layout = StoreLayout(synced=synced)
    tr = tmp_path / "written-only.jsonl"
    tr.write_bytes(_claude_msg("Ship on Tuesday."))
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


def test_publish_drop_ids_and_restart_preserve_concurrent_writes(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    state = tmp_path / "state"
    layout = StoreLayout(synced=synced)
    tr = tmp_path / "sess.jsonl"
    tr.write_bytes(_claude_msg("one") + _claude_msg("two"))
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

    tr.write_bytes(_claude_msg("fresh"))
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
