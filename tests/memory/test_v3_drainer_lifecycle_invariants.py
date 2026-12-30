"""Regression and boundary tests for drainer wakeups, buffer flush backoff, conflict-only replay, and freshness sizing."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit._slots import acquire_slot_blocking
from agentkit.agent import FileSessionCursor, FileSessionTarget
from agentkit.memory import (
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    StoreLayout,
    check_read_freshness,
    drain_all,
    format_read_freshness,
    handle_agentkit_hook_payload,
    init_v3_pool,
    load_routing,
    read_item,
    replay_session,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    load_bookmark,
    record_target_trigger,
)
from agentkit.memory._compactor_scheduler import load_compactor_state
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._locks import _unlock_and_unlink
from agentkit.memory._replay import fits_hook_reply
from agentkit.memory._session_state import (
    PendingPost,
    SessionDelivery,
    _load_session_state,
    _locked_session,
    _session_path,
)
from agentkit.memory._spawn import _try_spawn_drainer
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import (
    SMALL_DRAWERS,
    append_a1,
    compact,
    host_config,
    synced_id,
    write_item,
    write_user_turn,
)

_SLICE_LIMIT = "agentkit.memory._compactor_slice.MAX_INPUT_TOKENS"


def _jsonl_msg(text: str) -> bytes:
    row = {"type": "user", "message": {"role": "user", "content": text}}
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


def test_trigger_during_slot_wait_is_not_stranded(tmp_path: Path) -> None:
    """A forced trigger arriving while a worker holds run_lock in slot-wait must be processed by that worker."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    cfg = host_config(
        state,
        synced=synced,
        extractor={
            "delta_tokens_threshold": 30_000,
            "idle_fallback_seconds": 600.0,
            "max_concurrency": 1,
        },
    )
    tr = write_user_turn(tmp_path / "slot_race.jsonl", "Small initial note.")
    target = FileSessionTarget.from_input(tr)
    key = record_target_trigger(
        state,
        layout,
        target,
        session="s-stop",
        stop_at=100.0,
        force_extract=False,
        now=100.0,
    )

    # Occupy the sole concurrency slot so the drainer blocks in acquire_slot_blocking while holding run_lock.
    slot_lease = acquire_slot_blocking(state / "slots", cap=1, poll_interval=0.01)
    seen_sessions: list[str | None] = []
    seen_prompts: list[str] = []
    outcomes: list[Any] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        seen_sessions.append(req.session)
        seen_prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    def worker() -> None:
        outcomes.append(
            _drain_transcript(
                key,
                state_dir=state,
                config=cfg,
                runner_override={"fake": runner},
                now_fn=lambda: 105.0,
                slot_poll_interval=0.01,
            )
        )

    th = threading.Thread(target=worker)
    th.start()
    try:
        # Wait until the worker holds run_lock (so _try_spawn_drainer refuses to spawn a second worker).
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            spawned, _ = _try_spawn_drainer(key, state, profile=None, now=105.0)
            if not spawned:
                break
            time.sleep(0.01)
        else:
            pytest.fail("drainer did not acquire run_lock in time")

        with tr.open("ab") as fh:
            fh.write(_jsonl_msg("Urgent post-compact fact."))
        record_target_trigger(
            state,
            layout,
            target,
            session="s-compact",
            force_extract=True,
            now=106.0,
        )
        # Confirm second worker is suppressed because run_lock is held.
        assert _try_spawn_drainer(key, state, profile=None, now=106.0) == (False, None)
    finally:
        slot_lease.release()

    th.join(timeout=5.0)
    assert not th.is_alive()
    assert len(outcomes) == 1 and outcomes[0].status == "noop"
    assert seen_sessions == ["s-compact"]
    assert len(seen_prompts) == 1
    assert "Urgent post-compact fact." in seen_prompts[0]
    bm = load_bookmark(bookmark_path(state, key))
    assert bm is not None and bm.force_extract is False and bm.request_id == 2
    assert drain_all(state, spawn=False, now=107.0)["spawned"] == []


def test_trigger_during_extraction_loops_and_preserves_earlier_created_ids(
    tmp_path: Path,
) -> None:
    """A trigger arriving mid-extraction must be drained before releasing run_lock without losing pass-1 results."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    cfg = host_config(
        state,
        synced=synced,
        extractor={"idle_fallback_seconds": 600.0, "max_concurrency": 0},
    )
    tr = tmp_path / "mid_extract.jsonl"
    tr.write_bytes(_jsonl_msg("Use explicit timeouts on all HTTP clients."))
    target = FileSessionTarget.from_input(tr)
    key = record_target_trigger(
        state, layout, target, session="s-1", force_extract=True, now=100.0
    )

    seen_sessions: list[str | None] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        seen_sessions.append(req.session)
        if len(seen_sessions) == 1:
            assert _try_spawn_drainer(key, state, profile=None, now=101.0) == (
                False,
                None,
            )
            with tr.open("ab") as fh:
                fh.write(_jsonl_msg("Second fact appended mid-extraction."))
            record_target_trigger(
                state, layout, target, session="s-2", force_extract=True, now=101.0
            )
            assert _try_spawn_drainer(key, state, profile=None, now=101.0) == (
                False,
                None,
            )
            draft = [
                {
                    "pool": "synced",
                    "keywords": "http, timeout",
                    "summary": "Always set explicit HTTP client timeouts.",
                    "body": "Set explicit timeouts on all HTTP clients.",
                    "evidence": [
                        {
                            "line_start": 1,
                            "line_end": 1,
                            "quote": "Use explicit timeouts on all HTTP clients.",
                        }
                    ],
                    "revises": [],
                }
            ]
            return OrganizerResult(reply=json.dumps(draft))
        return OrganizerResult(reply="[]")

    out = _drain_transcript(
        key,
        state_dir=state,
        config=cfg,
        runner_override={"fake": runner},
        now_fn=lambda: 102.0,
    )
    assert out.status == "applied"
    assert len(out.created_ids) == 1
    assert out.windows_processed == 2
    assert seen_sessions == ["s-1", "s-2"]
    bm = load_bookmark(bookmark_path(state, key))
    assert bm is not None and bm.force_extract is False and bm.request_id == 2
    assert isinstance(bm.cursor, FileSessionCursor)
    assert bm.cursor.byte_offset == tr.stat().st_size
    assert drain_all(state, spawn=False, now=103.0)["spawned"] == []


def test_trigger_during_capture_read_and_lock_release_race_are_not_stranded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Triggers arriving mid-capture_batch or just before run_lock unlink are handled without stranding."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    cfg = host_config(
        state,
        synced=synced,
        extractor={"idle_fallback_seconds": 600.0, "max_concurrency": 0},
    )
    tr = tmp_path / "race.jsonl"
    tr.write_bytes(_jsonl_msg("First line."))
    target = FileSessionTarget.from_input(tr)
    key = record_target_trigger(
        state, layout, target, session="s-init", force_extract=True, now=100.0
    )

    seen_sessions: list[str | None] = []
    seen_prompts: list[str] = []

    def runner(req: OrganizerRequest) -> OrganizerResult:
        seen_sessions.append(req.session)
        seen_prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    # 1. Inject a new trigger mid-read inside capture_batch so capture_batch returns None on request_id mismatch.
    real_capture = __import__(
        "agentkit.memory._bookmarks", fromlist=["capture_batch"]
    ).capture_batch
    bumped_capture = False

    def racing_capture(bm_file: Path, bm: Any, *, threshold: int = 0) -> Any:
        nonlocal bumped_capture
        if not bumped_capture:
            bumped_capture = True
            with tr.open("ab") as fh:
                fh.write(_jsonl_msg("Mid-read line."))
            record_target_trigger(
                state,
                layout,
                target,
                session="s-midread",
                force_extract=True,
                now=101.0,
            )
        return real_capture(bm_file, bm, threshold=threshold)

    # 2. Inject a trigger right before the first _unlock_and_unlink while run_lock is still held.
    bumped_unlock = False

    def racing_unlock(lock_path: Path, fd: int) -> None:
        nonlocal bumped_unlock
        if not bumped_unlock:
            bumped_unlock = True
            assert _try_spawn_drainer(key, state, profile=None, now=102.0) == (
                False,
                None,
            )
            with tr.open("ab") as fh:
                fh.write(_jsonl_msg("Just-before-unlock line."))
            record_target_trigger(
                state,
                layout,
                target,
                session="s-unlockrace",
                force_extract=True,
                now=102.0,
            )
        _unlock_and_unlink(lock_path, fd)

    monkeypatch.setattr("agentkit.memory._drain.capture_batch", racing_capture)
    monkeypatch.setattr("agentkit.memory._drain._unlock_and_unlink", racing_unlock)

    out = _drain_transcript(
        key,
        state_dir=state,
        config=cfg,
        runner_override={"fake": runner},
        now_fn=lambda: 103.0,
    )
    assert out.status == "noop"
    assert seen_sessions == ["s-midread", "s-unlockrace"]
    assert "Mid-read line." in seen_prompts[0]
    assert "Just-before-unlock line." in seen_prompts[1]
    bm = load_bookmark(bookmark_path(state, key))
    assert bm is not None and bm.force_extract is False and bm.request_id == 3
    assert drain_all(state, spawn=False, now=104.0)["spawned"] == []


def test_multipage_flush_buffer_non_outage_error_settles_earlier_unfiled_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When page 2 raises a non-outage WakeError, page 1's unfiled items also receive backoff."""
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = host_config(
        tmp_path / "state",
        synced=synced,
        compactor={**SMALL_DRAWERS, "buffer_high": 2, "min_gap_minutes": 10.0},
    )

    buf_ids: list[str] = []
    for idx in range(6):
        bid, _ = append_a1(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            keywords=f"topic-{idx}, " + ("alpha " * 8),
            summary=f"Buffered fact {idx} " + ("beta " * 8),
            sources=(f"repo:f{idx}.md#L1#sha:{idx:012d}",),
            body=f"Detailed fact {idx}: " + ("important domain context " * 18),
            as_of="2026-12-14",
        )
        buf_ids.append(bid)

    page1_ids: list[str] = []
    page2_ids: list[str] = []
    filed_id: list[str] = []
    calls = 0

    def runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        visible = [b for b in buf_ids if f"### {b} " in req.prompt]
        if calls == 1:
            page1_ids.extend(visible)
            assert len(visible) >= 2
            # File only the first item on page 1; leave the remaining page-1 item(s) unfiled.
            with CompactorMcpClient(req.mcp_server) as mcp:
                res = mcp.call(
                    "apply_operations",
                    {
                        "operations": [
                            {"op": "file", "id": visible[0], "channels": ["global"]}
                        ]
                    },
                )
                assert not res.is_error, res.text
            filed_id.append(visible[0])
            return OrganizerResult(reply="Filed first item only.")
        page2_ids.extend(visible)
        return OrganizerResult(
            error_kind="runner_error", error_message="page 2 model failure"
        )

    now = 1_700_000_000.0
    monkeypatch.setattr(_SLICE_LIMIT, 4000)
    out = compact(
        synced,
        config=cfg,
        runner_override={"fake": runner},
        enforce_min_gap=False,
        now_fn=lambda: now,
    )
    assert out.status == "runner_failed"
    assert calls == 2
    assert len(page1_ids) >= 2 and len(page2_ids) >= 1

    st = load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    # Filed item from page 1 is gone from buffer and has no backoff entry.
    assert filed_id[0] not in rt.buffer_ids
    assert filed_id[0] not in st.buffer_items
    # Unfiled items from page 1 AND page 2 both received backoff!
    for iid in (*page1_ids[1:], *page2_ids):
        assert iid in st.buffer_items, f"missing backoff for attempted item {iid}"
        assert st.buffer_items[iid].failures == 1
        assert st.buffer_items[iid].flush_retry_after > now
    # Any items on later unattempted pages were NOT penalized.
    attempted_set = set(page1_ids) | set(page2_ids)
    for iid in buf_ids:
        if iid not in attempted_set:
            assert iid not in st.buffer_items


def test_replay_session_settles_conflict_only_pending_post_when_raw_ids_empty(
    tmp_path: Path,
) -> None:
    """replay_session settles unsent conflict-only PendingPost entries even when raw_ids is empty."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    session = "sess-conflict-only"

    with _locked_session(state, session) as st:
        st.round = 2
        st.delivery = SessionDelivery(
            batch="batch-3",
            round=3,
            log={"session": session, "event": "PromptSubmit"},
            posts=[
                PendingPost(
                    key="plan-1",
                    text="[CONFLICT] notice",
                    items=[],
                    seen_conflicts={"s-a|s-b": "deadbeef"},
                )
            ],
        )

    plan = replay_session(synced, None, session=session, state_dir=state)
    assert plan.text == ""
    assert plan.replayed_items == ()
    assert plan.replayed_conflicts == {}

    after = _load_session_state(_session_path(state, session))
    assert after.round == 3
    assert after.delivery is not None and after.delivery.posts == []
    assert after.seen_conflicts == {}

    log_rows = [
        json.loads(line)
        for line in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(log_rows) == 1
    assert log_rows[0]["status"] == "ok"
    assert log_rows[0]["newly_injected"] == []


def test_check_read_freshness_and_hook_trim_with_host_config_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_read_freshness accounts for --host <host_config> so hook replies stay within _MAX_HOOK_REPLY_BYTES."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    # Create a long host_config path so adding `--host <path>` meaningfully grows the formatted freshness header.
    long_dir = tmp_path / ("deep_" + "x" * 60) / ("nested_" + "y" * 60)
    long_dir.mkdir(parents=True)
    long_hc = long_dir / ("custom_host_config_" + "z" * 60 + ".toml")
    long_hc.write_text("", encoding="utf-8")

    ids = [synced_id(i) for i in range(1, 5)]
    for idx, iid in enumerate(ids):
        write_item(synced, iid, keywords=f"k{idx}", summary=f"Old summary {idx}")
        read_item(synced, None, iid, session="sess-hc", state_dir=state)
        read_item(synced, None, iid, session="sess-hook", state_dir=state)
        write_item(
            synced,
            iid,
            keywords=f"k{idx}",
            summary=f"Updated summary {idx} " + ("detail " * 8),
        )

    # Measure full freshness size without vs with host_config.
    untrimmed = check_read_freshness(
        synced, None, session="sess-hc", state_dir=state, host_config=None
    )
    assert len(untrimmed.updated_read) == 4
    size_no_host = len(
        json.dumps(
            format_read_freshness(untrimmed, host_config=None), ensure_ascii=False
        ).encode("utf-8")
    )
    size_with_host = len(
        json.dumps(
            format_read_freshness(untrimmed, host_config=long_hc), ensure_ascii=False
        ).encode("utf-8")
    )
    assert size_with_host > size_no_host

    # Set the reply byte limit right between the no-host and with-host lengths!
    tight_limit = size_no_host + 1
    assert tight_limit < size_with_host
    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", tight_limit)

    # 1. Direct check_read_freshness(host_config=long_hc) must trim to fit WITH --host.
    for iid in ids:
        # Re-seed read state with old hashes for sess-hc.
        with _locked_session(state, "sess-hc") as st:
            st.read[iid] = {"sha256": "0" * 64, "read_seq": ids.index(iid) + 1}

    trimmed = check_read_freshness(
        synced, None, session="sess-hc", state_dir=state, host_config=long_hc
    )
    rendered = format_read_freshness(trimmed, host_config=long_hc)
    assert len(trimmed.updated_read) < 4 and len(trimmed.updated_read) >= 1
    assert fits_hook_reply(rendered)
    # Untrimmed remainder keeps its read hash for the next check!
    read = _load_session_state(_session_path(state, "sess-hc")).read
    remaining = [iid for iid in ids if read[iid]["sha256"]]
    assert len(remaining) == 4 - len(trimmed.updated_read)

    # 2. End-to-end hook dispatch passes host_config and never exceeds _MAX_HOOK_REPLY_BYTES.
    paths = HostPaths(layout=StoreLayout(synced=synced), state_dir=state)
    reply = handle_agentkit_hook_payload(
        {
            "event": "PromptSubmit",
            "session_id": "sess-hook",
            "launch": "interactive-cli",
        },
        paths,
        host_config=long_hc,
        spawn_on_stop=False,
    )
    assert reply is not None
    assert "--host" in reply["context"]
    assert fits_hook_reply(reply["context"])
