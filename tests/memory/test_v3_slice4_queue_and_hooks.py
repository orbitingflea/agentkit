"""Tests for bookmark-based drain triggers, shared profile quota breaker, and hooks (#161, #162, #259, #265)."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from agentkit.agent import FileSessionCursor, FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    ValidationError,
    WriteLintConfig,
    drain_all,
    handle_agentkit_hook_payload,
    init_v3_pool,
    nudge_organizer,
)
from agentkit.memory._bookmarks import bookmark_path, load_bookmark, target_key
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._hook_policy import is_organizer_env, is_organizer_payload
from agentkit.memory._quota import (
    load_profile_quota_not_before,
    record_profile_quota_backoff,
)


def _cfg(
    synced: Path,
    state: Path,
    *,
    delta_tokens_threshold: int = 30_000,
    idle_fallback_seconds: float = 0.0,
    max_concurrency: int = 0,
) -> HostConfig:
    prof = SeatProfile(name="ext-prof", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=prof,
            delta_tokens_threshold=delta_tokens_threshold,
            idle_fallback_seconds=idle_fallback_seconds,
            max_concurrency=max_concurrency,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def _write_tr(path: Path, text: str) -> Path:
    path.write_text(
        json.dumps({"role": "user", "ts": "2026-12-13T10:00:00Z", "content": text})
        + "\n",
        encoding="utf-8",
    )
    return path


def test_quota_outage_shared_breaker_defers_siblings_and_clears_on_success(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    tr1 = _write_tr(tmp_path / "t1.jsonl", "Quota test fact one about retries.")
    tr2 = _write_tr(tmp_path / "t2.jsonl", "Quota test fact two for sibling session.")

    now = [1_000.0]
    nudge_organizer(
        synced,
        session="s-q1",
        targets=[FileSessionTarget.from_input(tr1)],
        state_dir=state,
        spawn=False,
        now=now[0],
    )
    nudge_organizer(
        synced,
        session="s-q2",
        targets=[FileSessionTarget.from_input(tr2)],
        state_dir=state,
        spawn=False,
        now=now[0],
    )
    k1 = target_key(layout, FileSessionTarget.from_input(tr1))
    k2 = target_key(layout, FileSessionTarget.from_input(tr2))
    cfg = _cfg(synced, state)

    calls = 0

    def quota_fail(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        return OrganizerResult(
            error_kind="quota_exhausted",
            error_message="429 quota exhausted; retry after 300s",
            retry_after_s=300.0,
        )

    for _ in range(4):
        out = _drain_transcript(
            k1,
            state_dir=state,
            config=cfg,
            runner_override={"fake": quota_fail},
            now_fn=lambda: now[0],
        )
        assert out.status == "runner_failed"
        nb = load_profile_quota_not_before(state, "ext-prof", now=now[0])
        assert nb == pytest.approx(now[0] + 300.0)
        # Sibling transcript defers cleanly without calling runner (#259/#265)!
        calls_before = calls
        out2 = _drain_transcript(
            k2,
            state_dir=state,
            config=cfg,
            runner_override={"fake": quota_fail},
            now_fn=lambda: now[0] + 10.0,
        )
        assert out2.status == "noop" and calls == calls_before
        now[0] += 301.0

    # Monotonicity: an older shorter backoff never lowers a newer longer backoff.
    nb_long = record_profile_quota_backoff(
        state,
        "ext-prof",
        retry_after_s=900.0,
        error_kind="quota_exhausted",
        now=now[0],
    )
    nb_short = record_profile_quota_backoff(
        state,
        "ext-prof",
        retry_after_s=60.0,
        error_kind="rate_limited",
        now=now[0],
    )
    assert nb_short == nb_long
    assert load_profile_quota_not_before(state, "ext-prof", now=now[0]) == nb_long

    # Success after backoff clears the profile outage breaker!
    now[0] = nb_long + 1.0
    out_ok = _drain_transcript(
        k1,
        state_dir=state,
        config=cfg,
        runner_override={"fake": lambda _r: OrganizerResult(reply="[]")},
        now_fn=lambda: now[0],
    )
    assert out_ok.status == "noop"
    assert load_profile_quota_not_before(state, "ext-prof", now=now[0]) is None


def test_missing_transcript_bookmark_cleaned_up_on_drain_and_sweep(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    tr = _write_tr(tmp_path / "ephemeral.jsonl", "Deleted before drain.")
    nudge_organizer(
        synced,
        session="s-del",
        targets=[FileSessionTarget.from_input(tr)],
        state_dir=state,
        spawn=False,
        now=100.0,
    )
    key = target_key(layout, FileSessionTarget.from_input(tr))
    assert bookmark_path(state, key).is_file()
    tr.unlink()
    summary = drain_all(state, spawn=False, now=200.0)
    assert summary["cleaned_bookmarks"] == 1
    assert not bookmark_path(state, key).exists()


def test_hooks_three_way_trigger_postcompact_stop_and_promptsubmit(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    paths = HostPaths(layout=StoreLayout(synced=synced), state_dir=state)
    cfg = _cfg(synced, state, delta_tokens_threshold=200, idle_fallback_seconds=600.0)

    # 1. Small conversation (<200 readable tokens) + huge telemetry noise -> Stop sets stop_at only.
    tr_small = tmp_path / "small.jsonl"
    noise_lines = [
        json.dumps({"type": "progress", "payload": "x" * 2000}) for _ in range(10)
    ]
    tr_small.write_text(
        "\n".join(
            [
                *noise_lines,
                json.dumps({"role": "user", "content": "Short chat about naming."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "agent": "claude",
            "launch": "interactive-cli",
            "session_id": "s-small",
            "stop_hook_active": False,
            "transcript_path": str(tr_small),
        },
        paths,
        spawn_on_stop=False,
    )
    k_small = target_key(layout, FileSessionTarget.from_input(tr_small))
    bm_small = load_bookmark(bookmark_path(state, k_small))
    assert bm_small is not None and bm_small.force_extract is False
    assert bm_small.stop_at is not None
    stop_t = bm_small.stop_at

    # Before idle_fallback_seconds: deferred (0 LLM calls).
    out_early = _drain_transcript(
        k_small,
        state_dir=state,
        config=cfg,
        runner_override={
            "fake": lambda _r: pytest.fail("deferred drain must not call runner")
        },
        now_fn=lambda: stop_t + 10.0,
    )
    assert out_early.status == "noop"
    bm_still = load_bookmark(bookmark_path(state, k_small))
    assert (
        bm_still is not None
        and isinstance(bm_still.cursor, FileSessionCursor)
        and bm_still.cursor.byte_offset == 0
    )

    # After idle_fallback_seconds: extracts!
    ran_small: list[bool] = []

    def _run_small(_r: OrganizerRequest) -> OrganizerResult:
        ran_small.append(True)
        return OrganizerResult(reply="[]")

    _drain_transcript(
        k_small,
        state_dir=state,
        config=cfg,
        runner_override={"fake": _run_small},
        now_fn=lambda: stop_t + 601.0,
    )
    assert ran_small == [True]

    # 2. Large readable delta (>=200 tokens) on Stop -> drains immediately at stop_t!
    tr_big = _write_tr(tmp_path / "big.jsonl", "Detailed architecture decision " * 80)
    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "agent": "claude",
            "launch": "interactive-cli",
            "session_id": "s-big",
            "stop_hook_active": False,
            "transcript_path": str(tr_big),
        },
        paths,
        spawn_on_stop=False,
    )
    k_big = target_key(layout, FileSessionTarget.from_input(tr_big))
    bm_big = load_bookmark(bookmark_path(state, k_big))
    assert bm_big is not None and bm_big.stop_at is not None
    ran_big: list[bool] = []

    def _run_big(_r: OrganizerRequest) -> OrganizerResult:
        ran_big.append(True)
        return OrganizerResult(reply="[]")

    _drain_transcript(
        k_big,
        state_dir=state,
        config=cfg,
        runner_override={"fake": _run_big},
        now_fn=lambda: bm_big.stop_at or 0.0,
    )
    assert ran_big == [True]

    # 3. PostCompact sets force_extract=True -> drains immediately regardless of small size!
    tr_cmp = _write_tr(tmp_path / "compact.jsonl", "Short pre-compaction note.")
    handle_agentkit_hook_payload(
        {
            "event": "PostCompact",
            "agent": "claude",
            "launch": "interactive-cli",
            "session_id": "s-compact",
            "transcript_path": str(tr_cmp),
        },
        paths,
        spawn_on_stop=False,
    )
    k_cmp = target_key(layout, FileSessionTarget.from_input(tr_cmp))
    bm_cmp = load_bookmark(bookmark_path(state, k_cmp))
    assert bm_cmp is not None and bm_cmp.force_extract is True


def test_161_162_organizer_env_flag_falsy_values_not_suppressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = _write_tr(tmp_path / "env.jsonl", "Organizer env parsing test.")

    for falsy in ("", "0", "false", "FALSE", "no", "off", "  0  "):
        monkeypatch.setenv("AGENTKIT_MEMORY_ORGANIZER", falsy)
        assert is_organizer_env() is False
        assert is_organizer_payload({"event": "Stop"}) is False
        res = nudge_organizer(
            synced,
            session="s-env",
            targets=[FileSessionTarget.from_input(tr)],
            state_dir=state,
            spawn=False,
            now=10.0,
        )
        assert res.status == "queued"

    for truthy in ("1", "true", "yes"):
        monkeypatch.setenv("AGENTKIT_MEMORY_ORGANIZER", truthy)
        assert is_organizer_env() is True
        assert is_organizer_payload({"event": "Stop"}) is True
        with pytest.raises(ValidationError, match="organizer sessions cannot nudge"):
            nudge_organizer(
                synced,
                session="s-env",
                targets=[FileSessionTarget.from_input(tr)],
                state_dir=state,
                spawn=False,
                now=20.0,
            )


def test_drain_read_error_preserves_bookmark_and_quota_races_are_safe(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    cfg = _cfg(synced, state, max_concurrency=1)

    tr_err = _write_tr(tmp_path / "unreadable.jsonl", "Temporary read error test.")
    nudge_organizer(
        synced,
        session="s-err",
        targets=[FileSessionTarget.from_input(tr_err)],
        state_dir=state,
        spawn=False,
        now=100.0,
    )
    k_err = target_key(layout, FileSessionTarget.from_input(tr_err))
    os.chmod(tr_err, 0o000)
    try:
        out_err = _drain_transcript(
            k_err,
            state_dir=state,
            config=cfg,
            runner_override={"fake": lambda _r: pytest.fail("must not call runner")},
            now_fn=lambda: 100.0,
        )
        assert out_err.status == "noop"
        bm_after = load_bookmark(bookmark_path(state, k_err))
        assert bm_after is not None and bm_after.force_extract is True
    finally:
        os.chmod(tr_err, 0o600)

    tr_ok = _write_tr(tmp_path / "overlap.jsonl", "Overlapping worker quota test.")
    nudge_organizer(
        synced,
        session="s-ov",
        targets=[FileSessionTarget.from_input(tr_ok)],
        state_dir=state,
        spawn=False,
        now=1_000.0,
    )
    k_ok = target_key(layout, FileSessionTarget.from_input(tr_ok))
    clock = [1_000.0]

    def _overlap_runner(_req: OrganizerRequest) -> OrganizerResult:
        clock[0] = 1_001.0
        record_profile_quota_backoff(
            state,
            "ext-prof",
            error_kind="quota_exhausted",
            retry_after_s=300.0,
            now=1_001.0,
        )
        clock[0] = 1_002.0
        return OrganizerResult(reply="[]")

    out_ok = _drain_transcript(
        k_ok,
        state_dir=state,
        config=cfg,
        runner_override={"fake": _overlap_runner},
        now_fn=lambda: clock[0],
    )
    assert out_ok.status == "noop"
    nb = load_profile_quota_not_before(state, "ext-prof", now=1_002.0)
    assert nb == pytest.approx(1_301.0)
    bm_ok = load_bookmark(bookmark_path(state, k_ok))
    assert bm_ok is not None and bm_ok.force_extract is False

    tr_first = _write_tr(tmp_path / "first.jsonl", "First worker hits outage.")
    tr_wait = _write_tr(tmp_path / "wait.jsonl", "Post-slot-wait quota check test.")
    for sid, tr_item in (("s-first", tr_first), ("s-wait", tr_wait)):
        nudge_organizer(
            synced,
            session=sid,
            targets=[FileSessionTarget.from_input(tr_item)],
            state_dir=state,
            spawn=False,
            now=2_000.0,
        )
    k_first = target_key(layout, FileSessionTarget.from_input(tr_first))
    k_wait = target_key(layout, FileSessionTarget.from_input(tr_wait))
    entered = threading.Event()
    finish_first = threading.Event()
    wait_calls: list[int] = []
    first_box: list[str] = []
    wait_box: list[str] = []

    def _first_runner(_req: OrganizerRequest) -> OrganizerResult:
        entered.set()
        finish_first.wait(timeout=5.0)
        return OrganizerResult(
            error_kind="quota_exhausted",
            error_message="429 quota reached",
            retry_after_s=300.0,
        )

    def _run_first() -> None:
        out = _drain_transcript(
            k_first,
            state_dir=state,
            config=cfg,
            runner_override={"fake": _first_runner},
            now_fn=lambda: 2_000.0,
            slot_poll_interval=0.01,
        )
        first_box.append(out.status)

    def _run_waiter() -> None:
        out = _drain_transcript(
            k_wait,
            state_dir=state,
            config=cfg,
            runner_override={
                "fake": lambda _r: (
                    wait_calls.append(1),
                    OrganizerResult(reply="[]"),
                )[1]
            },
            now_fn=lambda: 2_000.0,
            slot_poll_interval=0.01,
        )
        wait_box.append(out.status)

    t1 = threading.Thread(target=_run_first)
    t2 = threading.Thread(target=_run_waiter)
    t1.start()
    assert entered.wait(timeout=5.0)
    t2.start()
    time.sleep(0.05)
    finish_first.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert first_box == ["runner_failed"]
    assert wait_box == ["noop"]
    assert wait_calls == []


def test_parse_retry_after_seconds_matches_agentkit_retry_after_s() -> None:
    from agentkit.memory._quota import parse_retry_after_seconds

    assert parse_retry_after_seconds("rate limited (retry_after_s=12)") == 12.0
    assert parse_retry_after_seconds("quota hit (retry_after_s=45.5)") == 45.5
    assert parse_retry_after_seconds("Retry-After: 30s") == 30.0
    assert parse_retry_after_seconds("try again in 2m") == 120.0
    assert parse_retry_after_seconds("wait 500ms") == 0.5
    assert parse_retry_after_seconds("try again in 1h30m") == 3600.0
    assert parse_retry_after_seconds("try again in 3 days 4 hours") == 86400.0
    assert parse_retry_after_seconds("wait 5 items") is None
