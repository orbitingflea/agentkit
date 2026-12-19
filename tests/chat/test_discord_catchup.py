"""Unit tests for pure B2 Discord catch-up state and decision helpers."""

from __future__ import annotations

import pytest

from agentkit.chat._discord_catchup import (
    DEFAULT_PAGE_SIZE,
    MAX_SYNC_RETRIES,
    CatchupScan,
    ThreadSyncState,
    catchup_after,
    is_permanent_http_status,
    resolve_adoption_floor,
    should_abandon_backoff,
    should_apply_archive,
)
from agentkit.chat._discord_events import (
    MessageEvent,
    ReconcileInactiveEvent,
    SyncEvent,
    ThreadUpdateEvent,
)
from agentkit.chat._discord_wire import DISCORD_EPOCH_MS, Inbound


def _inbound(*, mentioned: bool = False) -> Inbound:
    return Inbound(
        guild_id=1,
        body="[u] hi",
        fields={"ext_id": "1"},
        mentioned=mentioned,
        clean="hi",
        author_name="u",
    )


def _msg(
    *,
    raw_kind: int | None = 11,
    parent_id: int | None = 50,
    mentioned: bool = False,
    mono: float = 10.0,
    epoch: int = 1,
) -> MessageEvent:
    return MessageEvent(
        epoch=epoch,
        received_mono=mono,
        queue_id=100,
        msg_id=200,
        channel_id=100,
        parent_id=parent_id,
        raw_kind=raw_kind,
        parsed=_inbound(mentioned=mentioned),
    )


def _update(
    *,
    archived: bool | None,
    epoch: int = 1,
    mono: float = 10.0,
    archive_ts: float | None = None,
) -> ThreadUpdateEvent:
    return ThreadUpdateEvent(
        epoch=epoch,
        received_mono=mono,
        guild_id=1,
        parent_id=50,
        thread_id=100,
        name=None,
        archived=archived,
        archive_ts=archive_ts,
    )


def test_thread_sync_state_monotonic_updates_and_on_enqueue() -> None:
    st = ThreadSyncState().mark_created(2, 10.0)
    assert st == ThreadSyncState(
        caught=2, last_activity_mono=10.0, last_archived_mono=0.0
    )
    assert st.mark_adopted(1, 5.0) == st
    assert st.mark_caught(1) == st
    assert st.mark_activity(5.0) == st
    assert st.mark_archived(8.0).mark_archived(4.0).last_archived_mono == 8.0

    # Parent message does not bump thread activity; thread message and unarchive do.
    st_p = st.on_enqueue(_msg(raw_kind=0, parent_id=None, mono=20.0))
    assert st_p.last_activity_mono == 10.0
    st_m = st.on_enqueue(_msg(raw_kind=11, mono=20.0))
    assert st_m.last_activity_mono == 20.0
    st_u = st.on_enqueue(_update(archived=False, mono=25.0))
    assert st_u.last_activity_mono == 25.0
    st_a = st.on_enqueue(_update(archived=True, mono=30.0))
    assert st_a == st


def test_resolve_adoption_floor_persisted_and_legacy_fallbacks() -> None:
    assert resolve_adoption_floor(100, 150, 0, (120, 180)) == 150
    assert resolve_adoption_floor(100, None, 0, (120, 180)) == 100
    assert resolve_adoption_floor(100, None, 2, (120,)) == 100
    assert resolve_adoption_floor(100, None, None, (180, 120)) == 120
    assert resolve_adoption_floor(100, None, None, ()) == 100


def test_catchup_after_and_multipage_scan_progression() -> None:
    assert catchup_after(100, 150, (200,), overlap=10) == 190
    assert catchup_after(100, 150, (155,), overlap=10) == 150
    assert catchup_after(100, 50, (), overlap=10) == 100

    st = ThreadSyncState(caught=1)
    assert st.begin_catchup(1, 100) is None
    assert st.begin_catchup(2, 100) == CatchupScan(2, 100, DEFAULT_PAGE_SIZE)
    after = catchup_after(100, 100, (105,), overlap=5)
    scan = st.begin_catchup(2, after, 2)
    assert scan == CatchupScan(target_epoch=2, after=100, page_size=2)
    assert scan.eligible_ids((99, 100, 101, 102)) == (101, 102)

    st1, scan2 = scan.advance_page(st, (101, 102))
    assert st1.caught == 1
    assert scan2 == CatchupScan(target_epoch=2, after=102, page_size=2)

    st2, done = scan2.advance_page(st1, (103,))
    assert done is None
    assert st2.caught == 2

    # Non-advancing full page terminates cleanly instead of looping forever.
    st3, done2 = scan.advance_page(st, (98, 99))
    assert done2 is None
    assert st3.caught == 2


def test_catchup_error_classification_and_retry_bounds() -> None:
    assert is_permanent_http_status(403) is True
    assert is_permanent_http_status(404) is True
    assert is_permanent_http_status(400) is True
    assert is_permanent_http_status(429) is False
    assert is_permanent_http_status(500) is False
    assert is_permanent_http_status(None) is False
    assert is_permanent_http_status(True) is False

    scan = CatchupScan(target_epoch=3, after=100)
    st = ThreadSyncState(caught=1)

    st_perm, dec_perm = scan.on_error(st, 403, 0)
    assert st_perm.caught == 3
    assert dec_perm.action == "permanent_done"

    # Transient backoff for SyncEvent/unarchive exhausts at MAX_SYNC_RETRIES.
    attempt = 0
    delays: list[float] = []
    for _ in range(MAX_SYNC_RETRIES - 1):
        st_err, dec = scan.on_error(st, 503, attempt)
        assert st_err.caught == 1
        assert dec.action == "retry"
        delays.append(dec.delay)
        attempt = dec.next_attempt
    assert delays == [1.0, 2.0, 4.0]
    st_ex, dec_ex = scan.on_error(st, 429, attempt)
    assert st_ex.caught == 1
    assert dec_ex.action == "exhausted"

    # Head MessageEvent (max_retries=None) never exhausts and caps delay at RETRY_MAX.
    st_msg, dec_msg = scan.on_error(st, None, 10, None)
    assert st_msg.caught == 1
    assert dec_msg.action == "retry"
    assert dec_msg.delay == 60.0


def test_archive_sync_reconcile_and_abandon_decisions() -> None:
    st_arch = ThreadSyncState(caught=0, last_activity_mono=5.0, last_archived_mono=11.0)
    syn = SyncEvent(epoch=1, received_mono=10.0, project="p", thread_id=100)
    assert st_arch.decide_sync(syn, 1, False) == "skip"
    assert st_arch.decide_sync(syn, 1, True) == "skip"
    assert st_arch.mark_activity(12.0).decide_sync(syn, 1, True) == "catchup"
    assert (
        st_arch.mark_activity(12.0).mark_caught(1).decide_sync(syn, 1, True) == "noop"
    )

    rec = ReconcileInactiveEvent(ready_epoch=2, ready_mono=10.0, project="p", key="100")
    assert (
        ThreadSyncState(last_activity_mono=9.0).should_reconcile_close(rec, 2) is True
    )
    assert (
        ThreadSyncState(last_activity_mono=10.0).should_reconcile_close(rec, 2) is False
    )
    assert (
        ThreadSyncState(last_activity_mono=0.0).should_reconcile_close(rec, 3) is False
    )

    # Archive timestamp vs real and synthetic snowflakes.
    sf = int(1_700_000_020.0 * 1000 - DISCORD_EPOCH_MS) << 22
    assert (
        should_apply_archive(
            _update(archived=True, epoch=2, archive_ts=1_700_000_025.0), 2, (sf,)
        )
        is True
    )
    assert (
        should_apply_archive(
            _update(archived=True, epoch=2, archive_ts=1_700_000_015.0), 2, (sf,)
        )
        is False
    )
    assert (
        should_apply_archive(
            _update(archived=True, epoch=2, archive_ts=1_700_000_015.0), 2, (42,)
        )
        is True
    )
    assert should_apply_archive(_update(archived=False, epoch=2), 2) is False

    # Backoff abandonment matrix.
    arch_ok = _update(archived=True, epoch=2)
    arch_stale = _update(archived=True, epoch=1)
    unarch = _update(archived=False, epoch=2)
    msg = _msg(epoch=2)
    assert should_abandon_backoff((syn,), 2) is False
    assert should_abandon_backoff((syn, arch_ok), 2) is True
    assert should_abandon_backoff((unarch, arch_ok), 2) is True
    assert should_abandon_backoff((syn, arch_ok, msg), 2) is True
    assert should_abandon_backoff((syn, msg, arch_ok), 2) is False
    assert should_abandon_backoff((msg, arch_ok), 2) is False
    assert should_abandon_backoff((syn, arch_stale), 2) is False
    arch_old_ts = _update(archived=True, epoch=2, archive_ts=1_700_000_015.0)
    arch_new_ts = _update(archived=True, epoch=2, archive_ts=1_700_000_025.0)
    assert should_abandon_backoff((syn, arch_old_ts), 2, (sf,)) is False
    assert should_abandon_backoff((syn, arch_new_ts), 2, (sf,)) is True


@pytest.mark.parametrize(
    ("ev", "state", "epoch", "known", "expected"),
    [
        (
            _msg(raw_kind=None, parent_id=None),
            ThreadSyncState(),
            1,
            False,
            "fetch_channel",
        ),
        (
            _msg(raw_kind=0, parent_id=None, mentioned=True),
            ThreadSyncState(),
            1,
            False,
            "starter",
        ),
        (
            _msg(raw_kind=0, parent_id=None, mentioned=False),
            ThreadSyncState(),
            1,
            False,
            "ignore",
        ),
        (_msg(raw_kind=2, parent_id=50), ThreadSyncState(), 1, True, "ignore"),
        (_msg(raw_kind=11, parent_id=None), ThreadSyncState(), 1, True, "ignore"),
        (_msg(raw_kind=11, mentioned=True), ThreadSyncState(), 1, False, "adopt"),
        (_msg(raw_kind=11, mentioned=False), ThreadSyncState(), 1, False, "ignore"),
        (_msg(raw_kind=11), ThreadSyncState(caught=0), 1, True, "catchup"),
        (_msg(raw_kind=11), ThreadSyncState(caught=1), 1, True, "ingest"),
    ],
)
def test_decide_message_all_branches(
    ev: MessageEvent, state: ThreadSyncState, epoch: int, known: bool, expected: str
) -> None:
    assert state.decide_message(ev, epoch, known) == expected


def test_decide_update_all_branches() -> None:
    st_old = ThreadSyncState(caught=0)
    st_ok = ThreadSyncState(caught=2)
    assert st_old.decide_update(_update(archived=False, epoch=2), 2, False) == "ignore"
    assert (
        st_old.decide_update(_update(archived=False, epoch=2), 2, True)
        == "unarchive_catchup"
    )
    assert st_ok.decide_update(_update(archived=False, epoch=2), 2, True) == "unarchive"
    assert st_ok.decide_update(_update(archived=True, epoch=2), 2, True) == "archive"
    assert st_ok.decide_update(_update(archived=True, epoch=1), 2, True) == "ignore"
    assert st_ok.decide_update(_update(archived=None, epoch=2), 2, True) == "noop"
