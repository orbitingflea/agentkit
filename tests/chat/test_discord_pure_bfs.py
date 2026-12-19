"""Exhaustive BFS and anti-vacuity ablation tests for `_discord_catchup` and `_discord_events`."""

from __future__ import annotations

import collections
from dataclasses import dataclass, replace
from typing import Literal

import pytest

from agentkit.chat._discord_catchup import (
    CatchupScan,
    ThreadSyncState,
    catchup_after,
    resolve_adoption_floor,
    should_abandon_backoff,
    should_apply_archive,
)
from agentkit.chat._discord_events import (
    MessageEvent,
    ReconcileInactiveEvent,
    SyncEvent,
    ThreadEvent,
    ThreadUpdateEvent,
)
from agentkit.chat._discord_wire import DISCORD_EPOCH_MS, Inbound

_OVERLAP = 2


def _msg_ev(
    mid: int, *, epoch: int, mono: float = 0.0, mentioned: bool = False
) -> MessageEvent:
    inbound = Inbound(
        guild_id=1,
        body=f"[u] m{mid}",
        fields={"ext_id": str(mid)},
        mentioned=mentioned,
        clean=f"m{mid}",
        author_name="u",
    )
    return MessageEvent(
        epoch=epoch,
        received_mono=mono,
        queue_id=100,
        msg_id=mid,
        channel_id=100,
        parent_id=50,
        raw_kind=11,
        parsed=inbound,
    )


@dataclass(frozen=True, slots=True)
class _IngestState:
    dlog: tuple[int, ...]
    clog: tuple[int, ...]
    epoch: int
    sync: ThreadSyncState
    scan: tuple[CatchupScan, tuple[int, ...]] | None
    queue: tuple[int, ...]


def run_ingest_bfs(
    *,
    mode: Literal["adopted", "bot_created"] = "adopted",
    ablate_target_epoch: bool = False,
    ablate_persisted_floor: bool = False,
    page_size: int = 10,
) -> tuple[bool, int, str]:
    """Exhaustive BFS driving production `_discord_catchup` transitions directly."""
    if mode == "adopted":
        tid, persisted_floor, title_auto = 0, 2, None
        init = _IngestState(
            dlog=(1, 2),
            clog=(2,),
            epoch=1,
            sync=ThreadSyncState().mark_adopted(1, 0.0),
            scan=None,
            queue=(),
        )
    else:
        tid, persisted_floor, title_auto = 10, 10, 0
        init = _IngestState(
            dlog=(12,),
            clog=(12,),
            epoch=1,
            sync=ThreadSyncState().mark_created(1, 0.0),
            scan=None,
            queue=(),
        )

    def eligible(dlog: tuple[int, ...]) -> tuple[int, ...]:
        if mode == "adopted":
            return tuple(m for m in dlog if m >= 2)
        return tuple(m for m in dlog if m > tid)

    q: collections.deque[tuple[_IngestState, tuple[str, ...]]] = collections.deque(
        [(init, ())]
    )
    visited = {init}

    def push(nst: _IngestState, base: tuple[str, ...], act: str) -> None:
        if nst not in visited:
            visited.add(nst)
            q.append((nst, (*base, act)))

    while q:
        st, trace = q.popleft()
        if mode == "adopted" and 1 in st.clog:
            return False, len(visited), f"I-B2 pre-adoption msg 1 via {trace}"
        if len(set(st.clog)) != len(st.clog):
            return False, len(visited), f"I-B1 dup via {trace}"
        elig = eligible(st.dlog)
        if mode == "adopted" and st.clog:
            prefix = {m for m in elig if m <= max(st.clog)}
            if set(st.clog) != prefix:
                return False, len(visited), f"I-B2 hole via {trace}"
        if (
            st.sync.caught >= st.epoch
            and not st.queue
            and st.scan is None
            and set(st.clog) != set(elig)
        ):
            return False, len(visited), f"I-B2 incomplete via {trace}"

        if mode == "adopted":
            if len(st.dlog) < 4:
                mid = len(st.dlog) + 1
                ndlog = (*st.dlog, mid)
                push(
                    replace(st, dlog=ndlog, queue=(*st.queue, mid)),
                    trace,
                    f"post({mid})",
                )
                if st.epoch < 3:
                    push(
                        replace(st, dlog=ndlog, epoch=st.epoch + 1, queue=()),
                        trace,
                        f"disc({mid})",
                    )
        else:
            for mid in (11, 13):
                if (
                    mid not in st.dlog
                    and st.epoch < 3
                    and not (mid == 11 and 13 in st.dlog)
                ):
                    push(
                        replace(st, dlog=(*st.dlog, mid), epoch=st.epoch + 1, queue=()),
                        trace,
                        f"disc({mid})",
                    )

        if st.scan is None:
            floor = resolve_adoption_floor(
                tid,
                None if ablate_persisted_floor else persisted_floor,
                None if ablate_persisted_floor else title_auto,
                st.clog,
            )
            after = catchup_after(tid, floor, st.clog, overlap=_OVERLAP)
            scan = st.sync.begin_catchup(st.epoch, after, page_size)
            if scan is not None:
                page = tuple(sorted(scan.eligible_ids(st.dlog)))[: scan.page_size]
                push(
                    replace(st, scan=(scan, page)),
                    trace,
                    f"scan_start({scan.after})",
                )

        if st.scan is not None:
            scan, page = st.scan
            for k in range(len(page)):
                partial = tuple(m for m in page[:k] if m not in st.clog)
                err_sync, dec = scan.on_error(st.sync, 503, 0, None)
                assert dec.action == "retry"
                push(
                    replace(st, clog=st.clog + partial, sync=err_sync, scan=None),
                    trace,
                    f"scan_err({k})",
                )
            eff_scan = (
                CatchupScan(st.epoch, scan.after, scan.page_size)
                if ablate_target_epoch
                else scan
            )
            added = tuple(m for m in page if m not in st.clog)
            nsync, nxt_scan = eff_scan.advance_page(st.sync, page)
            if nxt_scan is None:
                push(
                    replace(st, clog=st.clog + added, sync=nsync, scan=None),
                    trace,
                    "scan_eof",
                )
            else:
                nxt_page = tuple(sorted(nxt_scan.eligible_ids(st.dlog)))[
                    : nxt_scan.page_size
                ]
                push(
                    replace(
                        st, clog=st.clog + added, sync=nsync, scan=(nxt_scan, nxt_page)
                    ),
                    trace,
                    f"scan_page({nxt_scan.after})",
                )

        if st.scan is None and st.queue:
            head_mid = st.queue[0]
            action = st.sync.decide_message(
                _msg_ev(head_mid, epoch=st.epoch), st.epoch, True
            )
            if action == "ingest":
                nclog = st.clog if head_mid in st.clog else (*st.clog, head_mid)
                push(
                    replace(st, clog=nclog, queue=st.queue[1:]),
                    trace,
                    f"live({head_mid})",
                )

    return True, len(visited), "PASS"


def _snowflake_at(ts_sec: float) -> int:
    return int(ts_sec * 1000 - DISCORD_EPOCH_MS) << 22


def run_b2_archive_ready_checks(
    *,
    ablate_sync_activity_guard: bool = False,
    ablate_reconcile_epoch_guard: bool = False,
    ablate_archive_epoch_guard: bool = False,
    ablate_archive_ts_guard: bool = False,
    ablate_abandon_msg_guard: bool = False,
    ablate_abandon_archive_ts_guard: bool = False,
) -> tuple[bool, int, str]:
    """Drive production B2 archive/unarchive/READY guards across invariants and ablations."""
    checks = 0

    # B-1: READY captures ready_mono=10; archive@11; unarchive@12 (503 leaves caught=0);
    # SyncEvent(10) runs and must NOT skip backfill.
    st = ThreadSyncState().mark_archived(11.0).mark_activity(12.0)
    sync_ev = SyncEvent(epoch=1, received_mono=10.0, project="p", thread_id=100)
    st_check = (
        ThreadSyncState().mark_archived(11.0) if ablate_sync_activity_guard else st
    )
    skip = st_check.decide_sync(sync_ev, 1, True) == "skip"
    checks += 1
    if skip:
        return False, checks, "I-B2 SyncEvent wrongly skipped after archive+unarchive"

    # B-2: epoch=1 queues ReconcileInactive(1, 10) while last_activity_mono=0;
    # reconnect bumps epoch=2; stale ReconcileInactive must NOT close.
    st2 = ThreadSyncState()
    rec_ev = ReconcileInactiveEvent(
        ready_epoch=1, ready_mono=10.0, project="p", key="100"
    )
    closes = st2.should_reconcile_close(
        rec_ev, rec_ev.ready_epoch if ablate_reconcile_epoch_guard else 2
    )
    checks += 1
    if closes:
        return False, checks, "I-B2 stale ReconcileInactive closed active thread"

    # Stale archived=True from prior epoch=1 after reconnect epoch=2 must NOT close.
    stale_arch = ThreadUpdateEvent(1, 10.0, 1, 50, 100, None, True, None)
    arch_applies = should_apply_archive(
        stale_arch, stale_arch.epoch if ablate_archive_epoch_guard else 2
    )
    checks += 1
    if arch_applies:
        return False, checks, "I-B2 stale archived=True closed thread after reconnect"

    # Older archive_ts against newer user snowflake must NOT close.
    msg_sf = _snowflake_at(1_700_000_020.0)
    old_arch = ThreadUpdateEvent(2, 10.0, 1, 50, 100, None, True, 1_700_000_010.0)
    ts_applies = should_apply_archive(
        old_arch, 2, () if ablate_archive_ts_guard else (msg_sf,)
    )
    checks += 1
    if ts_applies:
        return False, checks, "I-B2 older archive_ts closed thread with newer user msg"

    # Backoff abandonment must NOT fire when a MessageEvent sits ahead of archived=True.
    cur_arch = ThreadUpdateEvent(2, 10.0, 1, 50, 100, None, True, None)
    q_blocked: tuple[ThreadEvent, ...] = (
        sync_ev,
        _msg_ev(5, epoch=2, mono=13.0),
        cur_arch,
    )
    q_check = (
        tuple(e for e in q_blocked if not isinstance(e, MessageEvent))
        if ablate_abandon_msg_guard
        else q_blocked
    )
    abandoned = should_abandon_backoff(q_check, 2)
    checks += 1
    if abandoned:
        return (
            False,
            checks,
            "I-B2 abandoned backoff despite MessageEvent ahead of archive",
        )

    # Backoff abandonment must NOT fire for a stale archive_ts older than user messages.
    q_stale_ts: tuple[ThreadEvent, ...] = (sync_ev, old_arch)
    stale_abandoned = should_abandon_backoff(
        q_stale_ts, 2, () if ablate_abandon_archive_ts_guard else (msg_sf,)
    )
    checks += 1
    if stale_abandoned:
        return (
            False,
            checks,
            "I-B2 abandoned backoff for stale archive_ts older than user msg",
        )

    # Confirm valid abandonment when no MessageEvent precedes archived=True.
    q_prompt: tuple[ThreadEvent, ...] = (sync_ev, cur_arch)
    checks += 1
    if not should_abandon_backoff(q_prompt, 2):
        return False, checks, "I-B2 failed to abandon sync backoff for waiting archive"

    return True, checks, "PASS"


@dataclass(frozen=True, slots=True)
class _LifecycleState:
    epoch: int
    clock: int
    archived: bool
    core_open: bool
    sync: ThreadSyncState
    queue: tuple[ThreadEvent, ...]
    reconciles: int


def run_archive_lifecycle_bfs() -> tuple[bool, int, str]:
    """Exhaustive BFS over archive/unarchive/READY/reconnect queue interleavings."""
    init = _LifecycleState(
        epoch=1,
        clock=1,
        archived=False,
        core_open=True,
        sync=ThreadSyncState(caught=1),
        queue=(),
        reconciles=0,
    )
    q: collections.deque[tuple[_LifecycleState, tuple[str, ...]]] = collections.deque(
        [(init, ())]
    )
    visited = {init}

    def push(nst: _LifecycleState, base: tuple[str, ...], act: str) -> None:
        if nst not in visited:
            visited.add(nst)
            q.append((nst, (*base, act)))

    while q:
        st, trace = q.popleft()
        if not st.queue and not st.archived:
            if not st.core_open:
                return False, len(visited), f"I-B2 active thread closed via {trace}"
            if st.sync.caught < st.epoch:
                return False, len(visited), f"I-B2 active thread uncaught via {trace}"

        if len(st.queue) < 3 and st.clock < 5:
            t = st.clock + 1
            if not st.archived:
                arch_ev = ThreadUpdateEvent(
                    st.epoch, float(t), 1, 50, 100, None, True, None
                )
                push(
                    replace(
                        st,
                        clock=t,
                        archived=True,
                        sync=st.sync.on_enqueue(arch_ev),
                        queue=(*st.queue, arch_ev),
                    ),
                    trace,
                    f"enq_arch({t})",
                )
            else:
                unarch_ev = ThreadUpdateEvent(
                    st.epoch, float(t), 1, 50, 100, None, False, None
                )
                push(
                    replace(
                        st,
                        clock=t,
                        archived=False,
                        sync=st.sync.on_enqueue(unarch_ev),
                        queue=(*st.queue, unarch_ev),
                    ),
                    trace,
                    f"enq_unarch({t})",
                )
            if st.reconciles < 1:
                if st.archived:
                    rec_ev = ReconcileInactiveEvent(
                        st.epoch, float(st.clock), "p", "100"
                    )
                    push(
                        replace(
                            st,
                            clock=t,
                            reconciles=st.reconciles + 1,
                            queue=(*st.queue, rec_ev),
                        ),
                        trace,
                        f"enq_rec({st.epoch},{st.clock})",
                    )
                else:
                    syn_ev = SyncEvent(st.epoch, float(st.clock), "p", 100)
                    push(
                        replace(
                            st,
                            clock=t,
                            reconciles=st.reconciles + 1,
                            queue=(*st.queue, syn_ev),
                        ),
                        trace,
                        f"enq_sync({st.epoch},{st.clock})",
                    )

        if st.epoch < 2 and len(st.queue) < 3 and st.clock < 5:
            ne, t = st.epoch + 1, st.clock + 1
            if not st.archived:
                syn_ev = SyncEvent(ne, float(t), "p", 100)
                push(
                    replace(st, epoch=ne, clock=t, queue=(*st.queue, syn_ev)),
                    trace,
                    f"reconnect_live({ne})",
                )
            else:
                push(replace(st, epoch=ne, clock=t), trace, f"reconnect_arch({ne})")

        if st.queue:
            ev, rest = st.queue[0], st.queue[1:]
            if isinstance(ev, ReconcileInactiveEvent):
                closed = st.sync.should_reconcile_close(ev, st.epoch)
                push(
                    replace(
                        st, core_open=False if closed else st.core_open, queue=rest
                    ),
                    trace,
                    f"proc_rec(close={closed})",
                )
            elif isinstance(ev, SyncEvent):
                act = st.sync.decide_sync(ev, st.epoch, True)
                nsync = st.sync.mark_caught(st.epoch) if act == "catchup" else st.sync
                push(replace(st, sync=nsync, queue=rest), trace, f"proc_sync({act})")
                if act == "catchup" and should_abandon_backoff(st.queue, st.epoch):
                    push(replace(st, queue=rest), trace, "abandon_sync")
            elif isinstance(ev, ThreadUpdateEvent):
                act = st.sync.decide_update(ev, st.epoch, True)
                if act == "archive":
                    push(
                        replace(
                            st,
                            core_open=False,
                            sync=st.sync.mark_archived(ev.received_mono),
                            queue=rest,
                        ),
                        trace,
                        "proc_archive",
                    )
                elif act == "unarchive_catchup":
                    push(
                        replace(
                            st,
                            core_open=True,
                            sync=st.sync.mark_activity(ev.received_mono).mark_caught(
                                st.epoch
                            ),
                            queue=rest,
                        ),
                        trace,
                        "proc_unarchive_catchup",
                    )
                    if should_abandon_backoff(st.queue, st.epoch):
                        push(
                            replace(
                                st,
                                core_open=True,
                                sync=st.sync.mark_activity(ev.received_mono),
                                queue=rest,
                            ),
                            trace,
                            "abandon_unarchive",
                        )
                elif act == "unarchive":
                    push(
                        replace(
                            st,
                            core_open=True,
                            sync=st.sync.mark_activity(ev.received_mono),
                            queue=rest,
                        ),
                        trace,
                        "proc_unarchive",
                    )
                else:
                    push(replace(st, queue=rest), trace, f"proc_update({act})")

    return True, len(visited), "PASS"


def test_ingest_bfs_adopted_full_passes() -> None:
    ok, states, msg = run_ingest_bfs(mode="adopted")
    assert ok, f"Adopted ingest BFS failed after {states} states: {msg}"
    assert states >= 25


def test_ingest_bfs_adopted_ablate_target_epoch_fails() -> None:
    ok, _states, msg = run_ingest_bfs(mode="adopted", ablate_target_epoch=True)
    assert not ok, "ablate_target_epoch unexpectedly passed"
    assert "I-B2" in msg


def test_ingest_bfs_bot_created_1s_skew_full_passes() -> None:
    ok, states, msg = run_ingest_bfs(mode="bot_created")
    assert ok, f"Bot-created ingest BFS failed after {states} states: {msg}"
    assert states >= 15


def test_ingest_bfs_bot_created_ablate_persisted_floor_fails() -> None:
    ok, _states, msg = run_ingest_bfs(mode="bot_created", ablate_persisted_floor=True)
    assert not ok, "ablate_persisted_floor unexpectedly passed"
    assert "I-B2" in msg


def test_ingest_bfs_multipage_passes() -> None:
    ok, states, msg = run_ingest_bfs(mode="adopted", page_size=1)
    assert ok, f"Multipage ingest BFS failed after {states} states: {msg}"
    assert states >= 40


def test_b2_archive_ready_full_passes() -> None:
    ok, checks, msg = run_b2_archive_ready_checks()
    assert ok, f"B2 archive/READY checks failed ({checks}): {msg}"


@pytest.mark.parametrize(
    "ablation",
    [
        "ablate_sync_activity_guard",
        "ablate_reconcile_epoch_guard",
        "ablate_archive_epoch_guard",
        "ablate_archive_ts_guard",
        "ablate_abandon_msg_guard",
        "ablate_abandon_archive_ts_guard",
    ],
)
def test_b2_archive_ready_ablations_fail(ablation: str) -> None:
    ok, _checks, msg = run_b2_archive_ready_checks(**{ablation: True})
    assert not ok, f"Anti-vacuity ablation {ablation} unexpectedly passed"
    assert "I-B2" in msg


def test_archive_lifecycle_bfs_passes() -> None:
    ok, states, msg = run_archive_lifecycle_bfs()
    assert ok, f"Archive lifecycle BFS failed after {states} states: {msg}"
    assert states > 50
