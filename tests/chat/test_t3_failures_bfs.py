"""Exhaustive BFS model checkers + anti-vacuity ablations for `FailureTracker`."""

from __future__ import annotations

import collections
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import pytest

from agentkit.chat._t3_failures import FailureTracker, PendingFailure, SubLookup, SubRow

_CUTOFF = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
_SID = "s1"
_LATE_SID = "s_late"


def _th(
    sid: str,
    run_id: str,
    *,
    status: str = "failed",
    err: str | None = None,
    stop: bool = False,
) -> dict[str, Any]:
    data: dict[str, Any] = {"id": sid, "status": status, "latestRunId": run_id}
    if err is not None:
        data["lastErrorClass"] = err
    if stop:
        data["latestRunStopRequested"] = True
    return data


class _NoPopPending(dict[str, PendingFailure]):
    """Disables production `pending.pop` / `del pending[...]` for late-UL ablation."""

    def pop(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def __delitem__(self, key: str) -> None:
        return None


def _clone(tr: FailureTracker) -> FailureTracker:
    c = FailureTracker(settle_delay=0.0, history_cutoff=_CUTOFF)
    c.seeded, c.synced, c.last_seq = tr.seeded, tr.synced, tr.last_seq
    c.busy_sessions = set(tr.busy_sessions)
    c.pending = {
        k: PendingFailure(v.due, v.run_id, v.error_class, v.attempts)
        for k, v in tr.pending.items()
    }
    c.seeded_runs.update(tr.seeded_runs.items())
    c.notified.update(tr.notified.items())
    c.ul_suppressed.update(tr.ul_suppressed.items())
    return c


@dataclass(frozen=True, slots=True)
class _State:
    stage: int
    tr: FailureTracker
    d1: int
    d2: int

    def key(self) -> object:
        pend = tuple(
            sorted(
                (k, v.run_id, v.error_class, v.attempts)
                for k, v in self.tr.pending.items()
            )
        )
        return (
            self.stage,
            self.tr.seeded,
            self.tr.synced,
            pend,
            frozenset(self.tr.seeded_runs.keys()),
            frozenset(self.tr.notified.keys()),
            frozenset(self.tr.ul_suppressed.items()),
            self.d1,
            self.d2,
        )


def _subs(gens: dict[str, int], *, include_late: bool = False) -> SubLookup:
    rows = frozenset((tid, gen) for tid, gen in gens.items())
    late_rows: frozenset[SubRow] = (
        frozenset({("t_late", 1)}) if include_late else frozenset()
    )

    def lookup(sid: str) -> frozenset[SubRow]:
        if sid == _SID:
            return rows
        return late_rows if sid == _LATE_SID else frozenset()

    return lookup


def run_t3_watcher_bfs(
    *,
    ablate_seed_all: bool = False,
    ablate_late_ul_cancel: bool = False,
    ablate_non_ul_clear: bool = False,
    ablate_sub_gen: bool = False,
    ablate_reconnect_clear: bool = False,
    ablate_advance_ul_run_id: bool = False,
) -> tuple[bool, int, str]:
    """Exhaustive BFS driving production `FailureTracker` across failure states."""
    init = _State(0, FailureTracker(0.0, _CUTOFF), 0, 0)
    q: collections.deque[tuple[_State, tuple[str, ...]]] = collections.deque(
        [(init, ())]
    )
    visited = {init.key()}

    def push(nst: _State, trace: tuple[str, ...], act: str) -> None:
        key = nst.key()
        if key not in visited:
            visited.add(key)
            q.append((nst, (*trace, act)))

    stage_spec: dict[int, tuple[str, str | None, dict[str, int], int, int, int]] = {
        10: ("r1", "usage_limit", {"t1": 1, "t2": 1}, 1, 1, 20),
        25: ("r2", "usage_limit", {"t1": 1, "t2": 1}, 1, 1, 27),
        28: ("r2", "usage_limit", {"t1": 1, "t2": 1}, 1, 1, 30),
        30: ("r3", "permission_error", {"t1": 1, "t2": 1}, 2, 2, 40),
        40: ("r4", "usage_limit", {"t1": 1, "t2": 1}, 3, 3, 45),
        50: ("r5", "usage_limit", {"t1": 1, "t2": 1}, 4, 4, 55),
        60: (
            "r6",
            "usage_limit",
            {"t1": 1 if ablate_sub_gen else 2, "t2": 1},
            5,
            4,
            99,
        ),
    }

    while q:
        st, trace = q.popleft()
        tr = st.tr
        if st.stage == 0:
            nt = _clone(tr)
            snap = {
                _SID: _th(_SID, "r0", err="usage_limit"),
                _LATE_SID: _th(_LATE_SID, "r_late"),
            }
            nt.apply_snapshot(snap, 0.0, _subs({"t1": 1, "t2": 1}))
            nt.synced = True
            if ablate_seed_all:
                nt.seeded_runs.clear()
            nt.reconcile(
                _SID, _th(_SID, "r0", err="usage_limit"), 1.0, _subs({"t1": 1, "t2": 1})
            )
            nt.reconcile(
                _LATE_SID,
                _th(_LATE_SID, "r_late"),
                1.0,
                _subs({"t1": 1, "t2": 1}, include_late=True),
            )
            if nt.pending:
                return (
                    False,
                    len(visited),
                    f"I-D1 seeded run queued: {nt.pending} via {trace}",
                )
            push(replace(st, stage=1, tr=nt), trace, "seed_r0")
        elif st.stage == 1:
            nt = _clone(tr)
            lookup = _subs({"t1": 1, "t2": 1})
            nt.reconcile(_SID, _th(_SID, "r0b", err=None), 2.0, lookup)
            if ablate_late_ul_cancel:
                nt.pending = _NoPopPending(nt.pending)
            nt.reconcile(_SID, _th(_SID, "r0b", err="usage_limit"), 2.5, lookup)
            if _SID in nt.pending:
                return (
                    False,
                    len(visited),
                    f"I-D2 late ul failed to cancel pending via {trace}",
                )
            push(replace(st, stage=2, tr=nt), trace, "late_ul_cancel")
        elif st.stage == 2:
            nt = _clone(tr)
            nt.reconcile(
                _SID,
                _th(_SID, "r0b", status="completed"),
                3.0,
                _subs({"t1": 1, "t2": 1}),
            )
            push(replace(st, stage=10, tr=nt), trace, "recover_r0")
        elif st.stage in stage_spec:
            rid, err, gens, exp1, exp2, nxt = stage_spec[st.stage]
            lookup = _subs(gens)
            rows = lookup(_SID)
            nt = _clone(tr)
            ul_before = dict(nt.ul_suppressed.items())
            nt.reconcile(_SID, _th(_SID, rid, err=err), 10.0, lookup)
            if ablate_advance_ul_run_id and err == "usage_limit":
                for k, old_rid in ul_before.items():
                    if k in nt.ul_suppressed:
                        nt.ul_suppressed[k] = old_rid
            entry = nt.pending.pop(_SID, None)
            if entry is None:
                if st.d1 != exp1 or st.d2 != exp2:
                    msg = (
                        f"I-D2 stage {st.stage} got ({st.d1},{st.d2}) "
                        f"!= ({exp1},{exp2}) via {trace}"
                    )
                    return False, len(visited), msg
                push(replace(st, stage=nxt, tr=nt), trace, f"quiet({rid})")
                continue
            resolved = nt.resolve_due(_SID, entry, rows)
            assert resolved is not None
            _, targets = resolved
            tids = [t for t, _ in targets]
            if "t1" in tids and "t2" in tids:
                nt_p = _clone(nt)
                ul_snap = dict(nt_p.ul_suppressed.items())
                nt_p.mark_delivered(_SID, "t1", gens["t1"], entry)
                if ablate_non_ul_clear and err != "usage_limit":
                    nt_p.ul_suppressed.update(ul_snap)
                retry_entry = PendingFailure(
                    entry.due, entry.run_id, entry.error_class, entry.attempts
                )
                nt_p.retry_or_remember(_SID, retry_entry, [("t2", gens["t2"])], 11.0)
                push(_State(st.stage, nt_p, st.d1 + 1, st.d2), trace, f"partial({rid})")
            nt_ok = _clone(nt)
            ul_snap = dict(nt_ok.ul_suppressed.items())
            for tid, gen in targets:
                nt_ok.mark_delivered(_SID, tid, gen, entry)
            if ablate_non_ul_clear and err != "usage_limit":
                nt_ok.ul_suppressed.update(ul_snap)
            nd1 = st.d1 + ("t1" in tids)
            nd2 = st.d2 + ("t2" in tids)
            if nd1 > exp1 or nd2 > exp2:
                msg = (
                    f"I-D2/I-D3 stage {st.stage} over-delivered "
                    f"({nd1},{nd2}) > ({exp1},{exp2}) via {trace}"
                )
                return False, len(visited), msg
            push(_State(st.stage, nt_ok, nd1, nd2), trace, f"ok({rid})")
        elif st.stage == 20:
            nt = _clone(tr)
            nt.on_disconnect()
            nt.apply_snapshot(
                {_SID: _th(_SID, "r1", err="usage_limit")},
                20.0,
                _subs({"t1": 1, "t2": 1}),
            )
            nt.synced = True
            push(replace(st, stage=25, tr=nt), trace, "reconnect_same_r1")
        elif st.stage == 27:
            nt = _clone(tr)
            nt.on_disconnect()
            nt.apply_snapshot(
                {_SID: _th(_SID, "r2", err="usage_limit")},
                27.0,
                _subs({"t1": 1, "t2": 1}),
            )
            nt.synced = True
            push(replace(st, stage=28, tr=nt), trace, "reconnect_same_r2")
        elif st.stage == 45:
            nt = _clone(tr)
            ul_before = dict(nt.ul_suppressed.items())
            nt.on_disconnect()
            nt.apply_snapshot(
                {_SID: _th(_SID, "r5", err="usage_limit")},
                45.0,
                _subs({"t1": 1, "t2": 1}),
            )
            if ablate_reconnect_clear:
                nt.ul_suppressed.update(ul_before)
                nt.pending.pop(_SID, None)
            nt.synced = True
            push(replace(st, stage=50, tr=nt), trace, "reconnect_new_r5")
        elif st.stage == 55:
            push(replace(st, stage=60), trace, "resub_t1_gen2")

    return True, len(visited), "PASS"


def run_synced_gate_check(*, ablate_synced_gate: bool = False) -> tuple[bool, int, str]:
    """Verify pending failures never fire while unsynced before synchronized."""
    tr = FailureTracker(settle_delay=1.0, history_cutoff=_CUTOFF)
    lookup = _subs({"t1": 1})
    snap_item = {
        "kind": "snapshot",
        "snapshot": {"snapshotSequence": 1, "threads": []},
    }
    tr.handle_item(snap_item, 0.0, lookup)
    tr.handle_item({"kind": "synchronized"}, 0.0, lookup)
    fail_item = {
        "kind": "thread.updated",
        "sequence": 2,
        "location": "active",
        "thread": _th(_SID, "r1"),
    }
    tr.handle_item(fail_item, 1.0, lookup)
    assert _SID in tr.pending
    tr.on_disconnect()
    assert not tr.synced
    if ablate_synced_gate:
        tr.synced = True
    if tr.pop_due(10.0):
        return (
            False,
            2,
            "I-D1/I-D3 fired stale pending alert before reconnect synchronized!",
        )
    assert tr.poll_timeout(10.0) == 1.0
    retry_item = {
        "kind": "thread.updated",
        "sequence": 3,
        "location": "active",
        "thread": _th(_SID, "r2", status="running"),
    }
    tr.handle_item(retry_item, 10.0, lookup)
    tr.handle_item({"kind": "synchronized"}, 10.0, lookup)
    assert tr.synced and not tr.pending
    return True, 2, "PASS"


def test_t3_watcher_bfs_full_model_passes() -> None:
    ok, states, msg = run_t3_watcher_bfs()
    assert ok, msg
    assert states >= 20


@pytest.mark.parametrize(
    ("flag", "expected_inv"),
    [
        ("ablate_seed_all", "I-D1"),
        ("ablate_late_ul_cancel", "I-D2"),
        ("ablate_non_ul_clear", "I-D2"),
        ("ablate_sub_gen", "I-D2"),
        ("ablate_reconnect_clear", "I-D2"),
        ("ablate_advance_ul_run_id", "I-D2"),
    ],
)
def test_t3_watcher_bfs_ablations_fail(flag: str, expected_inv: str) -> None:
    ok, _, msg = run_t3_watcher_bfs(**{flag: True})
    assert not ok, f"ablation {flag} unexpectedly passed!"
    assert expected_inv in msg


def test_t3_watcher_synced_gate_and_ablation() -> None:
    ok, _, msg = run_synced_gate_check()
    assert ok, msg
    ok_ab, _, msg_ab = run_synced_gate_check(ablate_synced_gate=True)
    assert not ok_ab
    assert "I-D1" in msg_ab
