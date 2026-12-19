"""Exhaustive BFS and anti-vacuity ablation tests driving `agentkit.chat._names_thread`."""

from __future__ import annotations

import collections
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import pytest

from agentkit.chat._names_model import (
    Archived,
    Limits,
    Live,
    TitleSnapshot,
    WriteOk,
    WriteRefused,
    WriteUnclear,
)
from agentkit.chat._names_thread import Effect, NameAutomaton, NameState

_NOW = 100.0
_BFS_LIM = Limits(
    delay=1.0, unblock_delay=1.0, hold=0.0, window=600.0, cap=4, reserve=0
)


class _PlainCodec:
    """Identity `NameCodec` for finite-state BFS over base titles."""

    def compose(self, base: str, badge: str) -> str:
        return f"{badge}{base}"

    def split(self, name: str, managed: bool) -> tuple[str, str]:
        return "", name

    def matches_base(self, base: str, wire_name: str, managed: bool) -> bool:
        return base == wire_name

    def urgent(self, badge: str) -> bool:
        return False


_AUTO = NameAutomaton(_BFS_LIM, _PlainCodec())


@dataclass(frozen=True, slots=True)
class _BfsState:
    disc: str
    archived: bool
    core_t: str
    core_auto: bool
    shown: frozenset[str]
    ns: NameState
    unclear_wait: bool
    settling_unclear: bool
    late_apply: str | None
    op: tuple[Any, ...] | None
    auto_done: bool
    human_t: str | None
    h_cnt: int
    b_writes: int
    restarted: bool


def _snap(st: _BfsState) -> TitleSnapshot:
    return TitleSnapshot(
        title=st.core_t,
        title_auto=0 if st.core_auto else None,
        title_shown=tuple(sorted(st.shown)),
    )


def _apply_effects(
    st: _BfsState,
    effs: Sequence[Effect],
    *,
    ablate_ok_shrink: bool = False,
    ablate_4xx_unrecord: bool = False,
    from_ok: bool = False,
) -> _BfsState:
    core_t, core_auto, shown, uw = st.core_t, st.core_auto, st.shown, st.unclear_wait
    for eff in effs:
        if eff.kind == "adopt":
            core_t, core_auto, shown = eff.text, False, frozenset({eff.text})
        elif eff.kind == "confirm":
            if not (from_ok and ablate_ok_shrink):
                shown = frozenset({eff.text})
        elif eff.kind == "unrecord":
            if not ablate_4xx_unrecord:
                shown = shown - {eff.text}
        elif eff.kind in ("commit", "rollback"):
            uw = False
    return replace(st, core_t=core_t, core_auto=core_auto, shown=shown, unclear_wait=uw)


def _enqueue(
    q: collections.deque[tuple[_BfsState, tuple[str, ...]]],
    visited: set[_BfsState],
    nst: _BfsState,
    trace: tuple[str, ...],
    act: str,
) -> None:
    if nst not in visited:
        visited.add(nst)
        q.append((nst, (*trace, act)))


def check_names_v2_prod(
    *,
    ablate_stale_read_guard: bool = False,
    ablate_ok_shrink: bool = False,
    ablate_4xx_unrecord: bool = False,
    ablate_unclear_wait: bool = False,
    ablate_parked_read: bool = False,
    ablate_write_gen: bool = False,
    ablate_shrink_before_clear: bool = False,
) -> tuple[bool, int, str]:
    """Exhaustive BFS driving production `_names_thread` transitions directly."""
    init = _BfsState(
        disc="a",
        archived=False,
        core_t="a",
        core_auto=True,
        shown=frozenset({"a"}),
        ns=NameState(need_read=False, need_write=False),
        unclear_wait=False,
        settling_unclear=False,
        late_apply=None,
        op=None,
        auto_done=False,
        human_t=None,
        h_cnt=0,
        b_writes=0,
        restarted=False,
    )
    q: collections.deque[tuple[_BfsState, tuple[str, ...]]] = collections.deque(
        [(init, ())]
    )
    visited = {init}

    while q:
        st, trace = q.popleft()
        if st.h_cnt == 0 and not st.core_auto:
            return False, len(visited), f"I-C1 self-adopted via {trace}"
        if len(st.shown) > 2:
            return False, len(visited), f"I-C1 |S|={len(st.shown)} > 2 via {trace}"

        due = st.ns.next_read_at(read_at=(_NOW + 60.0 if st.unclear_wait else 0.0))
        if ablate_parked_read and st.ns.park is not None:
            due = math.inf
        can_read = st.op is None and due <= _NOW
        idle = (
            st.op is None
            and st.late_apply is None
            and not st.unclear_wait
            and not can_read
        )
        if idle:
            if st.human_t is not None:
                if st.core_t != st.human_t or st.core_auto:
                    return False, len(visited), f"I-C2 human lost via {trace}"
                if not st.archived and st.disc != st.human_t:
                    return False, len(visited), f"I-C2 discord diverged via {trace}"
            elif not st.archived and st.disc != st.core_t:
                return False, len(visited), f"I-C3 not converged via {trace}"

        # 0. Late commit or drop of Unclear PATCH.
        if st.late_apply is not None:
            if not st.archived:
                ns_tu, _ = st.ns.on_thread_update()
                _enqueue(
                    q,
                    visited,
                    replace(st, disc=st.late_apply, ns=ns_tu, late_apply=None),
                    trace,
                    f"late_apply({st.late_apply})",
                )
            _enqueue(q, visited, replace(st, late_apply=None), trace, "late_drop")

        # 1. AutoTitle sets "b" once.
        if not st.auto_done and st.core_auto and st.core_t == "a":
            ns_t, _ = st.ns.on_title(_NOW)
            _enqueue(
                q,
                visited,
                replace(st, core_t="b", ns=ns_t, auto_done=True),
                trace,
                "auto(b)",
            )

        # 2. Human rename outside X7 GET-to-PATCH/unclear window.
        op = st.op
        in_x7 = op is not None and op[0] in ("plan", "patch")
        if st.h_cnt < 1 and not in_x7 and st.late_apply is None:
            for ht in ("h", "a", "b"):
                if ht == st.disc:
                    continue
                if ht == "b" and not (trace and trace[-1] == "patch_4xx"):
                    continue
                if ht == "a" and st.settling_unclear:
                    continue
                ns_tu, _ = st.ns.on_thread_update()
                _enqueue(
                    q,
                    visited,
                    replace(st, disc=ht, ns=ns_tu, human_t=ht, h_cnt=st.h_cnt + 1),
                    trace,
                    f"human({ht})",
                )

        # 2b. Archive / unarchive toggle.
        if (
            not in_x7
            and op is None
            and not st.archived
            and st.b_writes <= 1
            and st.ns.write_gen < 2
        ):
            ns_tu, _ = st.ns.on_thread_update(archived=True)
            _enqueue(q, visited, replace(st, archived=True, ns=ns_tu), trace, "archive")
        if (
            not in_x7
            and op is None
            and st.archived
            and st.ns.park == "archived"
            and st.ns.write_gen < 2
        ):
            ns_tu, _ = st.ns.on_thread_update(archived=False)
            _enqueue(
                q, visited, replace(st, archived=False, ns=ns_tu), trace, "unarchive"
            )

        # 3. Unclear settle timer U elapses.
        if st.unclear_wait and op is None and st.late_apply is None:
            _enqueue(
                q,
                visited,
                replace(
                    st,
                    ns=replace(st.ns, need_read=True),
                    unclear_wait=False,
                    late_apply=None,
                ),
                trace,
                "unclear_elapsed",
            )

        # 4. Start C1 GET via production `NameState.begin_read`.
        if can_read:
            ns_r, get_wgen = st.ns.begin_read()
            _enqueue(
                q,
                visited,
                replace(st, ns=ns_r, op=("get", get_wgen, st.disc, st.archived)),
                trace,
                f"start_get({st.disc},arch={st.archived})",
            )

        # 5a. Complete C1 GET -> C2 classify via production `NameAutomaton.on_read`.
        if op is not None and op[0] == "get":
            _, get_wgen, snap_name, snap_arch = op
            ns_in = (
                replace(st.ns, need_read=False) if ablate_stale_read_guard else st.ns
            )
            out = Archived(snap_name) if snap_arch else Live(snap_name)
            ns_after, effs, live_name = _AUTO.on_read(ns_in, out, get_wgen, _snap(st))
            if ablate_stale_read_guard and st.ns.need_read:
                ns_after = replace(ns_after, need_read=True)
            st_eff = _apply_effects(st, effs)
            if live_name is None:
                discarded = st.ns.need_read and not ablate_stale_read_guard
                _enqueue(
                    q,
                    visited,
                    replace(
                        st_eff,
                        ns=ns_after,
                        settling_unclear=st.settling_unclear if discarded else False,
                        op=None,
                    ),
                    trace,
                    "discard_stale_get" if discarded else "get_archived",
                )
            else:
                _enqueue(
                    q,
                    visited,
                    replace(
                        st_eff,
                        ns=ns_after,
                        settling_unclear=False,
                        op=("plan", live_name, ns_after, _snap(st_eff)),
                    ),
                    trace,
                    "get_to_plan",
                )

        # 5b. Execute C3 plan via production `NameAutomaton.plan_write`.
        if op is not None and op[0] == "plan":
            _, live_name, snap_st, ts = op
            ss_eff = (
                replace(snap_st, write_gen=st.ns.write_gen)
                if ablate_write_gen
                else snap_st
            )
            ns_in = (
                replace(st.ns, need_read=False) if ablate_stale_read_guard else st.ns
            )
            ns_p, inflight = _AUTO.plan_write(ns_in, live_name, ss_eff, ts, (), _NOW)
            if ablate_stale_read_guard and st.ns.need_read:
                ns_p = replace(ns_p, need_read=True)
            if inflight is None:
                _enqueue(
                    q,
                    visited,
                    replace(st, ns=ns_p, settling_unclear=False, op=None),
                    trace,
                    "plan_none",
                )
            elif st.b_writes < 2:
                shown = st.shown | {inflight.base} if inflight.added else st.shown
                _enqueue(
                    q,
                    visited,
                    replace(
                        st,
                        shown=shown,
                        unclear_wait=not ablate_unclear_wait,
                        ns=ns_p,
                        settling_unclear=False,
                        op=("patch", inflight, False),
                        b_writes=st.b_writes + 1,
                    ),
                    trace,
                    f"start_patch({inflight.target})",
                )

        # 6. Complete C3 PATCH via production `NameAutomaton.on_write`.
        if op is not None and op[0] == "patch":
            _, inflight, applied = op
            if not applied:
                if not st.archived:
                    ns_tu, _ = st.ns.on_thread_update()
                    _enqueue(
                        q,
                        visited,
                        replace(
                            st,
                            disc=inflight.target,
                            ns=ns_tu,
                            op=("patch", inflight, True),
                        ),
                        trace,
                        f"patch_apply({inflight.target})",
                    )
                ref_out = WriteRefused("archived" if st.archived else "error")
                ns_ref, effs_ref = _AUTO.on_write(
                    st.ns, inflight, ref_out, (inflight.slot,), _NOW
                )
                st_ref = _apply_effects(
                    st, effs_ref, ablate_4xx_unrecord=ablate_4xx_unrecord
                )
                _enqueue(
                    q,
                    visited,
                    replace(st_ref, ns=ns_ref, settling_unclear=False, op=None),
                    trace,
                    "patch_4xx",
                )
                ns_unc, effs_unc = _AUTO.on_write(
                    st.ns, inflight, WriteUnclear(), (inflight.slot,), _NOW
                )
                assert effs_unc == ()
                _enqueue(
                    q,
                    visited,
                    replace(
                        st,
                        ns=ns_unc,
                        unclear_wait=not ablate_unclear_wait,
                        settling_unclear=True,
                        late_apply=inflight.target,
                        op=None,
                    ),
                    trace,
                    "patch_unclear_pending",
                )
            else:
                inf_eff = (
                    replace(
                        inflight,
                        state=replace(inflight.state, write_gen=st.ns.write_gen),
                    )
                    if ablate_write_gen
                    else inflight
                )
                ns_ok, effs_ok = _AUTO.on_write(
                    st.ns, inf_eff, WriteOk(), (inflight.slot,), _NOW
                )
                assert len(effs_ok) == 2
                assert effs_ok[0].kind == "confirm"
                assert effs_ok[1].kind == "commit"
                ordered = (
                    (effs_ok[1], effs_ok[0]) if ablate_shrink_before_clear else effs_ok
                )
                st_mid = _apply_effects(
                    st, (ordered[0],), ablate_ok_shrink=ablate_ok_shrink, from_ok=True
                )
                _enqueue(
                    q,
                    visited,
                    replace(
                        st_mid, settling_unclear=False, op=("ok_mid", ordered[1], ns_ok)
                    ),
                    trace,
                    (
                        "patch_ok_clear_first"
                        if ablate_shrink_before_clear
                        else "patch_ok_shrink_first"
                    ),
                )
                ns_unc, _ = _AUTO.on_write(
                    st.ns, inflight, WriteUnclear(), (inflight.slot,), _NOW
                )
                _enqueue(
                    q,
                    visited,
                    replace(
                        st,
                        ns=ns_unc,
                        unclear_wait=not ablate_unclear_wait,
                        settling_unclear=True,
                        late_apply=None,
                        op=None,
                    ),
                    trace,
                    "patch_unclear_applied",
                )

        if op is not None and op[0] == "ok_mid":
            _, second_eff, ns_ok = op
            st_done = _apply_effects(
                st, (second_eff,), ablate_ok_shrink=ablate_ok_shrink, from_ok=True
            )
            _enqueue(
                q,
                visited,
                replace(st_done, ns=ns_ok, settling_unclear=False, op=None),
                trace,
                "patch_ok_done",
            )

        # 7. Restart (idle, crash mid-PATCH, or crash between Core shrink & ledger clear).
        if not st.restarted and (op is None or op[0] in ("patch", "ok_mid")):
            mid_patch = op is not None and op[0] == "patch"
            uw_after = (
                (st.unclear_wait or mid_patch) if not ablate_unclear_wait else False
            )
            su_after = st.settling_unclear or mid_patch
            la_after = (
                op[1].target
                if (op is not None and op[0] == "patch" and not op[2])
                else st.late_apply
            )
            _enqueue(
                q,
                visited,
                replace(
                    st,
                    ns=NameState.initial(reconcile=False),
                    unclear_wait=uw_after,
                    settling_unclear=su_after,
                    late_apply=la_after,
                    op=None,
                    restarted=True,
                ),
                trace,
                "restart",
            )

    return True, len(visited), "PASS"


def test_names_v2_bfs_full_passes() -> None:
    ok, states, msg = check_names_v2_prod()
    assert ok, f"Full BFS failed after {states} states: {msg}"
    assert states > 100


@pytest.mark.parametrize(
    "ablation",
    [
        "ablate_stale_read_guard",
        "ablate_ok_shrink",
        "ablate_4xx_unrecord",
        "ablate_unclear_wait",
        "ablate_parked_read",
        "ablate_write_gen",
        "ablate_shrink_before_clear",
    ],
)
def test_names_v2_bfs_ablations_fail(ablation: str) -> None:
    ok, _states, _msg = check_names_v2_prod(**{ablation: True})
    assert not ok, f"Anti-vacuity ablation {ablation} unexpectedly passed"
