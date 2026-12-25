"""Exhaustive BFS model checkers + anti-vacuity ablations for `_router_automaton`."""

from __future__ import annotations

import collections
import contextlib
from collections.abc import Generator
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import pytest

from agentkit.chat import _router_automaton as ra
from agentkit.chat._router_automaton import (
    BatchSig,
    DrainStep,
    RouterAutomaton,
    Row,
    RowKey,
    Token,
    batch_sig,
    due,
    unread,
)
from agentkit.chat._router_typing import TypingAutomaton
from agentkit.chat._types import LogEntry, Message, ThreadLog, ThreadStatus

_TID = "t1"
_InFlight = tuple[Token, Literal["spawn", "turn"], RowKey, BatchSig, int, bool]
_Seen = tuple[tuple[str, frozenset[int]], ...]


class _DueFn(Protocol):
    def __call__(self, row: Row, log: ThreadLog) -> bool: ...


def _always_false(row: Row, log: ThreadLog) -> bool:
    del row, log
    return False


def _always_true(row: Row, log: ThreadLog) -> bool:
    del row, log
    return True


def _due_any_user(row: Row, log: ThreadLog) -> bool:
    return any(m.role == "user" for m in unread(row, log))


@dataclass(frozen=True, slots=True)
class _DeliveryState:
    msgs: tuple[bool, ...]
    status: ThreadStatus
    a: RouterAutomaton
    infl: tuple[_InFlight, ...]
    seen: _Seen
    attempted: frozenset[int]
    next_s: int
    sub_ops: int
    restarted: bool
    opened_p: bool

    def key(self) -> object:
        rows_k = tuple(
            (r.session_id, r.cur, r.fresh, r.as_id)
            for r in self.a.rows_for_thread(_TID)
        )
        return (
            self.msgs,
            self.status,
            rows_k,
            frozenset(self.a.busy),
            self.infl,
            frozenset(self.a.failed.items()),
            self.seen,
            self.attempted,
            self.next_s,
            self.sub_ops,
            self.restarted,
            self.opened_p,
        )


def _make_log(msgs: tuple[bool, ...]) -> ThreadLog:
    return ThreadLog(
        tuple(
            LogEntry(
                Message(
                    id=f"m{i}",
                    role="user",
                    text=f"msg {i}",
                    ts=f"2026-01-01T00:00:{i:02d}Z",
                    author_id="user",
                    addressed=addr,
                )
            )
            for i, addr in enumerate(msgs)
        )
    )


def _clone(a: RouterAutomaton) -> RouterAutomaton:
    c = RouterAutomaton(a.all_rows(), next_sub_gen=a.next_sub_gen)
    c.busy, c.failed = set(a.busy), dict(a.failed)
    c.opening_subs, c.busy_sessions = dict(a.opening_subs), set(a.busy_sessions)
    c.closed = a.closed
    c.typing = TypingAutomaton(dict(a.typing.have_map), dict(a.typing.flight_map))
    return c


def _infl_key(item: _InFlight) -> tuple[tuple[int, str], str, tuple[str, str]]:
    tok = item[0]
    tkey = (0, tok[1]) if isinstance(tok, tuple) else (1, tok)
    return (tkey, item[1], (item[2][0], item[2][1] or ""))


def _to_infl(step: DrainStep, *, is_prompt: bool) -> _InFlight:
    return (
        step.row.token,
        step.kind,
        step.row.key,
        step.sig_snap,
        -1 if step.kind == "spawn" else step.batch_end_pos,
        is_prompt,
    )


def _user_pos(step: DrainStep, log: ThreadLog) -> frozenset[int]:
    return frozenset(
        pos
        for msg in step.batch
        if msg.role == "user" and (pos := log.pos(msg.id)) is not None
    )


@contextlib.contextmanager
def _due_override(override: _DueFn | None) -> Generator[None]:
    if override is None:
        yield
        return
    saved = ra.due
    ra.due = override
    try:
        yield
    finally:
        ra.due = saved


def _continue_drain(
    a: RouterAutomaton,
    tok: Token,
    log: ThreadLog,
    rem: tuple[_InFlight, ...],
    attempted: frozenset[int],
    due_ov: _DueFn | None,
) -> tuple[tuple[_InFlight, ...], frozenset[int]]:
    with _due_override(due_ov):
        nxt = a.pick_drain_step(tok, {_TID: log})
    if nxt is not None:
        return (
            tuple(sorted(rem + (_to_infl(nxt, is_prompt=False),), key=_infl_key)),
            attempted | _user_pos(nxt, log),
        )
    return rem, attempted


def run_delivery_bfs(
    *,
    max_msgs: int = 3,
    max_sub_ops: int = 2,
    allow_unaddressed: bool = False,
    ablate_dormant_vacant: bool = False,
    ablate_sig_snap: bool = False,
    ablate_b0_crash_repair: bool = False,
    ablate_stale_spawn_due: bool = False,
    ablate_readd_done_gate: bool = False,
    ablate_addressed_due: bool = False,
) -> tuple[bool, int, str]:
    """Exhaustive BFS driving production `RouterAutomaton` across Spec A v2."""
    log_cache: dict[tuple[bool, ...], ThreadLog] = {}

    def get_log(msgs: tuple[bool, ...]) -> ThreadLog:
        if (lg := log_cache.get(msgs)) is None:
            lg = log_cache[msgs] = _make_log(msgs)
        return lg

    init = _DeliveryState(
        (), "open", RouterAutomaton(), (), (), frozenset(), 0, 0, False, False
    )
    q: collections.deque[tuple[_DeliveryState, tuple[str, ...]]] = collections.deque(
        [(init, ())]
    )
    visited = {init.key()}

    def push(nst: _DeliveryState, base: tuple[str, ...], act: str) -> None:
        key = nst.key()
        if key not in visited:
            visited.add(key)
            q.append((nst, base + (act,)))

    def step_ov(status: ThreadStatus) -> _DueFn | None:
        if ablate_readd_done_gate and status == "done":
            return _always_false
        return _due_any_user if ablate_addressed_due else None

    while q:
        st, trace = q.popleft()
        a, log, n_msgs = st.a, get_log(st.msgs), len(st.msgs)
        seen_map = dict(st.seen)
        rows = a.rows_for_thread(_TID)
        real_rows = [r for r in rows if r.session_id is not None]
        vac_rows = [r for r in rows if r.session_id is None]

        # I-A2: clean row invariants & single execution
        if len(vac_rows) > 1 or (vac_rows and real_rows):
            return False, len(visited), f"I-A2 mixed rows: {rows} via {trace}"
        if len({r.session_id for r in real_rows}) != len(real_rows):
            return False, len(visited), f"I-A2 dup session: {rows} via {trace}"
        if any(r.sub_gen != 0 for r in vac_rows) or any(
            r.sub_gen <= 0 for r in real_rows
        ):
            return False, len(visited), f"I-A2 bad sub_gen: {rows} via {trace}"
        if a.busy != {x[0] for x in st.infl} or len(a.busy) != len(st.infl):
            return (
                False,
                len(visited),
                f"I-A2 busy mismatch: {a.busy} vs {st.infl} via {trace}",
            )

        # I-A1: cursor soundness
        for r in real_rows:
            s_seen = seen_map.get(r.as_id, frozenset())
            for i in range(min(r.cur + 1, n_msgs)):
                if i not in s_seen:
                    return False, len(visited), f"I-A1 skipped {i} for {r} via {trace}"

        ov = step_ov(st.status)
        due_fn = ov or due
        eligible = [
            r
            for r in rows
            if due_fn(r, log)
            and r.token not in a.busy
            and a.failed.get(r.key) != batch_sig(r, log)
        ]

        # I-A3: in quiescence (open or done), no addressed human message may be stranded
        if not a.busy and not eligible:
            if any(st.msgs) and not rows:
                return (
                    False,
                    len(visited),
                    f"I-A3 0 rows with msgs={st.msgs} via {trace}",
                )
            all_seen: set[int] = set().union(*seen_map.values()) if seen_map else set()
            for i, is_addr in enumerate(st.msgs):
                if is_addr and i not in all_seen:
                    mid = f"m{i}"
                    covered = any(
                        mid in batch_sig(r, log)
                        and a.failed.get(r.key) == batch_sig(r, log)
                        for r in rows
                    )
                    if not covered or i not in st.attempted:
                        return (
                            False,
                            len(visited),
                            f"I-A3 stranded msg {i} (status={st.status}) via {trace}",
                        )

        # 0. A5 open_thread --prompt once from empty state
        if n_msgs == 0 and not rows and not st.opened_p:
            na = _clone(a)
            na.open_thread_init(_TID)
            na.open_thread_finalize(_TID, -1, with_prompt=True)
            entry: _InFlight = (("spawn", _TID), "spawn", (_TID, None), (), -1, True)
            push(replace(st, a=na, infl=(entry,), opened_p=True), trace, "open_prompt")

        # 1. A1 ingest_message (addressed reopens done -> open; passive keeps status) + B0 crash
        if n_msgs < max_msgs:
            for is_addr in (True, False) if allow_unaddressed else (True,):
                nmsgs = st.msgs + (is_addr,)
                nstatus: ThreadStatus = "open" if is_addr else st.status
                tag = f"ingest({n_msgs})" if is_addr else f"passive({n_msgs})"
                na = _clone(a)
                na.on_ingest(_TID)
                push(replace(st, msgs=nmsgs, status=nstatus, a=na), trace, tag)
                if not rows and not st.restarted:
                    na2 = RouterAutomaton(a.all_rows(), next_sub_gen=a.next_sub_gen)
                    if not ablate_b0_crash_repair:
                        na2.reset_and_repair({_TID: (nstatus, get_log(nmsgs))})
                    push(
                        replace(
                            st,
                            msgs=nmsgs,
                            status=nstatus,
                            a=na2,
                            infl=(),
                            restarted=True,
                        ),
                        trace,
                        f"b0_crash({n_msgs},a={int(is_addr)})",
                    )

        # 1b. Close thread (status -> "done") anytime
        if st.status == "open" and n_msgs > 0:
            push(replace(st, status="done", a=_clone(a)), trace, "close_done")

        # 2. A5 subscribe
        if st.sub_ops < max_sub_ops and st.next_s < 2:
            sid = f"s{st.next_s}"
            na = _clone(a)
            with _due_override(ov):
                na.subscribe(_TID, sid, log)
            nr = na.row_for(_TID, sid)
            assert nr is not None
            nseen = dict(seen_map)
            nseen[nr.as_id] = frozenset(range(max(0, nr.cur + 1)))
            push(
                replace(
                    st,
                    a=na,
                    seen=tuple(sorted(nseen.items())),
                    next_s=st.next_s + 1,
                    sub_ops=st.sub_ops + 1,
                ),
                trace,
                f"sub({sid})",
            )

        # 3. A5 unsubscribe
        if st.sub_ops < max_sub_ops:
            for r in real_rows:
                assert r.session_id is not None
                na = _clone(a)
                na.unsubscribe(_TID, r.session_id)
                if ablate_dormant_vacant and na.row_for(_TID, None) is not None:
                    na.rows.pop(_TID, None)
                push(
                    replace(st, a=na, sub_ops=st.sub_ops + 1),
                    trace,
                    f"unsub({r.session_id})",
                )

        # 4. A2 wake + A3 pick_drain_step for eligible due rows
        for r in eligible:
            if not any(st.msgs[i] for i in range(max(0, r.cur + 1), n_msgs)):
                return False, len(visited), f"I-A2 passive wake: {r} via {trace}"
            na = _clone(a)
            na.busy.add(r.token)
            with _due_override(ov):
                step = na.pick_drain_step(r.token, {_TID: log})
            assert step is not None
            ninfl = tuple(
                sorted(st.infl + (_to_infl(step, is_prompt=False),), key=_infl_key)
            )
            push(
                replace(
                    st, a=na, infl=ninfl, attempted=st.attempted | _user_pos(step, log)
                ),
                trace,
                f"start({r.token})",
            )

        # 5. Complete in-flight ops
        for idx, item in enumerate(st.infl):
            tok, kind, rk, sig_snap, bend, is_pr = item
            rem = st.infl[:idx] + st.infl[idx + 1 :]
            if kind == "spawn":
                if st.next_s < 2:
                    sid = f"s{st.next_s}"
                    na = _clone(a)
                    vac_before = na.row_for(_TID, None)
                    was_due = vac_before is not None and due_fn(vac_before, log)
                    if is_pr:
                        claimed = na.claim_spawn(_TID, sid, None)
                    else:
                        s_ov = _always_true if ablate_stale_spawn_due else ov
                        with _due_override(s_ov):
                            claimed = na.claim_spawn(_TID, sid, log)
                    if claimed is not None:
                        if not is_pr and not was_due:
                            err = f"I-A2 stale spawn: {vac_before} via {trace}"
                            return False, len(visited), err
                        nr = na.row_for(_TID, claimed)
                        assert nr is not None
                        nseen = dict(seen_map)
                        nseen[nr.as_id] = frozenset(range(max(0, nr.cur + 1)))
                        if is_pr:
                            pstep, handoff = na.prompt_prepare_turn(
                                _TID, claimed, {_TID: log}
                            )
                            assert pstep is not None and not handoff
                            ninfl = tuple(
                                sorted(
                                    rem + (_to_infl(pstep, is_prompt=True),),
                                    key=_infl_key,
                                )
                            )
                            natt = st.attempted | _user_pos(pstep, log)
                            act = f"spawn_ok_pt({sid})"
                        else:
                            ninfl, natt = _continue_drain(
                                na, claimed, log, rem, st.attempted, ov
                            )
                            act = f"spawn_ok({sid})"
                        push(
                            replace(
                                st,
                                a=na,
                                infl=ninfl,
                                seen=tuple(sorted(nseen.items())),
                                attempted=natt,
                                next_s=st.next_s + 1,
                            ),
                            trace,
                            act,
                        )
                    else:
                        push(replace(st, a=na, infl=rem), trace, "spawn_discard")
                elif is_pr or not vac_rows or not due_fn(vac_rows[0], log):
                    na = _clone(a)
                    na.release_busy((tok,))
                    push(replace(st, a=na, infl=rem), trace, "spawn_abort")

                na = _clone(a)
                if is_pr:
                    na.release_busy((tok,))
                    push(replace(st, a=na, infl=rem), trace, "spawn_pt_fail")
                else:
                    cur_v = na.row_for(_TID, None)
                    rec_sig = (
                        batch_sig(cur_v, log)
                        if (ablate_sig_snap and cur_v is not None)
                        else sig_snap
                    )
                    na.mark_failed(_TID, None, rec_sig)
                    ninfl, natt = _continue_drain(na, tok, log, rem, st.attempted, ov)
                    push(
                        replace(st, a=na, infl=ninfl, attempted=natt),
                        trace,
                        "spawn_fail",
                    )
            else:
                sid = rk[1]
                assert sid is not None
                na = _clone(a)
                cur_r = na.row_for(_TID, sid)
                nseen = dict(seen_map)
                if cur_r is not None and bend >= 0:
                    nseen[cur_r.as_id] = nseen.get(
                        cur_r.as_id, frozenset()
                    ) | frozenset(range(cur_r.cur + 1, bend + 1))
                na.advance_cursor(_TID, sid, bend, log, turn_ok=True)
                with _due_override(ov):
                    drop_pr = is_pr and not na.handoff_or_drop(sid, {_TID: log})
                if drop_pr:
                    ninfl, natt = rem, st.attempted
                else:
                    ninfl, natt = _continue_drain(na, sid, log, rem, st.attempted, ov)
                push(
                    replace(
                        st,
                        a=na,
                        infl=ninfl,
                        seen=tuple(sorted(nseen.items())),
                        attempted=natt,
                    ),
                    trace,
                    f"turn_ok({sid})",
                )

                na2 = _clone(a)
                if is_pr:
                    with _due_override(ov):
                        more = na2.handoff_or_drop(sid, {_TID: log})
                    ninfl2, natt2 = (
                        _continue_drain(na2, sid, log, rem, st.attempted, ov)
                        if more
                        else (rem, st.attempted)
                    )
                    act = f"turn_pt_fail({sid})"
                else:
                    cur_r2 = na2.row_for(_TID, sid)
                    rec_sig = (
                        batch_sig(cur_r2, log)
                        if (ablate_sig_snap and cur_r2 is not None)
                        else sig_snap
                    )
                    na2.mark_failed(_TID, sid, rec_sig)
                    ninfl2, natt2 = _continue_drain(
                        na2, sid, log, rem, st.attempted, ov
                    )
                    act = f"turn_fail({sid})"
                push(replace(st, a=na2, infl=ninfl2, attempted=natt2), trace, act)

        # 6. Restart once
        if not st.restarted:
            na = RouterAutomaton(a.all_rows(), next_sub_gen=a.next_sub_gen)
            if not ablate_b0_crash_repair:
                na.reset_and_repair({_TID: (st.status, log)})
            push(replace(st, a=na, infl=(), restarted=True), trace, "restart")

    return True, len(visited), "PASS"


def test_delivery_bfs_full_model_passes() -> None:
    ok, states, msg = run_delivery_bfs()
    assert ok, msg
    assert states > 1000


def test_delivery_bfs_with_unaddressed_messages_passes() -> None:
    ok, states, msg = run_delivery_bfs(
        max_msgs=3, max_sub_ops=1, allow_unaddressed=True
    )
    assert ok, msg
    assert states > 1000


@pytest.mark.parametrize(
    ("kwargs", "expected_inv"),
    [
        ({"ablate_dormant_vacant": True}, "I-A3"),
        ({"ablate_sig_snap": True}, "I-A3"),
        ({"ablate_b0_crash_repair": True}, "I-A3"),
        ({"ablate_stale_spawn_due": True}, "I-A2"),
        ({"ablate_readd_done_gate": True}, "I-A3"),
        (
            {
                "max_msgs": 2,
                "max_sub_ops": 1,
                "allow_unaddressed": True,
                "ablate_addressed_due": True,
            },
            "I-A2",
        ),
    ],
)
def test_delivery_bfs_ablations_fail(kwargs: dict[str, Any], expected_inv: str) -> None:
    ok, _, msg = run_delivery_bfs(**kwargs)
    assert not ok, f"ablation {kwargs} unexpectedly passed!"
    assert expected_inv in msg
