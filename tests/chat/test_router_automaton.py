"""Unit tests for Spec A v2 delivery and Spec T typing pure automata."""

from __future__ import annotations

import collections

import pytest

from agentkit.chat._router_automaton import (
    TAIL_MESSAGES,
    RouterAutomaton,
    Row,
    TypingAutomaton,
    TypingFlight,
    TypingHave,
    batch_sig,
    due,
    earlier,
    migrate_v1_rows,
    own_end,
    unread,
    vacant_row,
)
from agentkit.chat._types import (
    LogEntry,
    Message,
    Subscription,
    ThreadLog,
    ThreadStatus,
)


def _msg(
    mid: str,
    *,
    role: str = "user",
    author_id: str | None = None,
    ts: str = "2026-01-01T00:00:00Z",
    deleted: bool = False,
) -> LogEntry:
    m_role = "agent" if role == "agent" else "user"
    return LogEntry(
        Message(id=mid, role=m_role, text=mid, ts=ts, author_id=author_id),
        deleted=deleted,
    )


def test_row_validation_and_subscription_projection() -> None:
    with pytest.raises(ValueError):
        Row("t1", None, -2, True, "", 0)
    with pytest.raises(ValueError):
        Row("t1", None, -1, True, "bad", 0)
    with pytest.raises(ValueError):
        Row("t1", None, -1, True, "", 1)
    with pytest.raises(ValueError):
        Row("t1", "s1", -1, False, "s1", 0)
    with pytest.raises(ValueError):
        Row("t1", "s1", -1, False, "", 1)

    log = ThreadLog((_msg("m0"), _msg("m1")))
    vac = vacant_row("t1")
    assert vac.token == ("spawn", "t1")
    with pytest.raises(ValueError):
        vac.to_subscription(log)

    r0 = Row("t1", "s1", -1, True, "s1", 3)
    assert r0.to_subscription(log) == Subscription("t1", "s1", None, 3)
    r1 = Row("t1", "s1", 1, False, "s1", 3)
    assert r1.to_subscription(log) == Subscription("t1", "s1", "m1", 3)


def test_pure_log_functions_unread_due_earlier_own_end() -> None:
    entries = (
        _msg("m0", author_id="u1"),
        _msg("m1", role="agent", author_id="s1", deleted=True),
        _msg("m2", role="agent", author_id="s1"),
        _msg("m3", role="agent", author_id="s2"),
        _msg("m4", author_id="u1", deleted=True),
        _msg("m5", author_id="u1"),
    )
    log = ThreadLog(entries)
    r = Row("t1", "s1", 0, True, "s1", 1)
    assert [m.id for m in unread(r, log)] == ["m3", "m5"]
    assert due(r, log) is True
    assert batch_sig(r, log) == ("m5",)
    assert own_end(log, 0, "s1") == 2
    assert own_end(log, 2, "s1") == 2
    assert own_end(log, 0, "s2") == 0

    only_agent = ThreadLog((_msg("a0", role="agent", author_id="s2"),))
    assert due(Row("t1", "s1", -1, False, "s1", 1), only_agent) is False
    assert batch_sig(Row("t1", "s1", -1, False, "s1", 1), only_agent) == ()

    many = ThreadLog(tuple(_msg(f"m{i}", deleted=(i % 7 == 0)) for i in range(80)))
    tail = earlier(Row("t1", "s1", 79, True, "s1", 1), many)
    assert len(tail) == TAIL_MESSAGES
    assert all(m.id != "m0" for m in tail)
    assert earlier(Row("t1", "s1", -1, True, "s1", 1), many) == ()
    assert earlier(Row("t1", "s1", 10, True, "s1", 1), many, limit=0) == ()


def test_multithread_drain_picks_oldest_unread_and_ties_by_tid() -> None:
    a = RouterAutomaton(
        (
            Row("t_b", "s1", -1, False, "s1", 1),
            Row("t_a", "s1", -1, False, "s1", 2),
            Row("t_c", "s1", -1, False, "s1", 3),
        )
    )
    logs = {
        "t_b": ThreadLog((_msg("mb0", ts="2026-01-01T00:00:02Z"),)),
        "t_a": ThreadLog((_msg("ma0", ts="2026-01-01T00:00:02Z"),)),
        "t_c": ThreadLog((_msg("mc0", ts="2026-01-01T00:00:05Z"),)),
    }
    assert a.plan_wake("t_b", logs["t_b"]) == ("s1",)
    assert a.plan_wake("t_a", logs["t_a"]) == ()

    step1 = a.pick_drain_step("s1", logs)
    assert step1 is not None and step1.row.thread_id == "t_a"
    a.advance_cursor("t_a", "s1", step1.batch_end_pos, logs["t_a"], turn_ok=True)

    step2 = a.pick_drain_step("s1", logs)
    assert step2 is not None and step2.row.thread_id == "t_b"
    a.advance_cursor("t_b", "s1", step2.batch_end_pos, logs["t_b"], turn_ok=True)

    step3 = a.pick_drain_step("s1", logs)
    assert step3 is not None and step3.row.thread_id == "t_c"
    a.advance_cursor("t_c", "s1", step3.batch_end_pos, logs["t_c"], turn_ok=True)

    assert a.pick_drain_step("s1", logs) is None
    assert a.busy == set()


def test_rebuild_renames_all_rows_and_clears_old_references() -> None:
    a = RouterAutomaton(
        (
            Row("t1", "s1", 2, False, "orig-as", 4),
            Row("t2", "s1", 0, False, "orig-as2", 7),
        )
    )
    a.busy.add("s1")
    a.busy_sessions.add("s1")
    a.mark_failed("t1", "s1", ("m3",))
    a.mark_failed("t2", "s1", ("m1",))

    assert a.can_rebuild("s1") is True
    out = a.finish_rebuild("s1", "s2")
    assert out.renamed_threads == ("t1", "t2")
    assert out.new_token == "s2"
    assert a.rows_for_session("s1") == ()
    assert a.busy == {"s2"}
    assert "s1" not in a.busy_sessions
    assert a.failed == {}

    r1 = a.row_for("t1", "s2")
    r2 = a.row_for("t2", "s2")
    assert r1 == Row("t1", "s2", 2, True, "orig-as", 4)
    assert r2 == Row("t2", "s2", 0, True, "orig-as2", 7)

    with pytest.raises(ValueError):
        a.finish_rebuild("s2", "s2")
    assert "s2" not in a.busy

    # #481: claim_spawn discards spawn token even when sid is empty.
    a.on_ingest("t_empty_sid")
    a.busy.add(("spawn", "t_empty_sid"))
    with pytest.raises(ValueError, match="non-empty"):
        a.claim_spawn("t_empty_sid", "", None)
    assert ("spawn", "t_empty_sid") not in a.busy


def test_rebuild_discards_when_zero_rows_or_closed() -> None:
    a = RouterAutomaton((Row("t1", "s1", 0, False, "s1", 1),))
    a.busy.add("s1")
    a.unsubscribe("t1", "s1")
    assert a.can_rebuild("s1") is False
    assert "s1" not in a.busy

    a2 = RouterAutomaton((Row("t1", "s1", 0, False, "s1", 1),))
    a2.busy.add("s1")
    a2.mark_closed()
    out = a2.finish_rebuild("s1", "s2")
    assert out.new_token is None and out.renamed_threads == ()
    assert a2.busy == set()


def test_prompt_rebuild_retries_owned_or_hands_off_sibling() -> None:
    logs = {
        "t1": ThreadLog(),
        "t2": ThreadLog((_msg("m0"),)),
    }
    a = RouterAutomaton(
        (Row("t1", "s1", -1, True, "s1", 1), Row("t2", "s1", -1, False, "s1", 2))
    )
    a.busy.add("s1")
    out1 = a.finish_rebuild("s1", "s2", prompt_tid="t1", logs=logs)
    assert out1.retry is True and out1.handoff_drain is False
    assert out1.renamed_threads == ("t1", "t2")

    # Unsubscribe target t1 before rebuild finishes: sibling t2 gets renamed & handed off
    a.unsubscribe("t1", "s2")
    out2 = a.finish_rebuild("s2", "s3", prompt_tid="t1", logs=logs)
    assert out2.retry is False and out2.handoff_drain is True
    assert out2.renamed_threads == ("t2",)
    assert "s3" in a.busy


def test_bind_thread_exclusivity_idempotency_and_opening_subs() -> None:
    a = RouterAutomaton()
    a.adjust_opening_sub("s1", +1)
    assert a.can_bind_new("s1") is False
    empty = ThreadLog()
    with pytest.raises(ValueError, match="bound or opening"):
        a.bind_thread("t1", "s1", empty)

    a.adjust_opening_sub("s1", -1)
    assert a.can_bind_new("s1") is True
    assert a.bind_thread("t1", "s1", empty) is True
    assert a.bind_thread("t1", "s1", empty) is False

    # Idempotent even if s1 later subscribes to t2 or opens another thread
    a.subscribe("t2", "s1", empty)
    a.adjust_opening_sub("s1", +1)
    assert a.bind_thread("t1", "s1", empty) is False

    # Cannot bind s2 onto t1 which already has real row s1
    with pytest.raises(ValueError, match="already has a subscribed session"):
        a.bind_thread("t1", "s2", empty)

    # Binding existing vacant thread preserves due unread cursor
    log = ThreadLog((_msg("m0"), _msg("m1")))
    a.on_ingest("t3")
    assert a.bind_thread("t3", "s2", log) is True
    r3 = a.row_for("t3", "s2")
    assert r3 is not None and r3.cur == -1 and r3.fresh is False

    # Binding existing caught-up vacant thread advances cur to |L|-1
    a.rows["t4"] = {None: vacant_row("t4", 1)}
    assert a.bind_thread("t4", "s3", log) is True
    r4 = a.row_for("t4", "s3")
    assert r4 is not None and r4.cur == 1


def test_open_thread_lifecycle_and_validation() -> None:
    a = RouterAutomaton()
    a.open_thread_init("t1")
    with pytest.raises(ValueError):
        a.open_thread_init("t1")
    with pytest.raises(ValueError):
        a.open_thread_finalize("t1", 0, subscribe="s1", with_prompt=True)
    a.open_thread_finalize("t1", 0, subscribe="s1")
    r = a.row_for("t1", "s1")
    assert r is not None and r.cur == 0 and r.fresh is False

    a.open_thread_init("t2")
    a.open_thread_finalize("t2", 0, with_prompt=True)
    assert ("spawn", "t2") in a.busy
    # #483: existing busy spawn token is rejected before mutating rows.
    with pytest.raises(RuntimeError, match="already spawning"):
        a.open_thread_finalize("t2", 0, with_prompt=True)
    assert a.claim_spawn("t2", "s2", None) == "s2"
    step, handoff = a.prompt_prepare_turn("t2", "s2", {"t2": ThreadLog((_msg("m0"),))})
    assert step is not None and not handoff and step.batch == ()
    assert len(step.earlier_snap) == 1

    a.open_thread_init("t_closed_fin")
    a.mark_closed()
    with pytest.raises(RuntimeError, match="closed"):
        a.open_thread_init("t3")
    with pytest.raises(RuntimeError, match="closed"):
        a.open_thread_finalize("t_closed_fin", 0, with_prompt=True)
    with pytest.raises(RuntimeError, match="closed"):
        a.adjust_opening_sub("s9", +1)


def test_post_advance_and_monotonic_cursor() -> None:
    log = ThreadLog(
        (
            _msg("m0"),
            _msg("a1", role="agent", author_id="s1"),
            _msg("a2", role="agent", author_id="s1", deleted=True),
            _msg("m3"),
        )
    )
    a = RouterAutomaton((Row("t1", "s1", 0, True, "s1", 1),))
    assert a.advance_cursor("t1", "s1", 1, log, turn_ok=False) is True
    r = a.row_for("t1", "s1")
    assert r is not None and r.cur == 2 and r.fresh is True
    assert a.advance_cursor("t1", "s1", 0, log, turn_ok=False) is False
    assert a.advance_cursor("t1", "missing", 1, log, turn_ok=False) is False


def test_migrate_v1_rows_preserves_known_cursors_and_quiets_done_and_unsub() -> None:
    open_long = ThreadLog(tuple(_msg(f"o{i}") for i in range(60)))
    done_log = ThreadLog((_msg("d0"), _msg("d1")))
    unsub_log = ThreadLog((_msg("u0"), _msg("u1")))
    typed_threads: dict[str, tuple[ThreadStatus, ThreadLog]] = {
        "t_open_known": ("open", done_log),
        "t_done_known": ("done", done_log),
        "t_open_none": ("open", open_long),
        "t_done_none": ("done", done_log),
        "t_unsub": ("open", unsub_log),
    }
    rows, next_gen = migrate_v1_rows(
        [
            ("t_open_known", "s1", "d0"),
            ("t_done_known", "s2", "d0"),
            ("t_open_none", "s3", None),
            ("t_done_none", "s4", "unknown-id"),
            ("t_deleted", "s5", "x0"),
        ],
        typed_threads,
    )
    by_tid = {r.thread_id: r for r in rows}
    assert next_gen == 5
    assert "t_deleted" not in by_tid
    assert by_tid["t_open_known"].cur == 0 and by_tid["t_open_known"].fresh is False
    assert by_tid["t_done_known"].cur == 0 and by_tid["t_done_known"].fresh is False
    assert due(by_tid["t_done_known"], done_log) is True
    assert by_tid["t_open_none"].cur == 60 - TAIL_MESSAGES - 1
    assert by_tid["t_open_none"].fresh is True
    assert by_tid["t_done_none"].cur == 1 and by_tid["t_done_none"].fresh is False
    assert due(by_tid["t_done_none"], done_log) is False
    assert by_tid["t_unsub"] == vacant_row("t_unsub", 1)
    assert due(by_tid["t_unsub"], unsub_log) is False

    # #482: non-positive tail_limit marks open legacy-None threads caught up safely.
    for lim in (0, -5):
        z_rows, _ = migrate_v1_rows(
            [("t_open_none", "s3", None)],
            {"t_open_none": ("open", open_long)},
            tail_limit=lim,
        )
        assert z_rows[0].cur == len(open_long.entries) - 1
        assert z_rows[0].fresh is True
        assert due(z_rows[0], open_long) is False


def test_typing_integration_close_barrier_and_due_threads() -> None:
    a = RouterAutomaton(
        (
            Row("t1", "s1", -1, False, "s1", 1),
            Row("t1", "s2", -1, False, "s2", 2),
        )
    )
    assert a.set_session_busy("s1", True) == ("t1",)
    assert a.want_typing("t1") is True
    assert a.typing.trigger("t1") is True
    assert a.is_idle() is False
    assert a.typing.begin_step("t1", a.want_typing("t1")) is True
    assert a.typing.finish_error("t1") is False
    assert a.typing.stale_threads() == ("t1",)
    assert a.is_idle() is True

    # Trigger while closed is ignored; in-flight step exits idle on close
    assert a.typing.trigger("t1") is True
    assert a.mark_closed() is False
    assert a.typing.trigger("t1", closed=a.closed) is False
    assert a.typing.begin_step("t1", True, closed=a.closed) is None
    assert a.is_idle() is True

    # Start recovery clears closed/busy and finds due threads
    log = ThreadLog((_msg("m0"),))
    a.reset_and_repair({"t1": ("open", log), "t_done": ("done", log)})
    assert a.closed is False
    assert a.due_threads({"t1": log, "t_done": log}) == ("t1",)
    assert a.row_for("t_done", None) == vacant_row("t_done", 0)
    assert TypingAutomaton().all_idle() is True


def run_typing_bfs(*, ablate_uncertain_on_err: bool = False) -> tuple[bool, int, str]:
    """Exhaustive BFS driving production `TypingAutomaton` across Spec T."""
    tid = "t1"
    init = (False, False, TypingAutomaton(), None)
    q: collections.deque[
        tuple[tuple[bool, bool, TypingAutomaton, bool | None], tuple[str, ...]]
    ] = collections.deque([(init, ())])
    visited: set[tuple[bool, bool, TypingHave, TypingFlight, bool | None]] = {
        (False, False, "off", "idle", None)
    }

    def push(
        nw: bool,
        na: bool,
        nt: TypingAutomaton,
        np: bool | None,
        base: tuple[str, ...],
        act: str,
    ) -> None:
        k = (nw, na, nt.have(tid), nt.flight(tid), np)
        if k not in visited:
            visited.add(k)
            q.append(((nw, na, nt, np), base + (act,)))

    while q:
        (want, actual, t, pending), trace = q.popleft()
        have, flight = t.have(tid), t.flight(tid)
        want_s: TypingHave = "on" if want else "off"
        actual_s: TypingHave = "on" if actual else "off"
        if flight == "idle":
            if have not in (want_s, "?"):
                return (
                    False,
                    len(visited),
                    f"I-T1 violated: {have} vs {want_s} via {trace}",
                )
            if have != "?" and have != actual_s:
                return (
                    False,
                    len(visited),
                    f"I-T2 violated: {have} vs {actual_s} via {trace}",
                )

        nt = TypingAutomaton(dict(t.have_map), dict(t.flight_map))
        nwant = not want
        if nt.trigger(tid):
            push(nwant, actual, nt, nt.begin_step(tid, nwant), trace, "flip")
        else:
            push(nwant, actual, nt, pending, trace, "flip_again")

        if flight != "idle":
            assert pending is not None
            nt_ok = TypingAutomaton(dict(t.have_map), dict(t.flight_map))
            nt_ok.finish_ok(tid, pending)
            push(want, pending, nt_ok, nt_ok.begin_step(tid, want), trace, "ok")
            for nact in (actual, pending):
                nt_err = TypingAutomaton(dict(t.have_map), dict(t.flight_map))
                prev_have = nt_err.have(tid)
                repeat = nt_err.finish_error(tid)
                if ablate_uncertain_on_err:
                    if prev_have == "off":
                        nt_err.have_map.pop(tid, None)
                    else:
                        nt_err.have_map[tid] = prev_have
                nxt = nt_err.begin_step(tid, want) if repeat else None
                act = "err_again" if repeat else "err_stop"
                push(want, nact, nt_err, nxt, trace, act)

        if flight == "idle" and tid in t.stale_threads():
            nt_st = TypingAutomaton(dict(t.have_map), dict(t.flight_map))
            assert nt_st.trigger(tid)
            push(
                want,
                actual,
                nt_st,
                nt_st.begin_step(tid, want),
                trace,
                "retry_uncertain",
            )

    return True, len(visited), "PASS"


def test_typing_bfs_full_model_passes() -> None:
    ok, states, msg = run_typing_bfs()
    assert ok, msg
    assert states >= 20


def test_typing_bfs_ablation_fails() -> None:
    ok, _, msg = run_typing_bfs(ablate_uncertain_on_err=True)
    assert not ok, "ablate_uncertain_on_err unexpectedly passed!"
    assert "I-T1" in msg
