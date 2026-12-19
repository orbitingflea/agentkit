"""Unit and invariant tests for pure `agentkit.chat._names_thread` automaton."""

from __future__ import annotations

import ast
import math
from dataclasses import replace
from pathlib import Path

import pytest

from agentkit.chat._discord_names import STATUS_PREFIXES, DiscordCodec
from agentkit.chat._names_model import (
    Archived,
    Forbidden,
    Gone,
    Limits,
    Live,
    Moved,
    ReadFailed,
    TitleSnapshot,
    WriteAborted,
    WriteLimited,
    WriteOk,
    WriteRefused,
    WriteUnclear,
)
from agentkit.chat._names_thread import Effect, NameAutomaton, NameState

BELL = STATUS_PREFIXES["blocked"]
RUN = STATUS_PREFIXES["in_progress"]
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_names_thread_module_is_pure_zero_io_zero_threads() -> None:
    path = REPO_ROOT / "src" / "agentkit" / "chat" / "_names_thread.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = {
        "asyncio",
        "discord",
        "fcntl",
        "http",
        "io",
        "json",
        "os",
        "pathlib",
        "socket",
        "subprocess",
        "threading",
        "time",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] not in forbidden


def test_initial_state_status_reconciliation_modes() -> None:
    s_off = NameState.initial(reconcile=False, now=500.0)
    assert s_off == NameState(
        badge=None,
        badge_since=-math.inf,
        title_since=-math.inf,
        need_read=True,
        need_write=True,
        write_gen=0,
        park=None,
        sleep_until=0.0,
        patch_backoff=0,
    )
    s_on = NameState.initial(reconcile=True, now=500.0)
    assert s_on.badge == ""
    assert s_on.badge_since == 500.0
    assert s_on.need_read and s_on.need_write

    # on_desire(None) sets "" under reconcile_status=True, no-op when already "".
    s_same, poke = s_on.on_desire(None, now=510.0)
    assert s_same == s_on and not poke
    s_bell, poke = s_on.on_desire(BELL, now=510.0)
    assert s_bell.badge == BELL and s_bell.badge_since == 510.0 and poke
    s_clr, poke = s_bell.on_desire(None, now=520.0)
    assert s_clr.badge == "" and s_clr.badge_since == 520.0 and poke

    # Under reconcile_status=False (badge=None), None is a no-op; explicit status transitions.
    s_unm, poke = s_off.on_desire(None, now=510.0)
    assert s_unm == s_off and not poke
    s_exp, poke = s_off.on_desire(BELL, now=515.0)
    assert s_exp.badge == BELL and s_exp.badge_since == 515.0 and poke


def test_external_signals_unpark_and_preserve_cooldowns() -> None:
    # THREAD_UPDATE(archived=False) unparks archived/gone, bumps write_gen, clears sleep_until.
    s = NameState(
        need_read=False,
        need_write=False,
        write_gen=3,
        park="archived",
        sleep_until=900.0,
    )
    s1, poke = s.on_thread_update(archived=False)
    assert poke and s1.park is None and s1.need_read and s1.need_write
    assert s1.write_gen == 4 and s1.sleep_until == 0.0

    # THREAD_UPDATE(archived=False) does NOT unpark forbidden.
    sf = NameState(need_read=False, need_write=False, write_gen=1, park="forbidden")
    sf1, poke = sf.on_thread_update(archived=False)
    assert poke and sf1.park == "forbidden" and sf1.need_read and sf1.write_gen == 2

    # on_activity always bumps write_gen; unparks gone; sets need_read on sync.
    sg = NameState(
        need_read=False, need_write=False, write_gen=5, park="gone", sleep_until=200.0
    )
    sg1, poke = sg.on_activity(sync=True)
    assert poke and sg1.park is None and sg1.need_read and sg1.need_write
    assert sg1.write_gen == 6 and sg1.sleep_until == 0.0

    # set_title / set_status unpark forbidden, reset patch_backoff & sleep_until, preserve 429 gate.
    sb = NameState(
        badge=RUN,
        badge_since=10.0,
        need_read=False,
        need_write=True,
        write_gen=2,
        park="forbidden",
        sleep_until=800.0,
        patch_backoff=3,
    )
    sb1, poke = sb.on_title(now=100.0)
    assert (
        poke and sb1.park is None and sb1.sleep_until == 0.0 and sb1.patch_backoff == 0
    )
    assert sb1.write_gen == 3 and sb1.title_since == 100.0
    # Real patch_retry_at (429 cooldown), read_at, and sleep_until are all honored.
    assert sb1.next_read_at(read_at=120.0, patch_at=250.0) == 250.0
    assert sb1.next_read_at(read_at=300.0, patch_at=250.0) == 300.0
    sb_sleep = replace(sb1, sleep_until=400.0)
    assert sb_sleep.next_read_at(read_at=120.0, patch_at=250.0) == 400.0

    # set_title does NOT unpark archived.
    sa = NameState(need_read=False, need_write=False, park="archived")
    sa1, poke = sa.on_title(now=100.0)
    assert not poke and sa1.park == "archived" and sa1.need_write
    assert sa1.next_read_at() == math.inf


def test_full_base_preservation_with_truncated_discord_name() -> None:
    codec = DiscordCodec()
    lim = Limits(delay=30.0, unblock_delay=60.0, hold=0.0, window=600.0, cap=2)
    auto = NameAutomaton(lim, codec)
    full_old = "A" * 105
    full_new = "B" * 110
    wire_old = codec.compose(full_old, BELL)
    assert len(wire_old) == 100

    # matched_base returns full Core base, never truncated wire text.
    assert auto.matched_base(wire_old, full_old, (full_old,), True) == full_old
    assert auto.matched_base(wire_old, full_new, (full_old, full_new), True) == full_old

    # C2 shrinks S to full_old without adopting truncated wire_old.
    s = NameState(badge=BELL, badge_since=0.0, need_read=True, need_write=True)
    s, gw = s.begin_read()
    snap = TitleSnapshot(title=full_new, title_auto=1, title_shown=(full_old, full_new))
    s, effs, live = auto.on_read(s, Live(wire_old), gw, snap)
    assert effs == (Effect("confirm", full_old),)
    assert live == wire_old

    # C3 writes truncated target while recording and confirming full_new in Core S.
    snap_after_c2 = TitleSnapshot(title=full_new, title_auto=1, title_shown=(full_old,))
    s, inf = auto.plan_write(s, wire_old, s, snap_after_c2, (), 100.0)
    assert inf is not None
    assert inf.base == full_new
    assert inf.added
    assert inf.target == codec.compose(full_new, BELL)
    assert len(inf.target) == 100
    assert inf.slot == 100.0 + auto.unclear_window

    # WriteOk shrinks Core S to full_new BEFORE clearing unclear_retry_at, and converges.
    s_ok, ok_effs = auto.on_write(s, inf, WriteOk(), (inf.slot,), 101.0)
    assert ok_effs == (
        Effect("confirm", full_new),
        Effect("commit", slot=inf.slot, until=101.0 + lim.slot_pad),
    )
    assert not s_ok.need_write and s_ok.sleep_until == 0.0


def test_read_results_backoff_park_guards_and_forbidden_adoption() -> None:
    lim = Limits(delay=10.0, window=600.0, cap=2)
    auto = NameAutomaton(lim, DiscordCodec())
    snap = TitleSnapshot(title="old", title_auto=1, title_shown=("old",))

    # ReadFailed with explicit retry_after vs exponential backoff.
    s = NameState(need_read=True, need_write=False)
    s, gw = s.begin_read()
    s1, effs, live = auto.on_read(s, ReadFailed(retry_after=7.0), gw, snap)
    assert (
        live is None
        and s1.need_read
        and s1.patch_backoff == 0
        and effs == (Effect("sleep", delay=7.0),)
    )
    s1, gw = s1.begin_read()
    s2, effs2, _ = auto.on_read(s1, ReadFailed(), gw, snap)
    expected_delay, _ = auto.backoff(0)
    assert (
        s2.need_read
        and s2.patch_backoff == 1
        and effs2 == (Effect("sleep", delay=expected_delay),)
    )

    # Concurrent activity during GET prevents 403/404/Moved/Archived from parking.
    for out in (Forbidden("denied"), Gone(), Moved(), Archived("old")):
        s_r, gw = NameState(need_read=True, need_write=False).begin_read()
        s_r, _ = s_r.on_activity()
        s_end, _, live = auto.on_read(s_r, out, gw, snap)
        assert live is None and s_end.park is None and s_end.need_read

    # Stale-read guard discards GET results when need_read flipped True mid-GET.
    st_mid, gw = NameState(need_read=True, need_write=True).begin_read()
    st_mid, _ = st_mid.on_thread_update()
    for out in (Live("stale"), Archived("stale"), Forbidden(), Gone(), ReadFailed()):
        st_out, effs_out, live_out = auto.on_read(st_mid, out, gw, snap)
        assert st_out == st_mid and effs_out == () and live_out is None

    # ReadFailed(retry_after=...) still honors server 429 cooldown even if need_read flipped.
    st_429, effs_429, live_429 = auto.on_read(
        st_mid, ReadFailed(retry_after=7.5, is_global=True), gw, snap
    )
    assert live_429 is None and st_429.need_read and st_429.patch_backoff == 0
    assert effs_429 == (Effect("sleep", delay=7.5, is_global=True),)

    # Parked forbidden thread adopts human rename on Live GET without proceeding to C3.
    sf = NameState(need_read=True, need_write=True, park="forbidden")
    assert sf.next_read_at() == 0.0
    sf, gw = sf.begin_read()
    sf_end, effs, live = auto.on_read(sf, Live("human-name"), gw, snap)
    assert sf_end.park == "forbidden"
    assert effs == (Effect("adopt", "human-name"),)
    assert live is None


def test_write_aborted_limited_refused_unclear_and_retry_gates() -> None:
    lim = Limits(delay=10.0, window=600.0, cap=2)
    auto = NameAutomaton(lim, DiscordCodec())
    s = NameState(need_read=False, need_write=True)
    snap = TitleSnapshot(title="new", title_auto=1, title_shown=("old",))

    # plan_write defers when retry_at > now, and aborts when need_read flipped True.
    s_wait, inf = auto.plan_write(s, "old", s, snap, (), 100.0, retry_at=150.0)
    assert inf is None and s_wait.need_write and s_wait.sleep_until == 150.0
    s_nr, inf = auto.plan_write(
        NameState(need_read=True, need_write=True), "old", s, snap, (), 100.0
    )
    assert inf is None and s_nr.need_read
    s_chg, inf = auto.plan_write(
        replace(s, write_gen=s.write_gen + 1), "old", s, snap, (), 100.0
    )
    assert inf is None and s_chg.need_write and s_chg.sleep_until == 0.0

    # Normal plan_write produces InflightWrite.
    s, inf = auto.plan_write(s, "old", s, snap, (), 100.0)
    assert inf is not None and inf.added

    # Local WriteAborted(retry_after=None) rolls back immediately without backoff;
    # explicit retry_after schedules retry_at without bumping patch_backoff.
    sa, ea = auto.on_write(s, inf, WriteAborted(), (inf.slot,), 100.0)
    assert sa.need_write and sa.patch_backoff == 0
    assert ea == (
        Effect("unrecord", "new"),
        Effect("rollback", slot=inf.slot, until=0.0, is_global=False),
    )
    sa_ra, ea_ra = auto.on_write(
        s, inf, WriteAborted(retry_after=5.0), (inf.slot,), 100.0
    )
    assert sa_ra.need_write and sa_ra.patch_backoff == 0
    assert ea_ra == (
        Effect("unrecord", "new"),
        Effect("rollback", slot=inf.slot, until=105.0, is_global=False),
    )

    # WriteLimited per-thread vs global.
    sl, el = auto.on_write(
        s, inf, WriteLimited(retry_after=25.0, is_global=False), (inf.slot,), 100.0
    )
    assert sl.need_write
    assert el == (
        Effect("unrecord", "new"),
        Effect("rollback", slot=inf.slot, until=125.0, is_global=False),
    )
    sg, eg = auto.on_write(
        s, inf, WriteLimited(retry_after=12.0, is_global=True), (inf.slot,), 100.0
    )
    assert sg.need_write
    assert eg == (
        Effect("unrecord", "new"),
        Effect("rollback", slot=inf.slot, until=112.0, is_global=True),
    )

    # WriteRefused("error") backs off; WriteUnclear keeps slot_p & S intact.
    se, ee = auto.on_write(s, inf, WriteRefused("error"), (inf.slot,), 100.0)
    assert se.need_write and se.patch_backoff == 1
    assert ee == (
        Effect("unrecord", "new"),
        Effect("rollback", slot=inf.slot, until=110.0, is_global=False),
    )

    su, eu = auto.on_write(s, inf, WriteUnclear(), (inf.slot,), 100.0)
    assert su.need_read and su.need_write and eu == ()


def test_rate_limit_cap_invariant_across_ok_unclear_and_restart() -> None:
    """I-C4: at most `cap` PATCHes commit per `window` across OK, Unclear, and restart."""
    lim = Limits(delay=1.0, unblock_delay=1.0, hold=0.0, window=600.0, cap=2, reserve=0)
    auto = NameAutomaton(lim, DiscordCodec())
    now = 1000.0
    slots: list[float] = []
    unclear_retry_at = 0.0
    commits: list[float] = []

    # 1st PATCH -> WriteOk at t=1000..1001.
    s = NameState(need_read=False, need_write=True)
    s, inf = auto.plan_write(s, "t0", s, TitleSnapshot("t1", 1, ("t0",)), slots, now)
    assert inf is not None
    slots.append(inf.slot)
    unclear_retry_at = inf.slot
    now = 1001.0
    s, ok_effs = auto.on_write(s, inf, WriteOk(), slots, now)
    ok_eff = next(e for e in ok_effs if e.kind == "commit")
    assert ok_eff.until == now + lim.slot_pad
    commits.append(ok_eff.until)
    slots.remove(ok_eff.slot)
    slots.append(ok_eff.until)
    unclear_retry_at = 0.0

    # 2nd PATCH -> WriteUnclear (commits late at t=1050, within U=60s).
    now = 1010.0
    s, _ = s.on_title(now)
    s, inf2 = auto.plan_write(s, "t1", s, TitleSnapshot("t2", 1, ("t1",)), slots, now)
    assert inf2 is not None
    slots.append(inf2.slot)
    unclear_retry_at = inf2.slot
    commits.append(1050.0)
    s, _ = auto.on_write(s, inf2, WriteUnclear(), slots, 1015.0)

    # Restart: must wait until unclear_retry_at (1070.0), then 3rd PATCH waits until 1st slot expires.
    s = NameState.initial(reconcile=False)
    assert s.next_read_at(read_at=unclear_retry_at) == 1070.0
    now = 1070.0
    s, gw = s.begin_read()
    s, _, live = auto.on_read(s, Live("t2"), gw, TitleSnapshot("t3", 1, ("t1", "t2")))
    assert live == "t2"
    s, inf3 = auto.plan_write(s, "t2", s, TitleSnapshot("t3", 1, ("t2",)), slots, now)
    assert inf3 is None
    assert s.need_write and s.sleep_until == 1001.0 + lim.slot_pad + lim.window
    assert len([t for t in commits if t > now - lim.window]) == lim.cap


def check_names_c1_c2_r3_prod(
    *,
    ablate_follow_plan: bool = False,
    ablate_park_wgen_guard: bool = False,
    ablate_wait_wgen_guard: bool = False,
) -> tuple[bool, int, str]:
    """Verify C-1 (deferred badge follow-up), C-2 (park wgen), and C-R4 (wait wgen)."""
    lim = Limits(
        delay=30.0, unblock_delay=60.0, hold=0.0, window=600.0, cap=3, reserve=1
    )
    auto = NameAutomaton(lim, DiscordCodec())

    ns1 = NameState.initial(reconcile=True, now=0.0)
    ns1, _ = ns1.on_desire(RUN, now=0.0)
    ns1, _ = ns1.on_title(now=0.0)
    ns1, _ = ns1.begin_read()
    ts1 = TitleSnapshot(title="New", title_auto=1, title_shown=("Old",))
    ns1, inf1 = auto.plan_write(ns1, f"{BELL}Old", ns1, ts1, (), 30.0)
    assert inf1 is not None and inf1.target == f"{BELL}New"
    ns1_after, _ = auto.on_write(ns1, inf1, WriteOk(), (inf1.slot,), 30.0)
    need_write = (
        ns1.write_gen != inf1.state.write_gen
        if ablate_follow_plan
        else ns1_after.need_write
    )
    if not need_write or (not ablate_follow_plan and ns1_after.sleep_until != 60.0):
        return (
            False,
            3,
            "I-C3 PATCH OK cleared need_write while badge was still settling",
        )

    ns2 = NameState(need_read=False, need_write=True, write_gen=1)
    ts2 = TitleSnapshot(title="T1", title_auto=1, title_shown=("T0",))
    ns2, inf2 = auto.plan_write(ns2, "T0", ns2, ts2, (), 100.0)
    assert inf2 is not None
    ns2, _ = ns2.on_title(now=101.0)
    inf2_eff = (
        replace(inf2, state=replace(inf2.state, write_gen=ns2.write_gen))
        if ablate_park_wgen_guard
        else inf2
    )
    ns2_after, _ = auto.on_write(
        ns2, inf2_eff, WriteRefused("forbidden"), (inf2.slot,), 101.0
    )
    if ns2_after.park is not None:
        return False, 3, "I-C3 stale 403 parked over concurrent set_title"

    ns3 = NameState(
        badge=RUN, badge_since=0.0, need_read=False, need_write=True, write_gen=1
    )
    ts3 = TitleSnapshot(title="Old", title_auto=1, title_shown=("Old",))
    ss3 = ns3
    ns3, _ = ns3.on_title(now=30.0)
    ss3_eff = replace(ss3, write_gen=ns3.write_gen) if ablate_wait_wgen_guard else ss3
    ns3_after, inf3 = auto.plan_write(ns3, f"{BELL}Old", ss3_eff, ts3, (), 30.0)
    assert inf3 is None
    if ns3_after.sleep_until != 0.0:
        return (
            False,
            3,
            "I-C3 stale Wait(until) overwrote wake after concurrent set_title",
        )

    return True, 3, "PASS"


def test_names_c1_c2_r3_full_passes() -> None:
    ok, _states, msg = check_names_c1_c2_r3_prod()
    assert ok, msg


def test_status_write_ok_resets_stale_title_since_unless_concurrent_title() -> None:
    """Regression for #529: stale title_since resets on status-only WriteOk convergence."""
    lim = Limits(delay=30.0, unblock_delay=60.0, hold=0.0, window=600.0, cap=4)
    auto = NameAutomaton(lim, DiscordCodec())
    snap = TitleSnapshot(title="Same", title_auto=1, title_shown=("Same",))
    st = NameState(badge=BELL, badge_since=0.0, need_read=False, need_write=True)
    # No-op on_title sets title_since=10.0 even though base already matches wire.
    st, _ = st.on_title(now=10.0)
    assert st.title_since == 10.0
    st_p, inf = auto.plan_write(st, "Same", st, snap, (), 40.0)
    assert inf is not None and inf.cls == "bell_on"

    # Converging status-only WriteOk clears stale title_since.
    st_ok, _ = auto.on_write(st_p, inf, WriteOk(), (inf.slot,), 40.0)
    assert not st_ok.need_write and st_ok.title_since == -math.inf

    # Concurrent on_title during status PATCH preserves the fresh title_since.
    st_conc, _ = st_p.on_title(now=45.0)
    st_conc = replace(st_conc, title_since=45.0)
    st_ok2, _ = auto.on_write(st_conc, inf, WriteOk(), (inf.slot,), 46.0)
    assert st_ok2.need_write and st_ok2.title_since == 45.0


@pytest.mark.parametrize(
    "ablation",
    [
        "ablate_follow_plan",
        "ablate_park_wgen_guard",
        "ablate_wait_wgen_guard",
    ],
)
def test_names_c1_c2_r3_ablations_fail(ablation: str) -> None:
    ok, _states, _msg = check_names_c1_c2_r3_prod(**{ablation: True})
    assert not ok, f"Anti-vacuity ablation {ablation} unexpectedly passed"
