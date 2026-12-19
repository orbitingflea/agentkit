"""Discrete-time simulator (G6) replaying J1, J2, J3, and m-9 on real `plan()`."""

from __future__ import annotations

import math
from collections.abc import Callable

from agentkit.chat._discord_names import STATUS_PREFIXES, DiscordCodec
from agentkit.chat._names_model import EntryState, Limits, plan

BELL = STATUS_PREFIXES["blocked"]
RUN = STATUS_PREFIXES["in_progress"]
DONE = STATUS_PREFIXES["done"]


def simulate_plan(
    status_at: Callable[[int], str],
    *,
    initial_wire: str = "ugly",
    initial_base: str = "ugly",
    title_commit_at: int | None = None,
    new_title: str = "good",
    hold: float = 0.0,
    horizon: int = 3600,
    lim: Limits | None = None,
) -> list[tuple[int, str, str]]:
    """Replay one thread second-by-second using the shipped `agentkit.chat._names.plan()`."""
    limits = lim or Limits(
        delay=30.0,
        unblock_delay=60.0,
        hold=hold,
        window=600.0,
        cap=2,
    )
    codec = DiscordCodec()
    state = EntryState(wire=initial_wire)
    hold_until = hold if hold > 0 else -math.inf
    base = initial_base
    out: list[tuple[int, str, str]] = []

    for t in range(horizon):
        now = float(t)
        want_badge = status_at(t)
        if want_badge != state.badge:
            state.badge = want_badge
            state.badge_since = now
        if title_commit_at is not None and t == title_commit_at:
            base = new_title
            state.title_since = now

        p = plan(state, base, hold_until, now, limits, codec)
        if p.target is not None and p.due <= now and p.target != state.wire:
            # Verify server-side cap invariant: never exceed cap within window.
            live_slots = [s for s in state.slots if s > now - limits.window]
            assert len(live_slots) < limits.cap, f"budget 429 at t={t}"
            state.slots.append(now + limits.slot_pad)
            state.slots = sorted(state.slots)[-limits.cap :]
            state.wire = p.target
            if p.cls == "title":
                hold_until = -math.inf
                state.title_since = -math.inf
            out.append((t, p.cls, p.target))
    return out


def test_m9_38s_bell_jitter_causes_zero_renames() -> None:
    """m-9: 🔔 -> ⏩ at t=0, back to 🔔 at t=38s must produce 0 renames."""
    out = simulate_plan(
        lambda t: RUN if t < 38 else BELL,
        initial_wire=f"{BELL}topic",
        initial_base="topic",
        horizon=600,
    )
    assert out == []


def test_j1_title_applies_promptly_without_baking_unsettled_badge() -> None:
    """J1: 🔔 at t=30, ⏩ at t=335, title at t=354 -> title applies <=30s, never bakes unsettled ⏩."""

    def status_at(t: int) -> str:
        return BELL if t < 335 else RUN

    out = simulate_plan(
        status_at,
        initial_wire="starter",
        initial_base="starter",
        title_commit_at=354,
        new_title="t3code refactor",
        horizon=1200,
    )
    # First rename: 🔔 starter at t=30 (uses 1 slot).
    # At t=335, bell_off needs 60s (t=395) AND 2 slots (t=632), so it waits!
    # At t=354, title arrives; coalesces at most 30s (t=384) and uses the reserved slot.
    # Because t=384 < settle_at=395, it writes 🔔 (not unsettled ⏩)!
    title_writes = [(t, cls, name) for t, cls, name in out if cls == "title"]
    assert len(title_writes) == 1
    t_title, _, name_title = title_writes[0]
    assert t_title - 354 <= 30
    assert name_title == f"{BELL}t3code refactor"
    # Once 2 slots are free (t=632+), bell clears to ⏩ t3code refactor.
    assert out[-1][2] == f"{RUN}t3code refactor"


def test_j2_hold_blocks_badge_until_title_or_deadline() -> None:
    """J2: Failed generation never ends hold; badge waits for title or 600s deadline."""
    # Variant A: title arrives at t=260 -> 1 coalesced write with settled 🔔.
    out_ok = simulate_plan(
        lambda _t: BELL,
        initial_wire="ugly first msg",
        initial_base="ugly first msg",
        title_commit_at=260,
        new_title="Clean title",
        hold=600.0,
        horizon=900,
    )
    assert out_ok == [(260, "title", f"{BELL}Clean title")]

    # Variant B: generation never succeeds -> no rename until hold_until=600.
    out_timeout = simulate_plan(
        lambda _t: BELL,
        initial_wire="ugly first msg",
        initial_base="ugly first msg",
        title_commit_at=None,
        hold=600.0,
        horizon=900,
    )
    assert out_timeout == [(600, "bell_on", f"{BELL}ugly first msg")]


def test_j3_turn_jitter_coalesces_under_reserve_and_clears_after_long_gap() -> None:
    """J3: 🔔 -> ⏩ -> 🔔 within 10m costs 1 rename; 20m gap clears 🔔 after 60s."""
    # Short cycle: 🔔 at t=0..150, ⏩ at t=150..500, 🔔 at t=500..700.
    out_short = simulate_plan(
        lambda t: RUN if 150 <= t < 500 else BELL,
        initial_wire="task",
        initial_base="task",
        horizon=700,
    )
    assert out_short == [(30, "bell_on", f"{BELL}task")]

    # Long gap: 🔔 at t=30, then ⏩ at t=1200 (2 free slots) -> clears at t=1260 (60s).
    out_long = simulate_plan(
        lambda t: BELL if t < 1200 else RUN,
        initial_wire="task",
        initial_base="task",
        horizon=1500,
    )
    assert out_long == [
        (30, "bell_on", f"{BELL}task"),
        (1260, "bell_off", f"{RUN}task"),
    ]
