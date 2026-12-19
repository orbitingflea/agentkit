"""Pure single-loop REST thread-name automaton and ordered effect union."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import agentkit.chat._names_model as m

UNPARK_REASONS = frozenset({"archived", "gone", "moved"})
_PARK: dict[type[object], m.ParkReason] = {
    m.Forbidden: "forbidden",
    m.Gone: "gone",
    m.Moved: "moved",
    m.Archived: "archived",
}
EffectKind = Literal["adopt", "confirm", "unrecord", "commit", "rollback", "sleep"]


class Effect(NamedTuple):
    kind: EffectKind
    text: str = ""
    slot: float = 0.0
    until: float = 0.0
    is_global: bool = False
    delay: float = 0.0


Effects = tuple[Effect, ...]
Snap = m.TitleSnapshot | None
Slots = Sequence[float]


@dataclass(frozen=True, slots=True)
class NameState:
    badge: str | None = None
    badge_since: float = -math.inf
    title_since: float = -math.inf
    need_read: bool = True
    need_write: bool = True
    write_gen: int = 0
    park: m.ParkReason | None = None
    sleep_until: float = 0.0
    patch_backoff: int = 0

    @classmethod
    def initial(cls, reconcile: bool = False, now: float = -math.inf) -> NameState:
        return cls(badge="", badge_since=now) if reconcile else cls()

    def _wake(self) -> tuple[NameState, bool]:
        p, g = None if self.park == "forbidden" else self.park, self.write_gen + 1
        s = replace(self, need_write=True, write_gen=g, park=p, sleep_until=0.0)
        return replace(s, patch_backoff=0), p is None

    def on_activity(self, *, sync: bool = False) -> tuple[NameState, bool]:
        up, g = self.park in UNPARK_REASONS, self.write_gen + 1
        p, su = (None, 0.0) if up else (self.park, self.sleep_until)
        nr, nw = self.need_read or sync, self.need_write or up
        s = replace(self, need_read=nr, need_write=nw, write_gen=g, park=p)
        return replace(s, sleep_until=su), nr or (p is None and nw)

    def on_thread_update(self, archived: bool | None = None) -> tuple[NameState, bool]:
        if archived is False:
            return replace(self.on_activity(sync=True)[0], sleep_until=0.0), True
        return replace(self, need_read=True), True

    def on_title(self, now: float) -> tuple[NameState, bool]:
        ts = now if self.title_since == -math.inf else self.title_since
        return replace(self, title_since=ts)._wake()

    def on_desire(
        self, badge: str | None, now: float, only_if_absent: bool = False
    ) -> tuple[NameState, bool]:
        if badge is None:
            if self.badge is None:
                return self, False
            badge = ""
        if self.badge == badge or (only_if_absent and self.badge is not None):
            return self, False
        return replace(self, badge=badge, badge_since=now)._wake()

    def next_read_at(self, read_at: float = 0.0, patch_at: float = 0.0) -> float:
        if self.need_read:
            return read_at
        if self.park is None and self.need_write:
            return max(read_at, patch_at, self.sleep_until)
        return math.inf

    def begin_read(self) -> tuple[NameState, int]:
        return replace(self, need_read=False), self.write_gen


@dataclass(frozen=True, slots=True)
class InflightWrite:
    target: str
    base: str
    cls: str
    state: NameState
    snap: Snap
    added: bool
    slot: float
    started_at: float

    def rollback(self, retry_at: float = 0.0, is_global: bool = False) -> Effects:
        rb = Effect("rollback", "", self.slot, retry_at, is_global)
        return (Effect("unrecord", self.base), rb) if self.added else (rb,)


_S = NameState
_W = InflightWrite | None
_Strs = Sequence[str]


@dataclass(frozen=True, slots=True)
class NameAutomaton:
    lim: m.Limits
    codec: m.NameCodec
    unclear_window: float = 60.0

    def backoff(self, step: int, ra: float | None = None) -> tuple[float, int]:
        if ra is not None:
            return max(0.0, ra), step
        d = self.lim.delay * (2 ** min(max(0, step), 4))
        return min(self.lim.window, d), step + 1

    def matched_base(self, w: str, p: str | None, sh: _Strs, mgd: bool) -> str | None:
        cand = (p, *sh) if p is not None and p in sh else sh
        return next((b for b in cand if self.codec.matches_base(b, w, mgd)), None)

    def _classify(self, wire: str, snap: Snap, mgd: bool) -> Effects:
        if snap is None:
            return ()
        hit = self.matched_base(wire, snap.title, snap.title_shown, mgd)
        if hit is None:
            return (Effect("adopt", self.codec.split(wire, mgd)[1]),)
        return () if snap.title_shown == (hit,) else (Effect("confirm", hit),)

    def _plan(self, w: str, snap: Snap, s: _S, sl: Slots, now: float) -> m.Plan:
        e = m.EntryState(w, list(sl))
        e.badge, e.badge_since, e.title_since = s.badge, s.badge_since, s.title_since
        h = -math.inf
        if snap and snap.title_auto == 0 and self.lim.hold > 0 and snap.created_at:
            h = snap.created_at + self.lim.hold
        return m.plan(e, snap.title if snap else None, h, now, self.lim, self.codec)

    def on_read(
        self, st: _S, out: m.ReadResult, wgen: int, snap: Snap
    ) -> tuple[_S, Effects, str | None]:
        if isinstance(out, m.ReadFailed):
            if out.retry_after is None and (st.need_read or st.write_gen != wgen):
                return replace(st, need_read=True), (), None
            d, bo = self.backoff(st.patch_backoff, out.retry_after)
            eff = Effect("sleep", delay=d, is_global=out.is_global)
            return replace(st, need_read=True, patch_backoff=bo), (eff,), None
        if st.need_read:
            return st, (), None
        mgd = st.badge is not None
        if isinstance(out, m.Live):
            p = None if st.park in UNPARK_REASONS else st.park
            effs = self._classify(out.name, snap, mgd)
            return replace(st, park=p, patch_backoff=0), effs, (None if p else out.name)
        effs: Effects = ()
        if isinstance(out, m.Archived) and out.name:
            effs = self._classify(out.name, snap, mgd)
        r = _PARK[type(out)]
        s = replace(st, park=r) if st.write_gen == wgen else replace(st, need_read=True)
        return s, effs, None

    def plan_write(
        self,
        st: _S,
        live: str,
        ss: _S,
        snap: Snap,
        slots: Slots,
        now: float,
        retry_at: float = 0.0,
    ) -> tuple[_S, _W]:
        p, chg = self._plan(live, snap, ss, slots, now), st.write_gen != ss.write_gen
        if p.target is None:
            ts = st.title_since if chg else -math.inf
            return replace(st, need_write=chg, sleep_until=0.0, title_since=ts), None
        ts = now if p.cls == "title" and st.title_since == -math.inf else st.title_since
        if p.due > now or (not st.need_read and now < retry_at):
            su = (0.0 if chg else p.due) if p.due > now else retry_at
            return replace(st, need_write=True, sleep_until=su, title_since=ts), None
        if st.need_read or chg:
            return replace(st, need_write=True, sleep_until=0.0, title_since=ts), None
        base = snap.title if snap is not None else ""
        added = snap is not None and base not in snap.title_shown
        u = now + self.unclear_window
        inf = InflightWrite(p.target, base, p.cls, ss, snap, added, u, now)
        return replace(st, need_write=True, title_since=ts), inf

    def on_write(
        self, st: _S, inf: InflightWrite, out: m.WriteResult, slots: Slots, now: float
    ) -> tuple[_S, Effects]:
        ss, chg = inf.state, st.write_gen != inf.state.write_gen
        if isinstance(out, m.WriteOk):
            lim, t = self.lim, inf.target
            done = max(inf.started_at, now) + lim.slot_pad
            effs: Effects = (Effect("commit", "", inf.slot, done),)
            if (snap := inf.snap) is not None:
                sh = (*snap.title_shown, inf.base) if inf.added else snap.title_shown
                hit = self.matched_base(t, inf.base, sh, ss.badge is not None)
                effs = (Effect("confirm", hit or inf.base), effs[0])
            kept = [x for x in slots if x != inf.slot]
            after = sorted(x for x in (*kept, done) if x > now - lim.window)[-lim.cap :]
            is_t = inf.cls == "title"
            ss2 = replace(ss, title_since=-math.inf) if is_t else ss
            flw = self._plan(t, snap, ss2, after, now)
            nw = chg or flw.target is not None
            su = 0.0 if chg or not flw.target or flw.due <= now else flw.due
            clr = not chg and (is_t or flw.cls != "title")
            ts = -math.inf if clr else st.title_since
            s = replace(st, title_since=ts, need_write=nw, sleep_until=su)
            return replace(s, patch_backoff=0), effs
        if isinstance(out, m.WriteUnclear):
            return replace(st, need_read=True, need_write=True), ()
        if isinstance(out, m.WriteLimited):
            u = now + max(0.0, out.retry_after)
            return replace(st, need_write=True), inf.rollback(u, out.is_global)
        if isinstance(out, m.WriteRefused) and out.kind != "error":
            park = st.park if chg else out.kind
            su = 0.0 if chg and park is None else st.sleep_until
            s = replace(st, park=park, need_write=True, sleep_until=su)
            return s, inf.rollback()
        if isinstance(out, m.WriteAborted):
            ra = 0.0 if out.retry_after is None else now + max(0.0, out.retry_after)
            return replace(st, need_write=True), inf.rollback(ra)
        d, bo = self.backoff(st.patch_backoff)
        return replace(st, need_write=True, patch_backoff=bo), inf.rollback(now + d)
