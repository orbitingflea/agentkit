"""Platform-neutral name reconciler data model and pure planning policy."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, NamedTuple, Protocol

from agentkit.chat._validate import check_seconds, positive_int

ParkReason = Literal["archived", "forbidden", "moved", "gone"]
RefuseKind = Literal["archived", "forbidden", "moved", "gone", "error"]
_Stale = Callable[[], bool] | None
_Strs = Sequence[str]


@dataclass(frozen=True, slots=True)
class Limits:
    """Rate-limit, stillness, hold, and pacing parameters for `NameSync`."""

    delay: float = 30.0
    unblock_delay: float = 60.0
    hold: float = 600.0
    window: float = 600.0
    cap: int = 2
    reserve: int = -1
    slot_pad: float = 2.0
    io_timeout: float = 10.0
    unclear_window: float = 60.0
    pacer_rate: float = 1.0
    pacer_burst: int = 5

    def __post_init__(self) -> None:
        s, z = object.__setattr__, {"unblock_delay", "hold", "slot_pad"}
        lbl = {
            "delay": "status_delay",
            "unblock_delay": "status_unblock_delay",
            "hold": "title_hold",
            "window": "status_cooldown_window",
        }
        for a in (*lbl, "slot_pad", "io_timeout", "unclear_window", "pacer_rate"):
            v = check_seconds(getattr(self, a), lbl.get(a, a), allow_zero=a in z)
            s(self, a, v)
        cap = positive_int(self.cap, "status_max_renames")
        if isinstance(self.reserve, bool) or not isinstance(self.reserve, int):
            raise TypeError("reserve must be an integer")
        res = min(1, cap - 1) if self.reserve == -1 else self.reserve
        if not 0 <= res < cap:
            raise ValueError("reserve must satisfy 0 <= reserve < cap")
        s(self, "cap", cap)
        s(self, "reserve", res)
        s(self, "pacer_burst", positive_int(self.pacer_burst, "pacer_burst"))


class TitleSnapshot(NamedTuple):
    title: str
    title_auto: int | None
    title_shown: tuple[str, ...]
    created_at: float | None = None


class EntryView(NamedTuple):
    badge: str | None
    slots: tuple[float, ...]
    unclear_retry_at: float
    patch_retry_at: float
    patch_backoff: int
    park: ParkReason | None
    need_read: bool
    need_write: bool
    sleep_until: float
    adopting: bool
    has_task: bool


@dataclass(slots=True)
class EntryState:
    wire: str | None = None
    slots: list[float] = field(default_factory=list)
    retry_at: float = -math.inf
    park: ParkReason | None = None
    dirty: bool = False
    badge: str | None = None
    badge_since: float = -math.inf
    title_since: float = -math.inf


@dataclass(slots=True)
class LedgerState:
    global_retry_at: float = -math.inf
    slots: dict[str, list[float]] = field(default_factory=dict)
    unclear_retry_at: dict[str, float] = field(default_factory=dict)
    patch_retry_at: dict[str, float] = field(default_factory=dict)


class Plan(NamedTuple):
    target: str | None
    due: float
    reason: str
    cls: str = ""


@dataclass(frozen=True, slots=True)
class Live:
    name: str


@dataclass(frozen=True, slots=True)
class Archived:
    name: str = ""


@dataclass(frozen=True, slots=True)
class Gone:
    pass


@dataclass(frozen=True, slots=True)
class Moved:
    pass


@dataclass(frozen=True, slots=True)
class Forbidden:
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ReadFailed:
    retry_after: float | None = None
    error: BaseException | None = None
    is_global: bool = False


ReadResult = Live | Archived | Gone | Moved | Forbidden | ReadFailed


@dataclass(frozen=True, slots=True)
class WriteOk:
    pass


@dataclass(frozen=True, slots=True)
class WriteLimited:
    retry_after: float
    is_global: bool = False


@dataclass(frozen=True, slots=True)
class WriteRefused:
    kind: RefuseKind
    detail: str = ""


@dataclass(frozen=True, slots=True)
class WriteUnclear:
    error: BaseException | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class WriteAborted:
    detail: str = ""
    retry_after: float | None = None


WriteResult = WriteOk | WriteLimited | WriteRefused | WriteUnclear | WriteAborted
_WR = WriteResult


class NameCodec(Protocol):
    def compose(self, base: str, badge: str) -> str: ...
    def split(self, name: str, managed: bool) -> tuple[str, str]: ...
    def matches_base(self, base: str, wire_name: str, managed: bool) -> bool: ...
    def urgent(self, badge: str) -> bool: ...


class NamePort(Protocol):
    async def read(self, k: str, /) -> ReadResult: ...
    async def write(self, k: str, n: str, /, *, is_stale: _Stale = None) -> _WR: ...


class TitleSource(Protocol):
    def snapshot(self, k: str, /) -> TitleSnapshot | None: ...
    def record_title_shown(self, k: str, t: str, /) -> bool: ...
    def unrecord_title_shown(self, k: str, t: str, /) -> None: ...
    def confirm_title_shown(self, k: str, t: str, /) -> None: ...
    async def adopt(self, k: str, b: str, /, *, keep_shown: _Strs = ()) -> None: ...


def plan(
    st: EntryState,
    base: str | None,
    hold: float,
    now: float,
    lim: Limits,
    codec: NameCodec,
    *,
    global_retry_at: float = -math.inf,
) -> Plan:
    """Compute the next action, target name, due time, and class for a thread."""
    if st.park is not None:
        return Plan(None, math.inf, st.park)
    retry = max(st.retry_at, global_retry_at)
    if st.wire is None or st.dirty:
        if st.wire is None and base is None and st.badge is None:
            return Plan(None, math.inf, "unmanaged")
        return Plan(None, max(now, retry), "read")
    mgd = st.badge is not None
    wb, wbase = codec.split(st.wire, mgd)
    want = wbase if base is None else codec.split(base, mgd)[1]
    tp = base is not None and not codec.matches_base(want, st.wire, mgd)
    sp = mgd and st.badge != wb
    if not tp and not sp:
        return Plan(None, math.inf, "converged")
    wu, du = codec.urgent(wb), codec.urgent(st.badge or "")
    k_sp = "bell_on" if du > wu else "bell_off" if wu > du else "cosmetic"
    kind = k_sp if sp else ""
    sat = st.badge_since + (lim.unblock_delay if kind == "bell_off" else lim.delay)
    if tp:
        ts = now if st.title_since == -math.inf else st.title_since
        g0 = (ts if not sp else max(ts, min(sat, ts + lim.delay)), "settle")
        cls, gates = "title", [g0]
    else:
        cls, gates = kind, [(sat, "still"), (hold, "hold")]
    need = 1 if cls in ("title", "bell_on") else 1 + lim.reserve
    live = sorted(t for t in st.slots if t > now - lim.window)
    k = len(live) - (lim.cap - need)
    bud = -math.inf if k <= 0 else live[k - 1] + lim.window
    due, reason = max([*gates, (retry, "retry"), (bud, "budget")], key=lambda g: g[0])
    nb = st.badge if sp and (not tp or now >= sat) else (wb if mgd else "")
    target = codec.compose(want, nb or "")
    if target != st.wire:
        return Plan(target, due, reason, cls)
    if sp and st.badge is not None and now < sat:
        settled = codec.compose(want, st.badge)
        if settled != st.wire:
            return Plan(settled, max(due, sat), "still", cls)
    return Plan(None, math.inf, "converged")
