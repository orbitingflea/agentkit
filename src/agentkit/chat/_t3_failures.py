"""Pure state machine for T3 Code busy tracking and settled failure notices."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, NamedTuple, TypeGuard

from agentkit.chat._bounded import BoundedDict
from agentkit.chat._validate import check_seconds

SubRow = tuple[str, int]
SubLookup = Callable[[str], frozenset[SubRow]]
_K2, _K3, _Ul = tuple[str, str], tuple[str, str, str], tuple[str, str, int]
_BUSY = ("queued", "preparing", "starting", "running", "waiting")
_RECOVERED = ("completed", "idle")
_BUSY_BG = ("subagent", "background_task")


@dataclass(slots=True)
class PendingFailure:
    due: float
    run_id: str
    error_class: str | None
    attempts: int = 0


class ItemEffect(NamedTuple):
    busy_updates: tuple[tuple[str, bool], ...] = ()
    reconcile_typing: bool = False
    resubscribe: bool = False
    authoritative_snapshot: bool = False
    snapshot_seq: int | None = None
    thread_seq: tuple[str, int] | None = None


class FailureTracker:
    """Pure single-threaded state machine for T3 busy and settled failure notices."""

    def __init__(self, settle_delay: float, history_cutoff: datetime) -> None:
        self._settle_delay = check_seconds(
            settle_delay, "settle_delay", allow_zero=True
        )
        self._history_cutoff = history_cutoff
        self.pending: dict[str, PendingFailure] = {}
        self.seeded_runs: BoundedDict[_K2, None] = BoundedDict(4096, lru=False)
        self.notified: BoundedDict[_K3, None] = BoundedDict(4096, lru=False)
        self.ul_suppressed: BoundedDict[_Ul, str] = BoundedDict(4096, lru=False)
        self.busy_sessions: set[str] = set()
        self.seeded = self.synced = False
        self.last_seq: int | None = None

    def poll_timeout(self, now: float) -> float:
        if not self.synced or not self.pending:
            return 1.0
        return min(1.0, max(0.0, min(e.due for e in self.pending.values()) - now))

    def pop_due(self, now: float) -> list[tuple[str, PendingFailure]]:
        if not self.synced or not self.pending:
            return []
        due = [s for s, e in self.pending.items() if e.due <= now]
        return [(s, self.pending.pop(s)) for s in due]

    def _prune_ul(self, sid: str, keep: frozenset[SubRow] = frozenset()) -> None:
        for k in [k for k in self.ul_suppressed if k[0] == sid and k[1:] not in keep]:
            del self.ul_suppressed[k]

    def clear_state(self, sid: str) -> None:
        self.pending.pop(sid, None)
        self._prune_ul(sid)

    def sync_busy(self, sid: str, busy: bool) -> bool | None:
        if busy == (sid in self.busy_sessions):
            return None
        (self.busy_sessions.add if busy else self.busy_sessions.discard)(sid)
        return busy

    def on_disconnect(self) -> set[str]:
        self.synced = False
        if self.busy_sessions:
            self.last_seq = None
        busy, self.busy_sessions = self.busy_sessions, set()
        return busy

    def handle_item(
        self, item: object, now: float, lookup_subs: SubLookup, *, resumed: bool = False
    ) -> ItemEffect:
        if not isinstance(item, dict):
            return ItemEffect()
        kind = item.get("kind")
        if kind == "snapshot-required":
            self.last_seq = None
            if resumed:
                return ItemEffect(resubscribe=True)
            raise RuntimeError("T3 subscribeShell requested snapshot on cold stream")
        if kind == "snapshot":
            snap = item.get("snapshot")
            if "resolvedRepositoryIdentityRoots" in item or not isinstance(snap, dict):
                return ItemEffect()
            threads = parse_snapshot_threads(snap)
            self.apply_snapshot(threads, now, lookup_subs)
            up = [(s, False) for s in self.busy_sessions - threads.keys()]
            self.busy_sessions.intersection_update(threads)
            for s, th in threads.items():
                if (st := self.sync_busy(s, is_busy(th))) is not None:
                    up.append((s, st))
            snap_seq = seq if is_int_seq(seq := snap.get("snapshotSequence")) else None
            if snap_seq is not None:
                self.last_seq = snap_seq
            return ItemEffect(
                tuple(up), authoritative_snapshot=True, snapshot_seq=snap_seq
            )
        up2: tuple[tuple[str, bool], ...] = ()
        raw_seq = item.get("sequence")
        valid_seq = raw_seq if is_int_seq(raw_seq) else None
        t_seq: tuple[str, int] | None = None
        if kind == "synchronized":
            self.synced = True
        elif kind == "thread.updated" and isinstance(th := item.get("thread"), dict):
            if sid := thread_id(th):
                act = item.get("location") == "active"
                (
                    self.reconcile(sid, th, now, lookup_subs)
                    if act
                    else self.clear_state(sid)
                )
                if (st := self.sync_busy(sid, act and is_busy(th))) is not None:
                    up2 = ((sid, st),)
                if valid_seq is not None:
                    t_seq = (sid, valid_seq)
        elif kind == "thread.removed" and isinstance(sid := item.get("threadId"), str):
            self.clear_state(sid)
            if (st := self.sync_busy(sid, False)) is not None:
                up2 = ((sid, st),)
            if valid_seq is not None:
                t_seq = (sid, valid_seq)
        if valid_seq is not None and (
            self.last_seq is None or valid_seq > self.last_seq
        ):
            self.last_seq = valid_seq
        return ItemEffect(
            up2, reconcile_typing=kind == "synchronized", thread_seq=t_seq
        )

    def apply_snapshot(
        self, threads: dict[str, dict[str, Any]], now: float, lookup_subs: SubLookup
    ) -> None:
        if not self.seeded:
            for s, th in threads.items():
                if rid := failed_run_id(th):
                    self.seeded_runs[(s, rid)] = None
                    if (
                        th.get("lastErrorClass") == "usage_limit"
                        and th.get("latestRunStopRequested") is not True
                    ):
                        self.ul_suppressed.update(
                            ((s, t, g), rid) for t, g in lookup_subs(s)
                        )
            self.seeded = True
            return
        for s in [k for k in self.pending if k not in threads]:
            del self.pending[s]
        for k, run in list(self.ul_suppressed.items()):
            if (th := threads.get(k[0])) is None or failed_run_id(th) != run:
                del self.ul_suppressed[k]
        for s, th in threads.items():
            self.reconcile(s, th, now, lookup_subs)

    def _eligible(
        self, sid: str, rid: str, err: str | None, subs: frozenset[SubRow]
    ) -> list[SubRow]:
        out: list[SubRow] = []
        for t, g in sorted(subs):
            if err == "usage_limit" and (sid, t, g) in self.ul_suppressed:
                self.ul_suppressed[(sid, t, g)] = rid
            elif (sid, t, rid) not in self.notified:
                out.append((t, g))
        return out

    def reconcile(
        self, sid: str, th: dict[str, Any], now: float, lookup_subs: SubLookup
    ) -> None:
        if th.get("status") in _RECOVERED:
            self.clear_state(sid)
            return
        subs: frozenset[SubRow] | None = None
        if any(k[0] == sid for k in self.ul_suppressed):
            self._prune_ul(sid, subs := lookup_subs(sid))
        rid = failed_run_id(th)
        done = parse_iso_utc(th.get("latestRunCompletedAt")) if rid else None
        if (
            not rid
            or th.get("latestRunStopRequested") is True
            or (sid, rid) in self.seeded_runs
            or (done is not None and done < self._history_cutoff)
        ):
            self.pending.pop(sid, None)
            return
        if not (subs := lookup_subs(sid) if subs is None else subs):
            self.clear_state(sid)
            return
        err = raw if isinstance(raw := th.get("lastErrorClass"), str) else None
        if not self._eligible(sid, rid, err, subs):
            self.pending.pop(sid, None)
            return
        if (e := self.pending.get(sid)) is not None and e.run_id == rid:
            e.error_class = err
        else:
            self.pending[sid] = PendingFailure(now + self._settle_delay, rid, err)

    def resolve_due(
        self, sid: str, e: PendingFailure, subs: frozenset[SubRow]
    ) -> tuple[str, list[SubRow]] | None:
        self._prune_ul(sid, subs)
        targets = self._eligible(sid, e.run_id, e.error_class, subs)
        return (failure_notice(e.error_class), targets) if targets else None

    def mark_delivered(self, sid: str, tid: str, gen: int, e: PendingFailure) -> None:
        self.notified[(sid, tid, e.run_id)] = None
        if e.error_class == "usage_limit":
            self.ul_suppressed[(sid, tid, gen)] = e.run_id
        else:
            self.ul_suppressed.pop((sid, tid, gen), None)

    def retry_or_remember(
        self, sid: str, e: PendingFailure, failed: Sequence[SubRow], now: float
    ) -> None:
        e.attempts += 1
        if e.attempts < 3:
            e.due, self.pending[sid] = now + min(self._settle_delay, 5.0), e
        else:
            self.notified.update(((sid, tid, e.run_id), None) for tid, _ in failed)


def parse_snapshot_threads(snap: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = snap.get("threads")
    if not isinstance(raw, list):
        return {}
    return {s: t for t in raw if isinstance(t, dict) and (s := thread_id(t))}


def is_int_seq(v: object) -> TypeGuard[int]:
    return type(v) is int


def thread_id(th: dict[str, Any]) -> str:
    return tid if isinstance(tid := th.get("id"), str) else ""


def is_busy(th: dict[str, Any]) -> bool:
    st = th.get("status")
    if th.get("pendingRuntimeRequest") is not None or not isinstance(st, str):
        return False
    if st in _BUSY:
        return True
    tasks = th.get("pendingBackgroundTasks") if st == "completed" else None
    return isinstance(tasks, list) and any(
        isinstance(t, dict) and (t.get("awaited") is True or t.get("kind") in _BUSY_BG)
        for t in tasks
    )


def failed_run_id(th: dict[str, Any]) -> str:
    rid = th.get("latestRunId")
    return rid if th.get("status") == "failed" and isinstance(rid, str) else ""


def failure_notice(err: str | None) -> str:
    if err == "usage_limit":
        return "This turn hit a usage limit. Send a message to retry once the limit resets."
    if err in ("permission_error", "auth_error"):
        return "This turn failed due to an authentication or permission error. Check T3 Code and send a message to retry."
    return "This turn failed. Send a message to retry."


def parse_iso_utc(v: object) -> datetime | None:
    if not isinstance(v, str) or len(v) < 11 or v[10] not in "Tt ":
        return None
    try:
        dt = datetime.fromisoformat(v)
        return None if dt.utcoffset() is None else dt.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
