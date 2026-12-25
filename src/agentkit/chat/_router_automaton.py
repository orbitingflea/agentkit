"""Pure Spec A v2 delivery and Spec T typing state machines (zero I/O, zero locks)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from agentkit.chat._router_typing import TypingAutomaton
from agentkit.chat._types import Message, Subscription, ThreadLog, ThreadStatus

TAIL_MESSAGES = 50
_EMPTY_LOG = ThreadLog()
SpawnToken = tuple[Literal["spawn"], str]
Token = str | SpawnToken
RowKey = tuple[str, str | None]
BatchSig = tuple[str, ...]
DurableSnapshot = tuple[
    dict[str, dict[str | None, "Row"]], int, dict[RowKey, BatchSig], set[str]
]


@dataclass(frozen=True, slots=True)
class Row:
    thread_id: str
    session_id: str | None
    cur: int
    fresh: bool
    as_id: str
    sub_gen: int
    replay_until: int = -1

    def __post_init__(self) -> None:
        if self.cur < -1:
            raise ValueError(f"cur must be >= -1, got {self.cur}")
        if isinstance(self.replay_until, bool) or self.replay_until < -1:
            raise ValueError(f"replay_until must be >= -1, got {self.replay_until}")
        if self.session_id is None and (
            self.as_id or self.sub_gen != 0 or self.replay_until != -1
        ):
            raise ValueError(
                "vacant row must have empty as_id, sub_gen == 0, and replay_until == -1"
            )
        if self.session_id is not None and not (
            self.session_id and self.as_id and self.sub_gen > 0
        ):
            raise ValueError("real row needs non-empty session_id, as_id, sub_gen > 0")

    @property
    def key(self) -> RowKey:
        return (self.thread_id, self.session_id)

    @property
    def token(self) -> Token:
        return ("spawn", self.thread_id) if self.session_id is None else self.session_id

    def to_subscription(self, log: ThreadLog) -> Subscription:
        if self.session_id is None:
            raise ValueError("cannot project a vacant row to Subscription")
        e = log.entries
        cid = e[self.cur].message.id if 0 <= self.cur < len(e) else None
        return Subscription(self.thread_id, self.session_id, cid, self.sub_gen)


def vacant_row(tid: str, cur: int = -1) -> Row:
    return Row(tid, None, cur, True, "", 0)


@dataclass(frozen=True, slots=True)
class DrainStep:
    kind: Literal["spawn", "turn"]
    row: Row
    batch: tuple[Message, ...]
    batch_end_pos: int
    sig_snap: BatchSig
    earlier_snap: tuple[Message, ...]


@dataclass(frozen=True, slots=True)
class RebuildOutcome:
    renamed_threads: tuple[str, ...]
    new_token: str | None
    retry: bool = False
    handoff_drain: bool = False


def _unread_idx(r: Row, log: ThreadLog) -> list[tuple[int, Message]]:
    s = max(0, r.cur + 1)
    return [
        (i, e.message)
        for i, e in enumerate(log.entries[s:], start=s)
        if not e.deleted and (not r.as_id or e.message.author_id != r.as_id)
    ]


def unread(row: Row, log: ThreadLog) -> tuple[Message, ...]:
    return tuple(m for _, m in _unread_idx(row, log))


def due(row: Row, log: ThreadLog) -> bool:
    return any(m.role == "user" and m.addressed for _, m in _unread_idx(row, log))


def batch_sig(row: Row, log: ThreadLog) -> BatchSig:
    return tuple(
        m.id for _, m in _unread_idx(row, log) if m.role == "user" and m.addressed
    )


def earlier(
    r: Row, log: ThreadLog, *, limit: int = TAIL_MESSAGES
) -> tuple[Message, ...]:
    if limit <= 0 or r.cur < 0:
        return ()
    end = min(r.cur + 1, len(log.entries))
    return tuple(e.message for e in log.entries[:end] if not e.deleted)[-limit:]


def own_end(log: ThreadLog, pos: int, as_id: str) -> int:
    if not as_id or pos < -1:
        return pos
    q, entries = pos, log.entries
    while q + 1 < len(entries) and entries[q + 1].message.author_id == as_id:
        q += 1
    return q


def _cap_files(
    items: list[tuple[int, Message]], limit: int
) -> list[tuple[int, Message]]:
    out: list[tuple[int, Message]] = []
    used = 0
    for item in items:
        n = len(item[1].files) if item[1].role == "user" else 0
        if out and used + n > limit:
            break
        out.append(item)
        used += n
    return out


def _replay_end(log: ThreadLog, cur: int, as_id: str) -> int:
    if not as_id:
        return -1
    for i in range(len(log.entries) - 1, max(-1, cur), -1):
        e = log.entries[i]
        if not e.deleted and e.message.author_id == as_id:
            return i
    return -1


def _snapshot(
    r: Row, log: ThreadLog, *, max_files: int = 0
) -> tuple[DrainStep, str | None]:
    idx = _unread_idx(r, log)
    u = [m for _, m in idx if m.role == "user" and m.addressed]
    kind: Literal["spawn", "turn"] = "spawn" if r.session_id is None else "turn"
    earl = earlier(r, log) if r.fresh else ()
    if r.fresh or r.cur < r.replay_until:
        s = max(0, r.cur + 1)
        items = [
            (i, e.message)
            for i, e in enumerate(log.entries[s:], start=s)
            if not e.deleted
            and (
                (i <= r.replay_until if r.replay_until >= 0 else r.fresh)
                or not r.as_id
                or e.message.author_id != r.as_id
            )
        ]
    else:
        items = idx
    if max_files > 0:
        items = _cap_files(items, max_files)
    batch, end = tuple(m for _, m in items), (items[-1][0] if items else -1)
    return DrainStep(kind, r, batch, end, tuple(m.id for m in u), earl), (
        u[0].ts if u else None
    )


def migrate_v1_rows(
    v1_subs: Sequence[tuple[str, str, str | None]],
    threads: Mapping[str, tuple[ThreadStatus, ThreadLog]],
    *,
    tail_limit: int = TAIL_MESSAGES,
) -> tuple[tuple[Row, ...], int]:
    rows, seen, cov, gen = [], set(), set(), 1
    for tid, sid, cid in v1_subs:
        if (info := threads.get(tid)) is None or not sid or (tid, sid) in seen:
            continue
        seen.add((tid, sid))
        cov.add(tid)
        st, log = info
        if (pos := log.pos(cid)) is not None:
            cur, fresh = pos, False
        elif st == "done" or tail_limit <= 0:
            cur, fresh = len(log.entries) - 1, st != "done"
        else:
            live = [i for i, e in enumerate(log.entries) if not e.deleted]
            cur, fresh = (live[-tail_limit] - 1 if len(live) > tail_limit else -1), True
        ru = _replay_end(log, cur, sid) if fresh else -1
        rows.append(Row(tid, sid, cur, fresh, sid, gen, ru))
        gen += 1
    for t in sorted(threads):
        if t not in cov:
            rows.append(vacant_row(t, len(threads[t][1].entries) - 1))
    return tuple(rows), gen


class RouterAutomaton:
    """Pure Spec A v2 delivery and Spec T typing state under lock `mu`."""

    def __init__(
        self,
        rows: Iterable[Row] = (),
        *,
        next_sub_gen: int = 1,
        max_turn_files: int = 0,
    ) -> None:
        self.rows: dict[str, dict[str | None, Row]] = {}
        self.next_sub_gen = max(1, next_sub_gen)
        self.max_turn_files = max_turn_files
        self.busy: set[Token] = set()
        self.failed: dict[RowKey, BatchSig] = {}
        self.opening_subs: dict[str, int] = {}
        self.busy_sessions: set[str] = set()
        self.closed, self.typing = False, TypingAutomaton()
        for r in rows:
            tr = self.rows.setdefault(r.thread_id, {})
            if r.session_id in tr or (bool(tr) if r.session_id is None else None in tr):
                raise ValueError(f"invalid row layout for {r.key!r}")
            tr[r.session_id] = r
            self.next_sub_gen = max(self.next_sub_gen, r.sub_gen + 1)

    def snapshot_durable(self) -> DurableSnapshot:
        rows = {t: dict(tr) for t, tr in self.rows.items()}
        return rows, self.next_sub_gen, dict(self.failed), set(self.busy_sessions)

    def restore_durable(self, snap: DurableSnapshot) -> None:
        self.rows, self.next_sub_gen, self.failed, self.busy_sessions = snap

    def _new_real(self, tid: str, sid: str, cur: int, fresh: bool = False) -> Row:
        if not sid:
            raise ValueError("session_id must be a non-empty string")
        gen = self.next_sub_gen
        self.next_sub_gen += 1
        return Row(tid, sid, cur, fresh, sid, gen)

    def is_idle(self) -> bool:
        return not self.busy and not self.typing.flight_map

    def rows_for_thread(self, tid: str) -> tuple[Row, ...]:
        tr = self.rows.get(tid)
        return tuple(tr[k] for k in sorted(tr, key=lambda s: s or "")) if tr else ()

    def rows_for_session(self, sid: str) -> tuple[Row, ...]:
        rows = (tr[sid] for tr in self.rows.values() if sid in tr)
        return tuple(sorted(rows, key=lambda r: (r.sub_gen, r.thread_id)))

    def row_for(self, tid: str, sid: str | None) -> Row | None:
        return tr.get(sid) if (tr := self.rows.get(tid)) else None

    def all_rows(self) -> tuple[Row, ...]:
        return tuple(r for t in sorted(self.rows) for r in self.rows_for_thread(t))

    def _token_rows(self, tok: Token) -> tuple[Row, ...]:
        if isinstance(tok, tuple):
            return (r,) if (r := self.row_for(tok[1], None)) is not None else ()
        return self.rows_for_session(tok)

    def _eligible(self, r: Row, log: ThreadLog) -> bool:
        return due(r, log) and self.failed.get(r.key) != batch_sig(r, log)

    def on_ingest(self, tid: str) -> bool:
        if self.rows.get(tid):
            return False
        self.rows[tid] = {None: vacant_row(tid, -1)}
        self.failed.pop((tid, None), None)
        return True

    def plan_wake(self, tid: str, log: ThreadLog) -> tuple[Token, ...]:
        if self.closed:
            return ()
        out = [
            r.token
            for r in self.rows_for_thread(tid)
            if r.token not in self.busy and self._eligible(r, log)
        ]
        self.busy.update(out)
        return tuple(out)

    def release_busy(self, tokens: Iterable[Token]) -> bool:
        self.busy.difference_update(tokens)
        return self.is_idle()

    def pick_drain_step(
        self,
        tok: Token,
        logs: Mapping[str, ThreadLog],
        order: Mapping[str, int] | None = None,
    ) -> DrainStep | None:
        best: tuple[tuple[str, int, str], DrainStep] | None = None
        if not self.closed:
            for r in self._token_rows(tok):
                if (log := logs.get(r.thread_id)) is None or not due(r, log):
                    continue
                step, ts = _snapshot(r, log, max_files=self.max_turn_files)
                if ts is not None and self.failed.get(r.key) != step.sig_snap:
                    key = (ts, order.get(r.thread_id, 0) if order else 0, r.thread_id)
                    if best is None or key < best[0]:
                        best = (key, step)
        if best is None:
            self.busy.discard(tok)
            return None
        return best[1]

    def mark_failed(self, tid: str, sid: str | None, sig_snap: BatchSig) -> bool:
        if self.row_for(tid, sid) is None:
            return False
        self.failed[(tid, sid)] = sig_snap
        return True

    def can_bind_new(self, sid: str, *, allow_opening: int = 0) -> bool:
        return not (
            self.rows_for_session(sid)
            or sid in self.busy
            or self.opening_subs.get(sid, 0) > allow_opening
        )

    def _check_new_sid(self, drop: Token, sid: str, label: str) -> None:
        if not sid or not self.can_bind_new(sid):
            self.busy.discard(drop)
            if not sid:
                raise ValueError("session_id must be a non-empty string")
            raise ValueError(f"{label} session {sid!r} is already in use")

    def claim_spawn(
        self, tid: str, sid: str, log: ThreadLog | None = None
    ) -> str | None:
        tok: SpawnToken = ("spawn", tid)
        self._check_new_sid(tok, sid, "spawned")
        rv = self.row_for(tid, None)
        if (
            self.closed
            or rv is None
            or (log is not None and not self._eligible(rv, log))
        ):
            self.busy.discard(tok)
            return None
        self.rows[tid] = {sid: self._new_real(tid, sid, rv.cur, rv.fresh)}
        self.failed.pop((tid, None), None)
        self.busy.discard(tok)
        self.busy.add(sid)
        return sid

    def advance_cursor(
        self,
        tid: str,
        sid: str,
        pos: int,
        log: ThreadLog,
        *,
        turn_ok: bool = False,
    ) -> bool:
        if (r := self.row_for(tid, sid)) is None:
            return False
        base = max(r.cur, pos)
        cur = base if base < r.replay_until else own_end(log, base, r.as_id)
        next_replay = r.replay_until if cur < r.replay_until else -1
        if turn_ok:
            self.failed.pop(r.key, None)
        elif cur == r.cur and next_replay == r.replay_until:
            return False
        fresh = False if turn_ok else r.fresh
        self.rows[tid][sid] = Row(tid, sid, cur, fresh, r.as_id, r.sub_gen, next_replay)
        return True

    def can_rebuild(self, sid: str) -> bool:
        if self.closed or not self.rows_for_session(sid):
            self.busy.discard(sid)
            return False
        return True

    def finish_rebuild(
        self,
        old_sid: str,
        new_sid: str,
        *,
        prompt_tid: str | None = None,
        logs: Mapping[str, ThreadLog] | None = None,
    ) -> RebuildOutcome:
        self._check_new_sid(old_sid, new_sid, "replacement")
        if self.closed or not self.rows_for_session(old_sid):
            self.busy.discard(old_sid)
            return RebuildOutcome((), None)
        owns = prompt_tid is not None and self.row_for(prompt_tid, old_sid) is not None
        renamed: list[str] = []
        for tid in sorted(self.rows):
            if (r := self.rows[tid].pop(old_sid, None)) is not None:
                lg = logs.get(tid) if logs is not None else None
                ru = (
                    max(r.replay_until, _replay_end(lg, r.cur, r.as_id))
                    if lg is not None
                    else r.replay_until
                )
                self.rows[tid][new_sid] = Row(
                    tid, new_sid, r.cur, True, r.as_id, r.sub_gen, ru
                )
                renamed.append(tid)
        self.failed = {k: v for k, v in self.failed.items() if k[1] != old_sid}
        self.busy.discard(old_sid)
        self.busy.add(new_sid)
        self.busy_sessions.discard(old_sid)
        tids = tuple(renamed)
        if prompt_tid is None or owns:
            return RebuildOutcome(tids, new_sid, retry=owns)
        return RebuildOutcome(
            tids, new_sid, handoff_drain=self.handoff_or_drop(new_sid, logs or {})
        )

    def subscribe(self, tid: str, sid: str, log: ThreadLog) -> bool:
        if not sid:
            raise ValueError("session_id must be a non-empty string")
        tr = self.rows.get(tid)
        if tr and sid in tr:
            return False
        self.failed.pop((tid, sid), None)
        if not tr:
            cur = -1
        elif (rv := tr.get(None)) is not None:
            self.failed.pop((tid, None), None)
            has_u = any(m.role == "user" for m in unread(rv, log))
            cur, self.rows[tid] = (rv.cur if has_u else len(log.entries) - 1), {}
        else:
            cur = len(log.entries) - 1
        self.rows.setdefault(tid, {})[sid] = self._new_real(tid, sid, cur)
        return True

    def bind_thread(
        self, tid: str, sid: str, log: ThreadLog, *, reserved: bool = False
    ) -> bool:
        if not sid:
            raise ValueError("session_id must be a non-empty string")
        tr = self.rows.get(tid)
        if tr and len(tr) == 1 and sid in tr:
            return False
        if tr and any(s is not None for s in tr):
            raise ValueError(f"thread {tid!r} already has a subscribed session")
        if not self.can_bind_new(sid, allow_opening=1 if reserved else 0):
            raise ValueError(f"session {sid!r} is already bound or opening")
        return self.subscribe(tid, sid, log)

    def unsubscribe(self, tid: str, sid: str) -> bool:
        tr = self.rows.get(tid)
        if not tr or sid not in tr:
            return False
        row = tr.pop(sid)
        self.failed.pop((tid, sid), None)
        if not tr:
            self.rows[tid] = {None: vacant_row(tid, row.cur)}
            self.failed.pop((tid, None), None)
        return True

    def adjust_opening_sub(self, sid: str, delta: int) -> None:
        if not sid:
            raise ValueError("session_id must be a non-empty string")
        if delta > 0 and self.closed:
            raise RuntimeError("Router is closed")
        if (rem := self.opening_subs.get(sid, 0) + delta) > 0:
            self.opening_subs[sid] = rem
        else:
            self.opening_subs.pop(sid, None)

    def open_thread_init(self, tid: str) -> None:
        if self.closed:
            raise RuntimeError("Router is closed")
        if not self.on_ingest(tid):
            raise ValueError(f"thread {tid!r} already exists")

    def open_thread_finalize(
        self,
        tid: str,
        cur: int,
        *,
        subscribe: str | None = None,
        with_prompt: bool = False,
    ) -> None:
        if cur < -1 or (subscribe is not None and with_prompt):
            raise ValueError("invalid finalize arguments")
        if self.closed:
            raise RuntimeError("Router is closed")
        if self.row_for(tid, None) is None:
            raise RuntimeError(f"thread {tid!r} has no vacant row to finalize")
        tok: SpawnToken = ("spawn", tid)
        if with_prompt and tok in self.busy:
            raise RuntimeError(f"thread {tid!r} is already spawning")
        if subscribe is not None:
            self.rows[tid] = {subscribe: self._new_real(tid, subscribe, cur)}
            self.failed.pop((tid, None), None)
            self.failed.pop((tid, subscribe), None)
        else:
            self.rows[tid] = {None: vacant_row(tid, cur)}
            if with_prompt:
                self.busy.add(tok)

    def handoff_or_drop(self, tok: Token, logs: Mapping[str, ThreadLog]) -> bool:
        more = not self.closed and any(
            (lg := logs.get(r.thread_id)) is not None and self._eligible(r, lg)
            for r in self._token_rows(tok)
        )
        if not more:
            self.busy.discard(tok)
        return more

    def prompt_prepare_turn(
        self, tid: str, sid: str, logs: Mapping[str, ThreadLog]
    ) -> tuple[DrainStep | None, bool]:
        if self.closed or (r := self.row_for(tid, sid)) is None:
            return None, self.handoff_or_drop(sid, logs)
        return (
            _snapshot(r, logs.get(tid, _EMPTY_LOG), max_files=self.max_turn_files)[0],
            False,
        )

    def reset_and_repair(
        self,
        threads: Mapping[str, tuple[ThreadStatus, ThreadLog]],
        *,
        prune_missing: bool = True,
    ) -> bool:
        self.busy, self.failed, self.opening_subs = set(), {}, {}
        self.busy_sessions, self.typing, self.closed, chg = (
            set(),
            TypingAutomaton(),
            False,
            False,
        )
        if prune_missing:
            for tid in [t for t in self.rows if t not in threads]:
                del self.rows[tid]
                chg = True
        for tid, (st, log) in sorted(threads.items()):
            if log.entries and not self.rows.get(tid):
                cur = len(log.entries) - 1 if st == "done" else -1
                self.rows[tid] = {None: vacant_row(tid, cur)}
                chg = True
        return chg

    def due_threads(self, logs: Mapping[str, ThreadLog]) -> tuple[str, ...]:
        return tuple(
            tid
            for tid in sorted(self.rows)
            if (lg := logs.get(tid)) is not None
            and any(self._eligible(r, lg) for r in self.rows_for_thread(tid))
        )

    def mark_closed(self) -> bool:
        self.closed = True
        return self.is_idle()

    def want_typing(self, tid: str) -> bool:
        tr = self.rows.get(tid)
        return bool(tr and any(s in self.busy_sessions for s in tr if s is not None))

    def set_session_busy(self, sid: str, busy: bool) -> tuple[str, ...]:
        (self.busy_sessions.add if busy else self.busy_sessions.discard)(sid)
        return tuple(r.thread_id for r in self.rows_for_session(sid))
