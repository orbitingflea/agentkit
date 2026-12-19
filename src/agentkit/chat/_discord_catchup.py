"""Pure B2 Discord catch-up, adoption floor, archive, and READY decision logic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import agentkit.chat._discord_events as e
from agentkit.chat._discord_wire import SNOWFLAKE_OVERLAP, snowflake_timestamp

DEFAULT_PAGE_SIZE, MAX_SYNC_RETRIES, RETRY_BASE, RETRY_MAX = 100, 4, 1.0, 60.0

Sfs = Sequence[int]
MsgAct = Literal["fetch_channel", "starter", "adopt", "catchup", "ingest", "ignore"]
SyncAct = Literal["skip", "noop", "catchup"]
UpdateAct = Literal["ignore", "noop", "archive", "unarchive", "unarchive_catchup"]


class RetryDecision(NamedTuple):
    action: Literal["permanent_done", "retry", "exhausted"]
    delay: float
    next_attempt: int


class ThreadSyncState(NamedTuple):
    caught: int = 0
    last_activity_mono: float = 0.0
    last_archived_mono: float = 0.0

    def mark_created(self, epoch: int, mono: float) -> ThreadSyncState:
        return self.mark_caught(epoch).mark_activity(mono)

    mark_adopted = mark_created

    def mark_activity(self, mono: float) -> ThreadSyncState:
        return self._replace(last_activity_mono=max(self.last_activity_mono, mono))

    def mark_archived(self, mono: float) -> ThreadSyncState:
        return self._replace(last_archived_mono=max(self.last_archived_mono, mono))

    def mark_caught(self, ep: int) -> ThreadSyncState:
        return self._replace(caught=max(self.caught, ep))

    def on_enqueue(self, ev: e.ThreadEvent) -> ThreadSyncState:
        if isinstance(ev, e.MessageEvent):
            kind = e.classify_channel_kind(ev.raw_kind)
            return self.mark_activity(ev.received_mono) if kind != "parent" else self
        if isinstance(ev, e.ThreadUpdateEvent) and ev.archived is False:
            return self.mark_activity(ev.received_mono)
        return self

    def should_skip_sync(self, ev: e.SyncEvent) -> bool:
        a = self.last_archived_mono
        return a > ev.received_mono and a >= self.last_activity_mono

    def should_reconcile_close(self, ev: e.ReconcileInactiveEvent, epoch: int) -> bool:
        return ev.ready_epoch == epoch and self.last_activity_mono < ev.ready_mono

    def begin_catchup(
        self, ep: int, after: int, size: int = DEFAULT_PAGE_SIZE
    ) -> CatchupScan | None:
        return CatchupScan(ep, after, size) if self.caught < ep else None

    def decide_message(self, ev: e.MessageEvent, epoch: int, known: bool) -> MsgAct:
        kind = e.classify_channel_kind(ev.raw_kind)
        if kind == "uncached":
            return "fetch_channel"
        if kind == "parent":
            return "starter" if ev.parsed.mentioned else "ignore"
        if kind != "thread" or ev.parent_id is None:
            return "ignore"
        if not known:
            return "adopt" if ev.parsed.mentioned else "ignore"
        return "catchup" if self.caught < epoch else "ingest"

    def decide_sync(self, ev: e.SyncEvent, epoch: int, known: bool) -> SyncAct:
        if not known or self.should_skip_sync(ev):
            return "skip"
        return "catchup" if self.caught < epoch else "noop"

    def decide_update(
        self, ev: e.ThreadUpdateEvent, epoch: int, known: bool, sfs: Sfs = ()
    ) -> UpdateAct:
        if not known:
            return "ignore"
        if ev.archived is False:
            return "unarchive_catchup" if self.caught < epoch else "unarchive"
        if ev.archived is True:
            return "archive" if should_apply_archive(ev, epoch, sfs) else "ignore"
        return "noop"


class CatchupScan(NamedTuple):
    target_epoch: int
    after: int
    page_size: int = DEFAULT_PAGE_SIZE

    def eligible_ids(self, ids: Sfs) -> tuple[int, ...]:
        return tuple(mid for mid in ids if mid > self.after)

    def advance_page(
        self, st: ThreadSyncState, ids: Sfs
    ) -> tuple[ThreadSyncState, CatchupScan | None]:
        if not ids or len(ids) < self.page_size or max(ids) <= self.after:
            return st.mark_caught(self.target_epoch), None
        return st, CatchupScan(self.target_epoch, max(ids), self.page_size)

    def on_error(
        self,
        st: ThreadSyncState,
        status: object = None,
        attempt: int = 0,
        max_retries: int | None = MAX_SYNC_RETRIES,
    ) -> tuple[ThreadSyncState, RetryDecision]:
        if is_permanent_http_status(status):
            dec = RetryDecision("permanent_done", 0.0, attempt)
            return st.mark_caught(self.target_epoch), dec
        nxt = attempt + 1
        if max_retries is not None and nxt >= max_retries:
            return st, RetryDecision("exhausted", 0.0, nxt)
        delay = min(RETRY_BASE * (2.0 ** min(attempt, 20)), RETRY_MAX)
        return st, RetryDecision("retry", delay, nxt)


def resolve_adoption_floor(
    tid: int, floor: int | None, auto: int | None, sfs: Sfs = ()
) -> int:
    if floor is not None:
        return floor
    return tid if (auto is not None or not sfs) else min(sfs)


def catchup_after(
    tid: int, floor: int, sfs: Sfs = (), overlap: int = SNOWFLAKE_OVERLAP
) -> int:
    return max(tid, floor, (max(sfs) if sfs else tid) - overlap)


def is_permanent_http_status(status: object) -> bool:
    ok = isinstance(status, int) and not isinstance(status, bool)
    return ok and 400 <= status < 500 and status != 429


def should_apply_archive(ev: e.ThreadUpdateEvent, epoch: int, sfs: Sfs = ()) -> bool:
    if ev.archived is not True or ev.epoch < epoch:
        return False
    if ev.archive_ts is None or not sfs or (newest := max(sfs)) < (1 << 22):
        return True
    return snowflake_timestamp(newest) < ev.archive_ts


def should_abandon_backoff(
    queue: Sequence[e.ThreadEvent], epoch: int, sfs: Sfs = ()
) -> bool:
    h = queue[0] if len(queue) > 1 else None
    is_un = isinstance(h, e.ThreadUpdateEvent) and h.archived is False
    if not isinstance(h, e.SyncEvent) and not is_un:
        return False
    for ev in queue[1:]:
        if isinstance(ev, e.MessageEvent):
            return False
        if isinstance(ev, e.ThreadUpdateEvent) and should_apply_archive(ev, epoch, sfs):
            return True
    return False
