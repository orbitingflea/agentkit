"""Admitted batch lifecycle, sole State writer, turn timing, and receipted delivery."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit.helper import (
    Config,
    Cursor,
    HookEvent,
    PartialTurn,
    Post,
    State,
    Talk,
    _agent,
    _config,
    _deliver,
    _reply,
)
from agentkit.helper._fs import json_text, queue_event_timestamp
from agentkit.helper._launch import LaunchDistribution, parse_launch_distribution
from agentkit.helper._reply import _ActiveItem, _LoadedItem
from agentkit.helper._root import (
    Root,
    clear_partial,
    prepare_partial,
)
from agentkit.helper._slots import SlotLease, run_timed_turn
from agentkit.helper._transcript import StreamSnapshot, Work, read_snapshot


def _clear_delivered(state: State) -> None:
    state["delivered"] = []
    state["delivered_for"] = []


def _drop_delivered_for_plugins(state: State, plugins: Iterable[str]) -> None:
    prefixes = tuple(f"{name}:" for name in plugins)
    if not prefixes or not state["delivered"]:
        return
    state["delivered"] = [r for r in state["delivered"] if not r.startswith(prefixes)]
    if not state["delivered"]:
        state["delivered_for"] = []


def deliver_post(
    post: Post,
    key: str,
    ev: HookEvent,
    state: State,
    conf: Config,
    *,
    ordinal: int = 0,
    root: Root,
    log: logging.Logger,
) -> None:
    """Deliver one post with cooldown, receipt dedup, state save, and callback."""
    cooldown_s = _deliver.valid_cooldown_s(getattr(post, "cooldown_s", 0.0), key, log)
    now = time.time()
    receipt_key = _reply.format_receipt_key(key, post.key, ordinal)
    delivered = state.setdefault("delivered", [])
    if receipt_key in delivered or (
        post.key and now - state["posted"].get(key, 0.0) < cooldown_s
    ):
        return
    _deliver.send(post, _deliver.inbox_target(ev), conf, key=key)
    if post.key:
        state["posted"][key] = now
    delivered.append(receipt_key)
    root.save(state)
    if fn := getattr(post, "on_delivered", None):
        fn()


def _drop_talk(state: State, *, reset_line: bool = True) -> None:
    state["talk"] = None
    if reset_line:
        state["mark"]["line"] = 0
    if (pt := state.get("partial_turn")) is not None:
        pt["talk"] = None
        if reset_line:
            pt["seen"] = None


def _retain_state(
    root: Root,
    state: State,
    old_crashes: dict[str, int],
    files: list[Path],
    reason: str,
    clear_crashes: bool,
    log: logging.Logger,
    *,
    drop_talk: bool = False,
    reset_line: bool = True,
    ttl_s: int = _config.BATCH_TTL_S,
) -> bool:
    log.warning("retain batch for %s: %s", root.helper, reason)
    if drop_talk:
        _drop_talk(state, reset_line=reset_line)
    finish_now = time.time()
    first_fail = state["first_fail"]
    remaining: list[Path] = []
    for f in files:
        ts = first_fail.setdefault(f.name, finish_now)
        if finish_now - ts >= ttl_s:
            log.warning("dead-letter %s: reason=expired_ttl", f)
            try:
                f.rename(f.with_suffix(".dead"))
            except FileNotFoundError:
                first_fail.pop(f.name, None)
                state["crashes"].pop(f.name, None)
            except OSError:
                log.warning("dead-letter rename failed for %s; retaining", f)
                remaining.append(f)
            else:
                first_fail.pop(f.name, None)
                state["crashes"].pop(f.name, None)
        else:
            remaining.append(f)
    rem_names = {f.name for f in remaining}
    state["first_fail"] = {k: v for k, v in first_fail.items() if k in rem_names}
    if not remaining:
        state["crashes"] = {}
        state["first_fail"] = {}
        _clear_delivered(state)
        clear_partial(state)
        state["retry_at"] = finish_now + _config.RETRY_S if root.queued() else 0.0
        root.save(state)
        return False
    state["crashes"] = (
        {}
        if clear_crashes
        else {f.name: old_crashes[f.name] for f in remaining if f.name in old_crashes}
    )
    kept_for = [n for n in state.get("delivered_for", []) if n in rem_names]
    if not state["delivered"] or not kept_for:
        _clear_delivered(state)
    else:
        state["delivered_for"] = kept_for
    kept_h = [n for n in state.get("handled_for", []) if n in rem_names]
    if (state.get("handled_plugins") or state.get("partial_tries")) and kept_h:
        state["handled_for"] = kept_h
    else:
        clear_partial(state)
    state["retry_at"] = finish_now + _config.RETRY_S
    root.save(state)
    return False


def _finish_files(
    root: Root, state: State, files: list[Path], *, clears_queue: bool = True
) -> bool:
    state["crashes"] = {}
    state["first_fail"] = {}
    state["retry_at"] = 0.0
    clear_partial(state)
    if not clears_queue:
        _clear_delivered(state)
        root.save(state)
        return True
    if not state["delivered"]:
        state["delivered_for"] = []
    root.save(state)
    for f in files:
        f.unlink(missing_ok=True)
    if state["delivered"] or state.get("delivered_for"):
        _clear_delivered(state)
        root.save(state)
    return True


@dataclass(slots=True)
class Batch:
    root: Root
    conf: Config
    helper: Config
    dist: LaunchDistribution
    mcp: Config
    cwd: Path
    files: list[Path]
    events: tuple[HookEvent, ...]
    transcript: StreamSnapshot | None
    plugins: list[_LoadedItem]
    bound: list[str]
    failed_plugins: list[str]
    handled_plugins: list[str]
    partial_tries: int
    lease: SlotLease
    turns: list[dict[str, Any]]
    now: float
    log: logging.Logger
    _state: State
    _prior_crashes: dict[str, int]
    max_input_tokens: int | None = None
    event_timestamps: tuple[float | None, ...] = ()
    _turn_lock: threading.Lock = field(default_factory=threading.Lock)

    def delivered_receipts(self, name: str) -> tuple[str, ...]:
        return _reply.delivered_receipts_for(self._state, name)

    @property
    def _is_scheduled_stateful(self) -> bool:
        return "work_tokens" in self.helper and self.helper.get("stateless") is not True

    @property
    def talk(self) -> Talk | None:
        if (pt := self._state.get("partial_turn")) is not None:
            return pt["talk"]
        return self._state["talk"]

    def mark_failed(self, name: str) -> None:
        if name not in self.failed_plugins:
            self.failed_plugins.append(name)

    def cursor(self, seen: int) -> Cursor | None:
        if self.transcript is None:
            return None
        try:
            delta = self.transcript.delta(seen)
        except Exception:
            self.log.exception(
                "transcript delta extraction failed for %s",
                self.transcript.source.target.origin,
            )
            delta = ""
        return self.transcript.cursor(seen, delta)

    def tools_and_preamble(
        self, items: list[_LoadedItem] | None = None
    ) -> tuple[list[str], str]:
        return _reply.tools_and_preamble(self.plugins if items is None else items)

    def collect_active(
        self, cur: Cursor | None, *, items: list[_LoadedItem] | None = None
    ) -> list[_ActiveItem]:
        return _reply.collect_active(
            self.plugins if items is None else items,
            self.events,
            cur,
            self.handled_plugins,
            self.failed_plugins,
            self.log,
            max_input_tokens=self.max_input_tokens,
            state=self._state,
            event_timestamps=self.event_timestamps,
        )

    def timed_turn(
        self,
        call: Callable[[], Any],
        *,
        launch: Mapping[str, Any],
        slot_wait_ms: int | None = None,
        request_key: str | None = None,
        lease: SlotLease | None = None,
    ) -> tuple[Any, float]:
        return run_timed_turn(
            self.turns,
            self._turn_lock,
            call,
            helper=self.root.helper,
            session=self.events[-1]["session_id"],
            lease=self.lease if lease is None else lease,
            launch=launch,
            slot_wait_ms=slot_wait_ms,
            request_key=request_key,
        )

    def _deliver_posts(self, name: str, posts: tuple[Post, ...]) -> None:
        keyless_idx = 0
        ev = self.events[-1]
        for post in posts:
            key = f"{name}:{post.key}" if post.key else f"{name}:"
            deliver_post(
                post,
                key,
                ev,
                self._state,
                self.conf,
                ordinal=keyless_idx,
                root=self.root,
                log=self.log,
            )
            if not post.key:
                keyless_idx += 1

    def settle(
        self,
        reason: str,
        *,
        talk: Talk | None,
        ran_at: float | None,
        clear_crashes: bool,
        drop_talk: bool = False,
        counts: bool = True,
        is_hopeless: bool = False,
    ) -> bool:
        """Move the bookmark, or keep the batch for the plugins that did not finish."""
        from agentkit.agent import SessionViewError, settle_round

        checkpoint = self.transcript.checkpoint() if self.transcript else None
        state = self._state
        state["handled_plugins"] = list(self.handled_plugins)
        state["handled_for"] = [f.name for f in self.files]
        state.pop("handled_tx", None)
        if checkpoint is not None:
            state["handled_tx"] = checkpoint
        if ran_at is not None:
            state["partial_turn"] = PartialTurn(
                ran_at=ran_at,
                talk=talk,
                seen=checkpoint if (talk or self._is_scheduled_stateful) else None,
            )
        try:
            after = settle_round(
                self.bound,
                self.handled_plugins,
                counts=counts,
                is_hopeless=is_hopeless,
                has_more=self.transcript is not None and self.transcript.more,
                tries=self.partial_tries,
                limit=_config.MAX_TRIES,
            )
        except SessionViewError as exc:
            return self.retain(
                f"no bookmark rule: {exc}",
                clear_crashes=clear_crashes,
                drop_talk=drop_talk,
            )
        if after.skipped:
            self.log.warning(
                "bookmark of %s moves on, skipping plugins %s: %s",
                self.root.helper,
                ", ".join(after.skipped),
                reason,
            )
        if after.saves:
            return self._save_bookmark(talk, ran_at, after.clears_queue)
        state["partial_tries"] = self.partial_tries = after.tries
        return self.retain(reason, clear_crashes=clear_crashes, drop_talk=drop_talk)

    def finish_idle(
        self,
        *,
        talk: Talk | None,
        drop_talk: bool = False,
        fail_reason: str = "all plugin prompts failed",
    ) -> bool:
        if self.failed_plugins and not self.handled_plugins:
            return self.retain(fail_reason, clear_crashes=False, drop_talk=drop_talk)
        return self.settle(
            f"partial plugin failure ({', '.join(self.failed_plugins)})",
            talk=talk,
            ran_at=None,
            clear_crashes=False,
            drop_talk=drop_talk,
        )

    def finish_turn(
        self,
        active: list[_ActiveItem],
        rec: Any,
        *,
        talk: Talk | None,
        ran_at: float | None,
        drop_talk: bool = False,
        posts: tuple[Post, ...] | None = None,
    ) -> bool:
        if not self._state["delivered"]:
            self._state["delivered_for"] = [f.name for f in self.files]
        retry_batch = False
        try:
            if posts is not None:
                name = active[0][0]
                self._deliver_posts(name, posts)
                if name not in self.handled_plugins:
                    self.handled_plugins.append(name)
                err = None
            else:
                err, retry_batch = _reply.route_reply(
                    active,
                    rec,
                    self._deliver_posts,
                    self.handled_plugins,
                    self.failed_plugins,
                    self.log,
                )
        except Exception as exc:
            self.log.exception("delivery failed for %s", self.root.helper)
            if posts is not None and ran_at is not None:
                # The retry can send saved posts without another model run.
                self._state["mark"]["ran_at"] = ran_at
            return self.retain(
                f"delivery error: {exc}", clear_crashes=True, drop_talk=drop_talk
            )
        if err is not None and (
            not self.handled_plugins or err == "unparseable merged reply"
        ):
            return self.retain(err, clear_crashes=True, drop_talk=drop_talk)
        return self.settle(
            err or f"partial plugin failure ({', '.join(self.failed_plugins)})",
            talk=talk,
            ran_at=ran_at,
            clear_crashes=True,
            drop_talk=drop_talk,
            counts=not retry_batch,
        )

    def retain(
        self, reason: str, *, clear_crashes: bool, drop_talk: bool = False
    ) -> bool:
        return _retain_state(
            self.root,
            self._state,
            self._prior_crashes,
            self.files,
            reason,
            clear_crashes,
            self.log,
            drop_talk=drop_talk,
            reset_line=not self._is_scheduled_stateful,
        )

    def _save_bookmark(
        self, talk: Talk | None, ran_at: float | None, clears_queue: bool
    ) -> bool:
        state, snap = self._state, self.transcript
        state["talk"] = talk
        mark = state["mark"]
        pt = state.get("partial_turn")
        if ran_at is not None:
            mark["ran_at"] = ran_at
        elif pt is not None:
            mark["ran_at"] = pt["ran_at"]
        if snap is None:
            mark["size_bytes"] = 0
            mark.pop("size_session", None)
            mark["line"] = 0
        else:
            checkpoint = snap.checkpoint()
            mark.update(**checkpoint)
            mark["size_bytes"] = snap.growth_size
            if snap.source.target.kind == "t3":
                mark["size_session"] = self.events[-1]["session_id"]
            else:
                mark.pop("size_session", None)
            if (not self._is_scheduled_stateful or not self.bound) and talk is None:
                mark["line"] = 0
            elif ran_at is not None:
                mark["line"] = snap.source.end_seq
            elif pt is not None:
                mark["line"] = (
                    snap.source.end_seq
                    if pt["seen"] == checkpoint
                    else (snap.mark_seen if self._is_scheduled_stateful else 0)
                )
            else:
                mark["line"] = snap.mark_seen
        return _finish_files(self.root, state, self.files, clears_queue=clears_queue)


def admit(
    root: Root,
    conf: Config,
    lease: SlotLease,
    turns: list[dict[str, Any]],
    log: logging.Logger,
) -> Batch | bool:
    """Re-scan after slot acquisition, checkpoint crashes first, validate, and load plugins."""
    admitted = root.scan(log)
    if admitted is None:
        return False
    state, files, evs = admitted
    old_crashes = dict(state["crashes"])
    prior_crash = any(old_crashes.get(f.name, 0) >= 1 for f in files)
    now, mark = time.time(), state["mark"]
    fnames = [f.name for f in files]
    fset = set(fnames)
    prev_for = state.get("delivered_for") or []
    if state["delivered"] and (set(prev_for) & fset):
        state["delivered_for"] = list(dict.fromkeys([*prev_for, *fnames]))
    elif state["delivered"] or prev_for:
        _clear_delivered(state)
    helpers = conf.get("helper")
    h = helpers.get(root.helper) if isinstance(helpers, Mapping) else None
    scheduled_stateful = (
        isinstance(h, Mapping) and "work_tokens" in h and h.get("stateless") is not True
    )
    prepare_partial(state, fset)
    if prior_crash:
        _drop_talk(state, reset_line=not scheduled_stateful)

    state["crashes"] = {f.name: old_crashes.get(f.name, 0) + 1 for f in files}
    root.save(state)

    def _early_retain(reason: str, ttl_s: int = _config.BATCH_TTL_S) -> bool:
        return _retain_state(
            root,
            state,
            old_crashes,
            files,
            reason,
            False,
            log,
            reset_line=not scheduled_stateful,
            ttl_s=ttl_s,
        )

    if lease.error is not None:
        return _early_retain(lease.error)
    if not isinstance(h, Mapping) or not h:
        return _early_retain(f"missing helper {root.helper}")
    try:
        dist = parse_launch_distribution(h.get("launch"))
    except (TypeError, ValueError) as exc:
        return _early_retain(f"invalid launch config: {exc}")
    ws = h.get("workspace")
    if ws not in ("transcript", "empty"):
        return _early_retain(f"invalid or missing workspace {ws!r} for {root.helper}")
    from agentkit.agent import SessionViewError, prepare_hook_batch

    target, evs, requires_trace = prepare_hook_batch(evs)
    scheduled = "work_tokens" in h
    required = ws == "transcript" or scheduled or requires_trace
    snap = None
    if target is None:
        if required:
            if any(
                ev.get("scheduled_fresh") is True and not ev.get("t3_run_id")
                for ev in evs
            ):
                log.warning(
                    "dropping scheduled_fresh batch for %s: missing t3_run_id "
                    "(requires T3 Code with runId support)",
                    root.helper,
                )
            return _finish_files(root, state, files)
    else:
        try:
            work = read_snapshot(target, mark, h, files[-1], evs[-1], now)
            if work is Work.WAIT:
                state["crashes"] = old_crashes
                root.save(state)
                return False
            if work is Work.EMPTY:
                return _finish_files(root, state, files)
            snap = work
        except (OSError, ValueError, SessionViewError) as exc:
            if required:
                ttl_s = (
                    _config.MISSING_TRANSCRIPT_TTL_S
                    if target.kind == "file" and target.check() == "missing"
                    else _config.BATCH_TTL_S
                )
                return _early_retain(f"transcript unreadable: {exc}", ttl_s)
            log.exception("transcript delta extraction failed for %s", target.origin)

    end, old_end = snap.checkpoint() if snap else None, state.get("handled_tx")
    if snap and scheduled and not snap.source.continued and end != old_end:
        _drop_delivered_for_plugins(state, state.get("handled_plugins", ()))
        state["talk"] = None
        clear_partial(state)
    hp = state.get("handled_plugins", [])
    if hp:
        from agentkit.agent import RoundBatch, round_covers

        old = RoundBatch(state.get("handled_for", []), json_text(old_end))
        try:
            if not round_covers(old, RoundBatch(fnames, json_text(end))):
                _drop_delivered_for_plugins(state, hp)
                clear_partial(state)
                hp = []
        except SessionViewError as exc:
            return _early_retain(f"no bookmark rule: {exc}")
    base = snap.cursor() if snap else None

    path = snap.source.file_path if snap else None
    cwd = (
        Path(path).parent
        if path and _config.allow_read_files(h)
        else root.state_root / "empty"
    )
    cwd.mkdir(parents=True, exist_ok=True)
    max_in = _agent.resolve_max_input_tokens(dist, h)
    ev_ts = tuple(
        queue_event_timestamp(f, ev) for f, ev in zip(files, evs, strict=True)
    )
    loaded, bound, load_failed = _reply.load_plugins(
        conf,
        root.helper,
        evs,
        base,
        stateless=h.get("stateless") is True,
        handled=set(hp),
        log=log,
        max_input_tokens=max_in,
        state=state,
        event_timestamps=ev_ts,
    )
    b = Batch(
        root,
        conf,
        h,
        dist,
        _config.effective_mcp(conf),
        cwd,
        files,
        evs,
        snap,
        loaded,
        bound,
        load_failed,
        list(hp),
        state.get("partial_tries", 0),
        lease,
        turns,
        now,
        log,
        state,
        old_crashes,
        max_in,
        ev_ts,
    )
    if not loaded:
        idle_talk = (
            None
            if h.get("stateless") is True
            else (b.talk if (b.failed_plugins or b.handled_plugins) else None)
        )
        return b.finish_idle(
            talk=idle_talk,
            fail_reason="all plugins failed to load",
        )
    return b
