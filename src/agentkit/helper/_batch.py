"""Admitted batch lifecycle, sole State writer, turn timing, and receipted delivery."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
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
from agentkit.helper._launch import LaunchDistribution, parse_launch_distribution
from agentkit.helper._reply import _ActiveItem, _LoadedItem
from agentkit.helper._root import (
    Root,
    clear_partial,
    make_partial_turn,
    partial_commit_fields,
    prepare_partial,
    set_partial,
)
from agentkit.helper._slots import SlotLease, run_timed_turn
from agentkit.helper._stream import (
    AfterCommit,
    StreamRead,
    StreamWait,
    read_stream,
    resolve_target,
)


def _clear_delivered(state: State) -> None:
    state["delivered"] = []
    state["delivered_for"] = []


def deliver_post(
    post: Post,
    key: str,
    ev: HookEvent,
    state: State,
    conf: Config,
    *,
    ordinal: int = 0,
    root: Root | None = None,
    log: logging.Logger | None = None,
) -> None:
    """Deliver one post with cooldown, receipt dedup, state save, and callback."""
    logger = logging.getLogger(__name__) if log is None else log
    cooldown_s = _deliver.valid_cooldown_s(
        getattr(post, "cooldown_s", 0.0), key, logger
    )
    now = time.time()
    receipt_key = key if post.key else f"{key.removesuffix(':')}:#{ordinal}"
    delivered = state.setdefault("delivered", [])
    if receipt_key in delivered or (
        post.key and now - state["posted"].get(key, 0.0) < cooldown_s
    ):
        return
    _deliver.send(post, _deliver.inbox_target(ev), conf, key=key)
    if post.key:
        state["posted"][key] = now
    if receipt_key not in delivered:
        delivered.append(receipt_key)
    if root is not None:
        root.save(state)
    if fn := getattr(post, "on_delivered", None):
        fn()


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
) -> bool:
    log.warning("retain batch for %s: %s", root.helper, reason)
    if drop_talk:
        state["talk"] = None
        state["mark"]["line"] = 0
        if (pt := state.get("partial_turn")) is not None:
            pt["talk"] = None
            pt["line"] = 0
    finish_now = time.time()
    first_fail = state["first_fail"]
    remaining: list[Path] = []
    for f in files:
        ts = first_fail.setdefault(f.name, finish_now)
        if finish_now - ts >= _config.BATCH_TTL_S:
            log.warning("dead-letter %s: reason=expired_ttl", f)
            try:
                f.rename(f.with_suffix(".dead"))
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


def _commit_state(
    root: Root,
    state: State,
    files: list[Path],
    *,
    cur_val: Cursor | None = None,
    stream: StreamRead | None = None,
    talk: Talk | None = None,
    update_talk: bool = False,
    ran_at: float | None = None,
    mark_line: int | None = None,
    update_mark: bool = True,
) -> bool:
    if update_talk:
        state["talk"] = talk
    tk_active = state["talk"] is not None
    mark = state["mark"]
    if update_mark:
        if ran_at is not None:
            mark["ran_at"] = ran_at
        if cur_val is not None:
            if stream is not None:
                mark["target"] = stream.batch.target.to_dict()
                mark["cursor"] = stream.batch.end_cursor.to_dict()
            if not tk_active:
                mark["line"] = 0
            elif mark_line is not None:
                mark["line"] = mark_line
            else:
                mark["line"] = (
                    cur_val.total_lines
                    if ran_at is not None
                    else cur_val.last_seen_line
                )
        else:
            mark["line"] = 0
    state["crashes"] = {}
    state["first_fail"] = {}
    state["retry_at"] = 0.0
    clear_partial(state)
    after = AfterCommit.UNLINK if stream is None else stream.after_commit
    if after is not AfterCommit.UNLINK:
        _clear_delivered(state)
        root.save(state)
        return after is AfterCommit.DRAIN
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
    stream: StreamRead | None
    plugins: list[_LoadedItem]
    bound_count: int
    failed_plugins: list[str]
    handled_plugins: list[str]
    partial_tries: int
    lease: SlotLease
    turns: list[dict[str, Any]]
    now: float
    log: logging.Logger
    _state: State
    _prior_crashes: dict[str, int]
    _partial_turn: PartialTurn | None
    max_input_tokens: int | None = None
    _turn_lock: threading.Lock = field(default_factory=threading.Lock)

    def delivered_receipts(self, name: str) -> tuple[str, ...]:
        return _reply.delivered_receipts_for(self._state, name)

    @property
    def talk(self) -> Talk | None:
        if self._partial_turn is not None:
            return self._partial_turn["talk"]
        return self._state["talk"]

    @property
    def mark_line(self) -> int:
        return self._state["mark"].get("line", 0)

    @property
    def continuing(self) -> bool:
        return self.stream is not None and self.stream.continuing

    @property
    def committed_seen(self) -> int:
        return 0 if self.stream is None else self.stream.committed_seen

    @property
    def base_cursor(self) -> Cursor | None:
        return None if self.stream is None else self.stream.cursor(0)

    def mark_failed(self, name: str) -> None:
        if name not in self.failed_plugins:
            self.failed_plugins.append(name)

    def cursor(self, seen: int) -> Cursor | None:
        if self.stream is None:
            return None
        try:
            delta = self.stream.render_delta(seen)
        except Exception:
            self.log.exception(
                "session delta rendering failed for %s",
                self.stream.batch.target.origin,
            )
            delta = ""
        return self.stream.cursor(seen, delta)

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
            ord_i = 0 if post.key else keyless_idx
            deliver_post(
                post,
                key,
                ev,
                self._state,
                self.conf,
                ordinal=ord_i,
                root=self.root,
                log=self.log,
            )
            if not post.key:
                keyless_idx += 1

    def settle_partial(
        self,
        reason: str,
        *,
        cur_val: Cursor | None,
        talk: Talk | None,
        ran_at: float | None,
        clear_crashes: bool,
        drop_talk: bool = False,
        count_try: bool = True,
    ) -> bool:
        if count_try:
            self.partial_tries += 1
        sig = None if self.stream is None else self.stream.sig()
        if count_try and self.partial_tries >= _config.MAX_TRIES:
            self.log.warning(
                "exhausted partial plugin retries (%d/%d) for %s; skipping plugins: %s",
                self.partial_tries,
                _config.MAX_TRIES,
                self.root.helper,
                ", ".join(self.failed_plugins),
            )
            eff_ran_at, mark_line = (
                (ran_at, None)
                if ran_at is not None
                else partial_commit_fields(self._partial_turn, talk, sig)
            )
            return self.commit(
                cur_val=cur_val,
                talk=talk,
                ran_at=eff_ran_at,
                mark_line=mark_line,
            )
        if ran_at is not None:
            self._partial_turn = make_partial_turn(
                ran_at, talk, cur_val.total_lines if cur_val is not None else 0, sig
            )
        set_partial(
            self._state,
            self.handled_plugins,
            self.partial_tries,
            [f.name for f in self.files],
            sig,
            self._partial_turn,
        )
        return self.retain(reason, clear_crashes=clear_crashes, drop_talk=drop_talk)

    def finish_idle(
        self,
        *,
        cur_val: Cursor | None,
        talk: Talk | None,
        drop_talk: bool = False,
        fail_reason: str = "all plugin prompts failed",
    ) -> bool:
        if not self.failed_plugins:
            sig = None if self.stream is None else self.stream.sig()
            ran_at, mark_line = partial_commit_fields(self._partial_turn, talk, sig)
            return self.commit(
                cur_val=cur_val, talk=talk, ran_at=ran_at, mark_line=mark_line
            )
        if self.handled_plugins:
            return self.settle_partial(
                f"partial plugin failure ({', '.join(self.failed_plugins)})",
                cur_val=cur_val,
                talk=talk,
                ran_at=None,
                clear_crashes=False,
                drop_talk=drop_talk,
            )
        return self.retain(fail_reason, clear_crashes=False, drop_talk=drop_talk)

    def finish_turn(
        self,
        active: list[_ActiveItem],
        rec: Any,
        *,
        cur_val: Cursor | None,
        talk: Talk | None,
        ran_at: float,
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
            return self.retain(
                f"delivery error: {exc}", clear_crashes=True, drop_talk=drop_talk
            )
        if err is not None and (
            not self.handled_plugins or err == "unparseable merged reply"
        ):
            return self.retain(err, clear_crashes=True, drop_talk=drop_talk)
        if err is not None or self.failed_plugins:
            reason = err or f"partial plugin failure ({', '.join(self.failed_plugins)})"
            return self.settle_partial(
                reason,
                cur_val=cur_val,
                talk=talk,
                ran_at=ran_at,
                clear_crashes=True,
                drop_talk=drop_talk,
                count_try=not retry_batch,
            )
        return self.commit(cur_val=cur_val, talk=talk, ran_at=ran_at)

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
        )

    def commit(
        self,
        *,
        cur_val: Cursor | None = None,
        talk: Talk | None = None,
        ran_at: float | None = None,
        mark_line: int | None = None,
        update_mark: bool = True,
    ) -> bool:
        return _commit_state(
            self.root,
            self._state,
            self.files,
            cur_val=cur_val,
            stream=self.stream,
            talk=talk,
            update_talk=True,
            ran_at=ran_at,
            mark_line=mark_line,
            update_mark=update_mark,
        )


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
    hp, pt, h_for, h_tx, p_turn = prepare_partial(state, fset)
    if prior_crash:
        state["talk"] = None
        mark["line"] = 0
        if p_turn is not None:
            p_turn["talk"] = None
            p_turn["line"] = 0
    set_partial(state, hp, pt, h_for, h_tx, p_turn)

    state["crashes"] = {f.name: old_crashes.get(f.name, 0) + 1 for f in files}
    root.save(state)

    def _early_retain(reason: str) -> bool:
        return _retain_state(root, state, old_crashes, files, reason, False, log)

    if lease.error is not None:
        return _early_retain(lease.error)
    helpers = conf.get("helper")
    h = helpers.get(root.helper) if isinstance(helpers, Mapping) else None
    if not isinstance(h, Mapping) or not h:
        return _early_retain(f"missing helper {root.helper}")
    try:
        dist = parse_launch_distribution(h.get("launch"))
    except (TypeError, ValueError) as exc:
        return _early_retain(f"invalid launch config: {exc}")
    ws = h.get("workspace")
    if ws not in ("transcript", "empty"):
        return _early_retain(f"invalid or missing workspace {ws!r} for {root.helper}")
    target = resolve_target(evs)
    stream: StreamRead | None = None
    scheduled = "work_tokens" in h
    required = (
        ws == "transcript"
        or scheduled
        or (target is not None and target.stream_authoritative)
    )
    if required and target is None:
        return _commit_state(root, state, files, update_mark=False)
    if target is not None:
        from agentkit.agent import AgentKitAgentError

        try:
            outcome = read_stream(
                target,
                mark,
                h,
                last_hook=files[-1].stat().st_mtime,
                now=now,
            )
        except (OSError, ValueError, AgentKitAgentError) as exc:
            if required:
                return _early_retain(f"session stream unreadable: {exc}")
            log.exception("session stream read failed for %s", target.origin)
        else:
            if outcome is StreamWait.WAIT:
                state["crashes"] = old_crashes
                root.save(state)
                return False
            if outcome is StreamWait.EMPTY:
                return _commit_state(root, state, files, update_mark=False)
            stream = outcome

    if hp and (None if stream is None else stream.sig()) != h_tx:
        hp = []
        h_tx = None
        set_partial(state, hp, pt, h_for, h_tx, p_turn)

    base = None
    if stream is not None:
        if scheduled and not stream.continuing:
            state["talk"] = None
            hp, pt, p_turn = [], 0, None
            clear_partial(state)
        base = stream.cursor(0)

    target_dir = target.local_dir if target is not None else None
    cwd = (
        target_dir
        if (target_dir is not None and _config.allow_read_files(h))
        else root.state_root / "empty"
    )
    cwd.mkdir(parents=True, exist_ok=True)
    max_in = _agent.resolve_max_input_tokens(dist, h)
    loaded, bound_count, load_failed = _reply.load_plugins(
        conf,
        root.helper,
        evs,
        base,
        stateless=h.get("stateless") is True,
        handled=set(hp),
        log=log,
        max_input_tokens=max_in,
        state=state,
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
        stream,
        loaded,
        bound_count,
        load_failed,
        list(hp),
        pt,
        lease,
        turns,
        now,
        log,
        state,
        old_crashes,
        p_turn,
        max_in,
    )
    if not loaded:
        idle_cur = (
            None
            if stream is None
            else stream.cursor(
                min(b.mark_line, b.committed_seen) if (b.talk and b.continuing) else 0
            )
        )
        idle_talk = (
            None
            if h.get("stateless") is True
            else (b.talk if (b.failed_plugins or b.handled_plugins) else None)
        )
        return b.finish_idle(
            cur_val=idle_cur,
            talk=idle_talk,
            fail_reason="all plugins failed to load",
        )
    return b
