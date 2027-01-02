"""Stateless single-call and multi-request batched helper execution."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from agentkit.helper import (
    BatchRequest,
    BatchResult,
    Config,
    Ctx,
    Cursor,
    _agent,
    _config,
    _reply,
    _slots,
)
from agentkit.helper._batch import Batch
from agentkit.helper._launch import (
    LaunchDistribution,
    parse_request_launches,
    sample_launch,
    with_launch,
)
from agentkit.helper._reply import _LoadedItem, _turn_prompt
from agentkit.helper._slots import SlotLease

_PERMANENT_ERRORS: frozenset[str] = frozenset({"input_too_large"})
_POOL_BUSY_PREFIX = "launch hook: no_available_account"


def _busy_launch_key(
    chosen: Mapping[str, Any],
) -> tuple[str, str, str] | None:
    runner = chosen.get("runner")
    model = chosen.get("model")
    if (
        not isinstance(runner, str)
        or not runner
        or not isinstance(model, str)
        or not model
    ):
        return None
    if chosen.get("extra_env") or chosen.get("secret_env") or chosen.get("binary_path"):
        return None
    lane = chosen.get("lane")
    if lane is None:
        return (runner, model, "call")
    if not isinstance(lane, str) or not lane:
        return None
    return (runner, model, lane)


@dataclass(frozen=True, slots=True)
class _ErrorRecord:
    status: str
    error_kind: str
    error_message: str
    reply: str | None = None
    ok: bool = False
    duration_ms: int = 0
    usage: None = None


def _supports_native_system_prompt(h: Config) -> bool:
    return h["launch"].get("runner") not in ("codex", "agy")


def _prepare_stateless_prompts(
    h: Config,
    raw_sys: str | None,
    raw_prompt: str,
    *,
    preserve_empty_sys: bool,
) -> tuple[str | None, str]:
    if _supports_native_system_prompt(h):
        if raw_sys is None or (not preserve_empty_sys and not raw_sys):
            return None, _agent.sanitize_prompt(raw_prompt)
        return _agent.sanitize_prompt(raw_sys), _agent.sanitize_prompt(raw_prompt)
    combined = f"{raw_sys}\n\n{raw_prompt}" if raw_sys else raw_prompt
    return None, _agent.sanitize_prompt(combined)


def _unpack_batch_request(item: Any) -> BatchRequest:
    try:
        key, sys_prompt, prompt = item.key, item.system_prompt, item.prompt
    except AttributeError as exc:
        raise TypeError(f"invalid batch request item: {type(item).__name__}") from exc
    if not isinstance(key, str):
        raise TypeError(f"batch request key must be str, got {type(key).__name__}")
    if sys_prompt is not None and not isinstance(sys_prompt, str):
        raise TypeError(
            "batch request system_prompt must be str or None, "
            f"got {type(sys_prompt).__name__}"
        )
    if not isinstance(prompt, str):
        raise TypeError(
            f"batch request prompt must be str, got {type(prompt).__name__}"
        )
    launch = getattr(item, "launch", "")
    if not isinstance(launch, str):
        raise TypeError(
            f"batch request launch must be str, got {type(launch).__name__}"
        )
    return BatchRequest(key=key, system_prompt=sys_prompt, prompt=prompt, launch=launch)


def _unpack_requests(raw: Any) -> tuple[BatchRequest, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)):
        raise TypeError(f"requests() returned {type(raw).__name__}")
    return tuple(_unpack_batch_request(r) for r in raw)


def _run_one_request(
    b: Batch,
    tools: list[str],
    req: BatchRequest,
    chosen: dict[str, Any],
    lease: SlotLease,
    *,
    wait_ms: int,
) -> BatchResult:
    req_h = with_launch(b.helper, chosen)
    sys_text, prompt_text = _prepare_stateless_prompts(
        req_h,
        req.system_prompt,
        req.prompt,
        preserve_empty_sys=True,
    )
    try:
        rec, _ = b.timed_turn(
            lambda rh=req_h, pt=prompt_text, st=sys_text: (
                _agent.run_once(rh, b.mcp, b.cwd, tools, pt, system_prompt=st).record
            ),
            launch=chosen,
            slot_wait_ms=wait_ms,
            request_key=req.key,
            lease=lease,
        )
    except Exception as exc:
        b.log.exception("stateless request %r failed for %s", req.key, b.root.helper)
        rec = _ErrorRecord(
            status="error",
            error_kind="runner_error",
            error_message=str(exc),
        )
    return BatchResult(key=req.key, record=rec)


def _execute_wave(
    b: Batch,
    tools: list[str],
    reqs: tuple[BatchRequest, ...],
    *,
    parallelism: int,
    first_wave: bool,
    named_launches: Mapping[str, LaunchDistribution],
) -> tuple[tuple[BatchResult, ...], float]:
    launches = [sample_launch(named_launches.get(r.launch, b.dist)) for r in reqs]
    launch_keys = [_busy_launch_key(chosen) for chosen in launches]
    slots_dir, cap = b.root.state_root / "slots", _config.max_concurrency(b.conf)
    busy_launches: dict[tuple[str, str, str], str] = {}

    def _run(i: int, lease: SlotLease, *, wait_ms: int = 0) -> BatchResult:
        return _run_one_request(
            b,
            tools,
            reqs[i],
            launches[i],
            lease,
            wait_ms=wait_ms,
        )

    def _busy_for(i: int) -> str | None:
        key = launch_keys[i]
        return None if key is None else busy_launches.get(key)

    def _short_circuit_result(i: int, msg: str) -> BatchResult:
        return BatchResult(
            key=reqs[i].key,
            record=_ErrorRecord(
                status="error", error_kind="model_busy", error_message=msg
            ),
        )

    def _record_busy(i: int, result: BatchResult) -> None:
        key = launch_keys[i]
        if key is None:
            return
        rec = result.record
        if (
            getattr(rec, "status", None) == "ok"
            or getattr(rec, "error_kind", None) != "model_busy"
        ):
            return
        em = getattr(rec, "error_message", None)
        if isinstance(em, str) and em.startswith(_POOL_BUSY_PREFIX):
            busy_launches.setdefault(key, em)

    extras: list[SlotLease] = []
    try:
        for _ in range(min(parallelism, len(reqs)) - 1):
            if (ex := _slots.try_acquire_slot(slots_dir, cap)) is None:
                break
            extras.append(ex)
        if not extras:
            seq_out: list[BatchResult] = []
            for i in range(len(reqs)):
                if (busy := _busy_for(i)) is not None:
                    seq_out.append(_short_circuit_result(i, busy))
                    continue
                wait_ms = b.lease.wait_ms if (first_wave and i == 0) else 0
                res = _run(i, b.lease, wait_ms=wait_ms)
                _record_busy(i, res)
                seq_out.append(res)
            return tuple(seq_out), time.time()

        out: list[BatchResult | None] = [None] * len(reqs)
        pending, lock = deque(range(1, len(reqs))), threading.Lock()

        def _has_pending_locked() -> bool:
            while pending:
                idx = pending[0]
                if (busy := _busy_for(idx)) is not None:
                    pending.popleft()
                    out[idx] = _short_circuit_result(idx, busy)
                    continue
                return True
            return False

        def _claim() -> int | None:
            with lock:
                return pending.popleft() if _has_pending_locked() else None

        def _finish(i: int, res: BatchResult) -> None:
            with lock:
                out[i] = res
                _record_busy(i, res)

        def _worker(lease: SlotLease | None) -> None:
            try:
                while lease is not None and (i := _claim()) is not None:
                    try:
                        _finish(i, _run(i, lease))
                    finally:
                        lease.release()
                        lease = None
                    with lock:
                        has_more = _has_pending_locked()
                    if has_more:
                        lease = _slots.try_acquire_slot(slots_dir, cap)
            finally:
                if lease is not None:
                    lease.release()

        main_wait = b.lease.wait_ms if first_wave else 0
        with ThreadPoolExecutor(max_workers=len(extras)) as pool:
            futs = [pool.submit(_worker, lease) for lease in extras]
            with lock:
                if (busy0 := _busy_for(0)) is not None:
                    out[0] = _short_circuit_result(0, busy0)
            if busy0 is None:
                _finish(0, _run(0, b.lease, wait_ms=main_wait))
                main_wait = 0
            while (i := _claim()) is not None:
                _finish(i, _run(i, b.lease, wait_ms=main_wait))
                main_wait = 0
            for fut in futs:
                fut.result()
    finally:
        for lease in extras:
            lease.release()
    return tuple(r for r in out if r is not None), time.time()


def _run_batch_requests(
    b: Batch,
    cur: Cursor | None,
    item: _LoadedItem,
    req_fn: Callable[[Ctx], Sequence[Any]],
) -> bool:
    name, row, plugin, _ = item
    named_launches: Mapping[str, LaunchDistribution] = {}
    launch_error: str | None = None
    try:
        named_launches = parse_request_launches(b.helper.get("request_launches"))
    except (TypeError, ValueError) as exc:
        launch_error = f"invalid request_launches config: {exc}"
    tools, _ = b.tools_and_preamble([item])
    request_budgets = MappingProxyType(
        {
            "": _agent.resolve_prompt_budget(b.dist, b.helper, tools),
            **{
                launch_name: _agent.resolve_prompt_budget(launch_dist, b.helper, tools)
                for launch_name, launch_dist in named_launches.items()
            },
        }
    )
    ctx = _reply.make_ctx(
        b.events,
        cur,
        row,
        b.max_input_tokens,
        b.delivered_receipts(name),
        request_prompt_budgets=request_budgets,
        event_timestamps=b.event_timestamps,
    )
    posts: tuple[Any, ...] | None = None
    retry_reason: str | None = None
    reqs: tuple[BatchRequest, ...] = ()
    try:
        asked: Any = req_fn(ctx)
        ctrl = getattr(asked, "agentkit_helper_control", None)
        if ctrl == "send_posts":
            posts = tuple(asked.posts)
        elif ctrl == "retry_batch":
            raw_reason = getattr(asked, "reason", None)
            retry_reason = (
                raw_reason
                if isinstance(raw_reason, str) and raw_reason
                else f"plugin {name} requested retry"
            )
        else:
            reqs = _unpack_requests(asked)
    except Exception:
        b.log.exception("plugin %s requests failed", name)
        return b.retain(f"plugin {name} requests failed", clear_crashes=False)

    if retry_reason is not None:
        return b.retain(retry_reason, clear_crashes=True)

    if posts is not None:
        return b.finish_turn(
            [(name, row, plugin, "", "", ctx)],
            (),
            talk=None,
            ran_at=None,
            posts=posts,
        )
    if not reqs:
        b.handled_plugins.append(name)
        return b.finish_idle(talk=None)
    if launch_error is not None:
        return b.retain(launch_error, clear_crashes=False)

    max_rounds = _config.positive_int(
        b.helper, "max_rounds", _config.DEFAULT_MAX_ROUNDS
    )
    parallelism = _config.positive_int(
        b.helper, "request_parallelism", _config.DEFAULT_REQUEST_PARALLELISM
    )

    for round_index in range(1, max_rounds + 1):
        batch_results, done_at = _execute_wave(
            b,
            tools,
            reqs,
            parallelism=parallelism,
            first_wave=(round_index == 1),
            named_launches=named_launches,
        )
        any_ok = any(getattr(r.record, "status", None) == "ok" for r in batch_results)
        all_perm = all(
            getattr(r.record, "error_kind", None) in _PERMANENT_ERRORS
            for r in batch_results
        )
        if not any_ok and not all_perm:
            return b.retain(
                "all stateless batch requests failed transiently", clear_crashes=True
            )

        round_ctx = ctx._replace(final_round=(round_index == max_rounds))
        try:
            raw = plugin.handle(round_ctx, batch_results)
            ctrl = getattr(raw, "agentkit_helper_control", None)
            posts = tuple(raw) if ctrl is None else None
            reason = getattr(raw, "reason", None) if ctrl == "retry_batch" else None
        except Exception:
            b.log.exception("plugin %s handle failed", name)
            b.mark_failed(name)
            return b.retain(f"plugin {name} handle failed", clear_crashes=True)
        if posts is not None:
            return b.finish_turn(
                [(name, row, plugin, "", "", round_ctx)],
                batch_results,
                talk=None,
                ran_at=done_at,
                posts=posts,
            )
        if ctrl == "retry_batch":
            msg = (
                reason
                if isinstance(reason, str) and reason
                else f"plugin {name} requested retry"
            )
            return b.retain(msg, clear_crashes=True)
        if ctrl != "more_requests":
            b.log.warning("plugin %s returned unknown control %r", name, ctrl)
            return b.retain(
                f"unknown control {ctrl!r} from plugin {name}", clear_crashes=True
            )
        if round_index >= max_rounds:
            break
        try:
            next_reqs = _unpack_requests(getattr(raw, "requests", None))
        except Exception:
            b.log.exception("plugin %s more_requests invalid", name)
            return b.retain(f"plugin {name} more_requests invalid", clear_crashes=False)
        if not next_reqs:
            b.log.warning(
                "plugin %s returned empty more_requests on round %d", name, round_index
            )
            return b.retain(
                f"plugin {name} returned empty more_requests", clear_crashes=True
            )
        reqs = next_reqs

    b.log.warning(
        "max_rounds_exceeded (%d) for %s plugin %s", max_rounds, b.root.helper, name
    )
    return b.retain(f"max_rounds_exceeded for plugin {name}", clear_crashes=True)


def _run_single_stateless(
    b: Batch,
    cur: Cursor | None,
    loaded: list[_LoadedItem],
) -> bool:
    active = b.collect_active(cur, items=loaded)
    if not active:
        return b.finish_idle(talk=None)

    tools, pre = b.tools_and_preamble(loaded)
    chosen = sample_launch(b.dist)
    run_h = with_launch(b.helper, chosen)
    turn_prompt = _turn_prompt(active, len(loaded) > 1)
    sys_text, prompt_text = _prepare_stateless_prompts(
        run_h,
        pre,
        turn_prompt,
        preserve_empty_sys=False,
    )
    try:
        rec, done_at = b.timed_turn(
            lambda: (
                _agent.run_once(
                    run_h, b.mcp, b.cwd, tools, prompt_text, system_prompt=sys_text
                ).record
            ),
            launch=chosen,
        )
    except Exception as exc:
        b.log.exception("stateless turn failed for %s", b.root.helper)
        return b.retain(f"turn error: {exc}", clear_crashes=True)

    if rec.status != "ok":
        error_kind = getattr(rec, "error_kind", None)
        if error_kind in _PERMANENT_ERRORS:
            return b.settle(
                f"permanent error {error_kind!r}",
                talk=None,
                ran_at=done_at,
                clear_crashes=True,
                is_hopeless=True,
            )
        return b.retain(f"turn status {rec.status!r}", clear_crashes=True)

    return b.finish_turn(active, rec, talk=None, ran_at=done_at)


def run_stateless(b: Batch) -> bool:
    cur = b.cursor(b.transcript.read_from) if b.transcript else None
    loaded = b.plugins
    if len(b.bound) == 1 and len(loaded) == 1 and not b.handled_plugins:
        req_fn = getattr(loaded[0][2], "requests", None)
        if callable(req_fn):
            return _run_batch_requests(b, cur, loaded[0], req_fn)

    rebuilt: list[_LoadedItem] = []
    base = b.transcript.cursor() if b.transcript else None
    for n, r, plugin, pre_text in loaded:
        if not pre_text and callable(getattr(plugin, "requests", None)):
            try:
                pre_text = plugin.preamble(
                    _reply.make_ctx(
                        b.events,
                        base,
                        r,
                        b.max_input_tokens,
                        b.delivered_receipts(n),
                        event_timestamps=b.event_timestamps,
                    )
                )
            except Exception:
                if n not in b.handled_plugins:
                    b.mark_failed(n)
                b.log.exception("plugin %s preamble failed", n)
                continue
        rebuilt.append((n, r, plugin, pre_text))
    if not rebuilt:
        return b.finish_idle(talk=None, fail_reason="all plugins failed to load")
    return _run_single_stateless(b, cur, rebuilt)
