"""Stateless background selector plugin for `agentkit memory` v3 pools.

Wave 0 scans the buffer and the `always` channels, Wave 1 the channels that Wave 0 names, and
the last wave grades all candidates in one call. No wave sees an item that the session already has.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from agentkit.memory import AgentKitMemoryError, ConfigError, HostPaths, ValidationError
from agentkit.memory._config import load_host_paths
from agentkit.memory._delivery import MIN_DELIVERY_GRADE
from agentkit.memory._delivery_state import (
    confirm_posts,
    load_delivery,
    session_undelivered,
    state_with_unsent,
)
from agentkit.memory._hook_policy import is_organizer_env, is_organizer_payload
from agentkit.memory._selector_check import (
    CHECK_KEY,
    build_check_specs,
    format_session,
    read_rules,
)
from agentkit.memory._selector_format import (
    PageSpec,
    format_turn_context,
    merge_session_requests,
)
from agentkit.memory._selector_parse import (
    MAX_MATCHED_CHANNELS,
    RANKED_CHANNELS,
    merge_channel_nominations,
)
from agentkit.memory._selector_progress import (
    clear_progress,
    load_progress,
    persist_progress_if_dirty,
    record_progress_pages,
    replay_specs,
    set_active_specs,
)
from agentkit.memory._selector_runtime import (
    SelectorRunState,
    batch_fingerprint,
    build_wave0_specs,
    build_wave1_specs,
    cache_get,
    cache_pop,
    cache_put,
    extract_turn_text,
    is_int,
    make_common_log,
    parse_wave_batch,
    plan_batch,
    resolve_repo_name,
    safe_log_selector,
    target_from_ctx,
)
from agentkit.memory._selector_snapshot import (
    SelectorSnapshot,
    extend_selector_snapshot,
    load_selector_snapshot,
)
from agentkit.memory._session_state import SessionDelivery, _SessionState

__all__ = ["PLUGIN", "handle", "requests"]


class _Post(NamedTuple):
    text: str
    key: str = ""
    cooldown_s: float = 0.0
    wake_after_s: float | None = None
    on_delivered: Callable[[], None] | None = None


class _BatchRequest(NamedTuple):
    key: str
    system_prompt: str | None
    prompt: str
    launch: str = ""


class _MoreRequests(NamedTuple):
    requests: tuple[_BatchRequest, ...]
    agentkit_helper_control: str = "more_requests"


class _SendPosts(NamedTuple):
    posts: tuple[_Post, ...]
    agentkit_helper_control: str = "send_posts"


class _RetryBatch(NamedTuple):
    reason: str
    agentkit_helper_control: str = "retry_batch"


class _Plugin(NamedTuple):
    preamble: Callable[[Any], str]
    prompt: Callable[[Any], str | None]
    handle: Callable[[Any, Any], Any]
    mcp_tools: tuple[str, ...] = ()
    requests: Callable[[Any], Sequence[Any]] | None = None


def _options_from_ctx(ctx: Any) -> Mapping[str, Any]:
    options = getattr(ctx, "options", None)
    return options if isinstance(options, Mapping) else {}


def _int_option(ctx: Any, name: str, default: int, allowed: range) -> int:
    """Return the option `name`, or `default` if it is not an integer in `allowed`."""
    value = _options_from_ctx(ctx).get(name, default)
    if is_int(value) and value in allowed:
        return value
    logging.getLogger(__name__).warning(
        "%s must be an integer from %d to %d, not %r; using %d",
        name,
        allowed[0],
        allowed[-1],
        value,
        default,
    )
    return default


def _batch_request(spec: PageSpec) -> _BatchRequest:
    launch = CHECK_KEY if spec.key.startswith(CHECK_KEY) else ""
    return _BatchRequest(spec.key, spec.system_prompt, spec.user_prompt, launch)


def _host_config_from_ctx(ctx: Any) -> Path | None:
    raw_cfg = _options_from_ctx(ctx).get("host_config")
    if isinstance(raw_cfg, str) and raw_cfg.strip():
        return Path(raw_cfg.strip())
    return None


def _host_paths_from_ctx(ctx: Any) -> HostPaths | None:
    try:
        return load_host_paths(_host_config_from_ctx(ctx))
    except (ConfigError, OSError):
        return None


def _budget_from_ctx(ctx: Any, launch: str = "") -> tuple[int | None, int | None]:
    budgets = getattr(ctx, "request_prompt_budgets", None)
    if isinstance(budgets, Mapping) and (launch in budgets or "" in budgets):
        entry = budgets[launch] if launch in budgets else budgets[""]
        prompt_budget = getattr(entry, "with_system_prompt", None)
        if is_int(prompt_budget) and prompt_budget >= 0:
            return None, prompt_budget
        return None, None
    val = getattr(ctx, "max_input_tokens", None)
    return (val if is_int(val) and val > 0 else None), None


def _confirm_ctx_receipts(ctx: Any, state_dir: Path, session_id: str) -> None:
    raw = getattr(ctx, "delivered_receipts", ()) or ()
    receipts = frozenset(r for r in raw if isinstance(r, str) and r)
    if receipts:
        with contextlib.suppress(AgentKitMemoryError, OSError):
            confirm_posts(state_dir, session_id, receipts)


def _pending_posts(
    state_dir: Path, session_id: str, delivery: SessionDelivery
) -> tuple[_Post, ...]:
    def _on_delivered(key: str) -> None:
        with contextlib.suppress(AgentKitMemoryError, OSError):
            confirm_posts(state_dir, session_id, (key,))

    return tuple(
        _Post(post.text, post.key, on_delivered=partial(_on_delivered, post.key))
        for post in delivery.posts
    )


def _log_partial_scan(
    state_dir: Path,
    common_log: Mapping[str, Any],
    failed_keys: Sequence[str],
) -> None:
    safe_log_selector(
        state_dir,
        {**common_log, "status": "partial_scan", "failed_keys": list(failed_keys)},
    )


def _retry_partial(
    state_dir: Path,
    common_log: Mapping[str, Any],
    failed_keys: Sequence[str],
    cache_key: tuple[str, str, str] | None = None,
) -> _RetryBatch:
    if cache_key is not None:
        cache_pop(cache_key)
    _log_partial_scan(state_dir, common_log, failed_keys)
    return _RetryBatch(reason=f"partial_scan: {', '.join(failed_keys)}")


def _session_from_ctx(
    ctx: Any,
) -> tuple[HostPaths, Sequence[Any], Mapping[str, Any], str] | None:
    if is_organizer_env():
        return None
    host_paths = _host_paths_from_ctx(ctx)
    if host_paths is None:
        return None
    events = getattr(ctx, "events", ()) or ()
    if not events or any(
        isinstance(ev, Mapping) and is_organizer_payload(ev) for ev in events
    ):
        return None
    last_ev = events[-1]
    if not isinstance(last_ev, Mapping):
        return None
    session_id = last_ev.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        return None
    return host_paths, events, last_ev, session_id


def _empty_preamble(_ctx: Any) -> str:
    return ""


def _skip_shared_turn(_ctx: Any) -> None:
    """Skip a turn of a stateful or shared helper, which cannot run several waves."""
    logging.getLogger(__name__).error(
        "agentkit.memory.helper_plugin delivers no memory: "
        "it needs its own helper with stateless = true"
    )


def _next_pending_wave(
    run: SelectorRunState,
    ctx: Any,
    host_paths: HostPaths,
    session_id: str,
) -> list[PageSpec]:
    while run.wave_stage != "check":
        if run.wave_stage == "wave0":
            nominations = tuple(
                noms
                for key in run.wave0_keys
                if (noms := run.root_nominations_by_key.get(key))
            )
            run.wave0_keys = ()
            run.root_nominations_by_key.clear()
            max_in, prompt_budget = _budget_from_ctx(ctx)
            specs = _next_scan(
                run,
                nominations,
                host_paths,
                session_id,
                max_in,
                prompt_budget,
                _int_option(
                    ctx,
                    "max_channels",
                    MAX_MATCHED_CHANNELS,
                    range(1, RANKED_CHANNELS + 1),
                ),
            )
            if specs:
                run.wave_stage = "wave1"
                run.wave_index += 1
                pending = replay_specs(run, specs)
                if pending:
                    set_active_specs(run, pending)
                    return pending
                continue
        specs = _check_specs(run, ctx, host_paths, session_id)
        run.wave_stage = "check"
        if not specs:
            return []
        run.wave_index += 1
        pending = replay_specs(run, specs)
        if pending:
            set_active_specs(run, pending)
            return pending
    return []


def _finish_from_requests(
    run: SelectorRunState,
    ctx: Any,
    host_paths: HostPaths,
    session_id: str,
    batch_token: str,
) -> Any:
    saved = _save_plan(run, ctx, host_paths, session_id, batch_token)
    if isinstance(saved, _RetryBatch) or not saved:
        return saved
    return _SendPosts(saved)


def requests(ctx: Any) -> Sequence[Any]:
    """Confirm delivered receipts and build paginated Wave 0 (`root` + `global`) requests.

    A batch that has a saved plan, or that needs no model, only sends the unsent posts.
    """
    resolved = _session_from_ctx(ctx)
    if resolved is None:
        return ()
    host_paths, events, last_ev, session_id = resolved
    cursor = getattr(ctx, "cursor", None)
    batch_token = batch_fingerprint(session_id, events, cursor)

    _confirm_ctx_receipts(ctx, host_paths.state_dir, session_id)
    delivery = load_delivery(host_paths.state_dir, session_id)
    unsent = (
        _SendPosts(_pending_posts(host_paths.state_dir, session_id, delivery))
        if delivery is not None and delivery.posts
        else ()
    )
    if delivery is not None and delivery.batch == batch_token:
        clear_progress(host_paths.state_dir, session_id)
        return unsent

    turn = extract_turn_text(events, cursor, last_ev)
    if turn is None or not host_paths.layout.is_configured:
        return unsent
    cwd, repo, prompts_text, delta_text = turn
    try:
        snapshot = load_selector_snapshot(
            host_paths.layout, state_dir=host_paths.state_dir
        )
    except (ValidationError, OSError):
        return unsent

    asked = merge_session_requests(
        getattr(cursor, "requests", ()),
        events,
        transcript_timestamps=getattr(cursor, "request_timestamps", ()),
        event_timestamps=getattr(ctx, "event_timestamps", ()),
    )
    turn_ctx = format_turn_context(cwd, repo, prompts_text, delta_text)
    max_in, prompt_budget = _budget_from_ctx(ctx)
    state = state_with_unsent(host_paths.state_dir, session_id)
    specs = build_wave0_specs(
        snapshot,
        turn_ctx,
        scan_ids=_scan_ids(snapshot, host_paths, session_id, state=state),
        max_input_tokens=max_in,
        prompt_budget=prompt_budget,
    )
    progress = load_progress(host_paths.state_dir, session_id, batch_token)
    run = SelectorRunState(
        snapshot=snapshot,
        cwd=cwd,
        repo=repo,
        turn_context=turn_ctx,
        task=state.task.extended(asked, delta_text),
        wave0_keys=tuple(s.key for s in specs),
        progress_entries=progress,
    )
    if not specs:
        return _finish_from_requests(run, ctx, host_paths, session_id, batch_token)
    pending = replay_specs(run, specs)
    if pending:
        set_active_specs(run, pending)
    else:
        try:
            pending = _next_pending_wave(run, ctx, host_paths, session_id)
        except (AgentKitMemoryError, OSError):
            return _retry_partial(
                host_paths.state_dir,
                make_common_log(
                    session_id,
                    last_ev,
                    cwd=run.cwd,
                    repo=run.repo,
                    wave=run.wave_index,
                ),
                ["snapshot_error"],
            )
    if not pending:
        return _finish_from_requests(run, ctx, host_paths, session_id, batch_token)
    cache_put((str(host_paths.state_dir), session_id, batch_token), run)
    return tuple(map(_batch_request, pending))


def _scan_ids(
    snapshot: SelectorSnapshot,
    host_paths: HostPaths,
    session_id: str,
    *,
    state: _SessionState | None = None,
) -> frozenset[str]:
    return frozenset(
        session_undelivered(
            tuple(snapshot.items),
            snapshot,
            state_dir=host_paths.state_dir,
            session_id=session_id,
            state=state,
        )
    )


def _next_scan(
    run: SelectorRunState,
    nominations: Sequence[Sequence[str]],
    host_paths: HostPaths,
    session_id: str,
    max_input_tokens: int | None,
    prompt_budget: int | None,
    max_channels: int,
) -> list[PageSpec]:
    """Load the channels that Wave 0 named into `run` and build their Wave 1 requests."""
    valid_matched = {
        slug
        for slug, ch in run.snapshot.routing.channels.items()
        if ch.scan == "matched" and ch.all_members
    }
    ranked = merge_channel_nominations(nominations, valid_matched, limit=None)
    if not ranked:
        return []
    run.snapshot = extend_selector_snapshot(
        run.snapshot,
        host_paths.layout,
        state_dir=host_paths.state_dir,
        channel_slugs=ranked,
    )
    scan_ids = _scan_ids(run.snapshot, host_paths, session_id)
    nominated = tuple(
        slug
        for slug in ranked
        if (ch := run.snapshot.routing.channels.get(slug)) is not None
        and ch.scan == "matched"
        and any(mid in scan_ids for mid in ch.all_members)
    )[:max_channels]
    if not nominated:
        run.matched_channels = ()
        return []
    run.matched_channels = nominated
    return build_wave1_specs(
        run.snapshot,
        nominated,
        run.turn_context,
        scan_ids=scan_ids,
        max_input_tokens=max_input_tokens,
        prompt_budget=prompt_budget,
    )


def _check_specs(
    run: SelectorRunState, ctx: Any, host_paths: HostPaths, session_id: str
) -> list[PageSpec]:
    header = format_turn_context(run.cwd, run.repo, "", "")
    max_in, prompt_budget = _budget_from_ctx(ctx, CHECK_KEY)
    return build_check_specs(
        run.candidates,
        run.snapshot,
        state_dir=host_paths.state_dir,
        session_id=session_id,
        session=format_session(header, run.task),
        rules=read_rules(_options_from_ctx(ctx), run.cwd),
        max_input_tokens=max_in,
        prompt_budget=prompt_budget,
    )


def _save_plan(
    run: SelectorRunState,
    ctx: Any,
    host_paths: HostPaths,
    session_id: str,
    batch_token: str,
) -> tuple[_Post, ...] | _RetryBatch:
    """Complete `run`: save its delivery plan, advance the round, and return the unsent posts."""
    events = ctx.events
    try:
        delivery = plan_batch(
            run,
            host_paths=host_paths,
            session_id=session_id,
            batch_token=batch_token,
            min_grade=_int_option(ctx, "min_grade", MIN_DELIVERY_GRADE, range(11)),
            common_log=make_common_log(
                session_id, events[-1], cwd=run.cwd, repo=run.repo, wave=run.wave_index
            ),
            host_config=_host_config_from_ctx(ctx),
            target=target_from_ctx(events, getattr(ctx, "cursor", None)),
        )
    except (AgentKitMemoryError, OSError) as exc:
        return _RetryBatch(reason=f"cannot save the delivery plan: {exc}")
    clear_progress(host_paths.state_dir, session_id)
    for row in run.ok_rows:
        if run.matched_channels:
            row = {**row, "matched_channels": list(run.matched_channels)}
        safe_log_selector(host_paths.state_dir, row)
    return _pending_posts(host_paths.state_dir, session_id, delivery)


def handle(ctx: Any, results: Sequence[Any]) -> Any:
    """Handle the replies of one wave, returning `_MoreRequests`, `_RetryBatch`, or posts."""
    resolved = _session_from_ctx(ctx)
    if resolved is None:
        return ()
    host_paths, events, last_ev, session_id = resolved
    cursor = getattr(ctx, "cursor", None)
    batch_token = batch_fingerprint(session_id, events, cursor)
    cache_key = (str(host_paths.state_dir), session_id, batch_token)

    if not results:
        cache_pop(cache_key)
        clear_progress(host_paths.state_dir, session_id)
        return ()

    run = cache_get(cache_key)
    if run is None:
        cwd = str(last_ev.get("cwd") or "").strip()
        return _retry_partial(
            host_paths.state_dir,
            make_common_log(
                session_id, last_ev, cwd=cwd, repo=resolve_repo_name(cwd), wave=0
            ),
            ["wave0_state_lost"],
        )

    common_log = make_common_log(
        session_id, last_ev, cwd=run.cwd, repo=run.repo, wave=run.wave_index
    )
    parsed = parse_wave_batch(
        results,
        run.page_item_ids,
        common_log,
        page_channel_slugs=run.page_channel_slugs,
    )
    for err_row in parsed.error_rows:
        safe_log_selector(host_paths.state_dir, err_row)
    record_progress_pages(run, parsed.parsed_pages)

    if parsed.failed_keys:
        if not parsed.all_permanent:
            persist_progress_if_dirty(
                run, host_paths.state_dir, session_id, batch_token
            )
            return _retry_partial(
                host_paths.state_dir, common_log, parsed.failed_keys, cache_key
            )
        _log_partial_scan(host_paths.state_dir, common_log, parsed.failed_keys)
        if not parsed.ok_rows and not run.ok_rows:
            cache_pop(cache_key)
            clear_progress(host_paths.state_dir, session_id)
            return ()

    for page in parsed.parsed_pages:
        if page.root_nominations:
            run.root_nominations_by_key[page.key] = page.root_nominations
    run.candidates.extend(parsed.candidates)
    run.picks.extend(parsed.picks)
    run.ok_rows.extend(parsed.ok_rows)

    if run.wave_stage != "check":
        try:
            pending = _next_pending_wave(run, ctx, host_paths, session_id)
        except (AgentKitMemoryError, OSError):
            persist_progress_if_dirty(
                run, host_paths.state_dir, session_id, batch_token
            )
            return _retry_partial(
                host_paths.state_dir, common_log, ["snapshot_error"], cache_key
            )
        if pending and ctx.final_round:
            cache_pop(cache_key)
            clear_progress(host_paths.state_dir, session_id)
            logging.getLogger(__name__).error(
                "agentkit.memory.helper_plugin delivers no memory: "
                "its helper needs max_rounds = 3"
            )
            return ()
        if pending:
            persist_progress_if_dirty(
                run, host_paths.state_dir, session_id, batch_token
            )
            cache_put(cache_key, run)
            return _MoreRequests(tuple(map(_batch_request, pending)))

    cache_pop(cache_key)
    saved = _save_plan(run, ctx, host_paths, session_id, batch_token)
    if isinstance(saved, _RetryBatch):
        persist_progress_if_dirty(run, host_paths.state_dir, session_id, batch_token)
    return saved


PLUGIN = _Plugin(_empty_preamble, _skip_shared_turn, handle, (), requests)
