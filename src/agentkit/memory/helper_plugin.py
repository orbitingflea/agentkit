"""Two-wave stateless background selector plugin for `agentkit memory` v3 pools."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from agentkit.memory import AgentKitMemoryError, ConfigError, HostPaths, ValidationError
from agentkit.memory._config import load_host_paths
from agentkit.memory._delivery_state import (
    confirm_posts,
    load_delivery,
    open_delivery,
)
from agentkit.memory._hook_policy import is_organizer_env, is_organizer_payload
from agentkit.memory._selector_format import format_turn_context
from agentkit.memory._selector_parse import merge_channel_nominations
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
    extend_selector_snapshot,
    load_selector_snapshot,
)
from agentkit.memory._session_state import SessionDelivery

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


def _host_config_from_ctx(ctx: Any) -> Path | None:
    options = getattr(ctx, "options", None)
    raw_cfg = options.get("host_config") if isinstance(options, Mapping) else None
    if isinstance(raw_cfg, Path):
        return raw_cfg
    if isinstance(raw_cfg, str) and raw_cfg.strip():
        return Path(raw_cfg.strip())
    return None


def _host_paths_from_ctx(ctx: Any) -> HostPaths | None:
    try:
        return load_host_paths(_host_config_from_ctx(ctx))
    except (ConfigError, OSError):
        return None


def _max_input_tokens_from_ctx(ctx: Any) -> int | None:
    val = getattr(ctx, "max_input_tokens", None)
    return val if is_int(val) and val > 0 else None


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
    """Skip a turn of a stateful or shared helper, which cannot run the two waves."""
    logging.getLogger(__name__).error(
        "agentkit.memory.helper_plugin delivers no memory: "
        "it needs its own helper with stateless = true"
    )


def requests(ctx: Any) -> Sequence[Any]:
    """Confirm delivered receipts and build paginated Wave 0 (`root` + `global`) requests.

    A batch that has a saved plan, or that needs no model, only sends the unsent posts.
    """
    resolved = _session_from_ctx(ctx)
    if resolved is None:
        return ()
    host_paths, events, last_ev, session_id = resolved
    cursor = getattr(ctx, "cursor", None)
    batch_token, _ = batch_fingerprint(session_id, events, cursor)

    _confirm_ctx_receipts(ctx, host_paths.state_dir, session_id)
    delivery = load_delivery(host_paths.state_dir, session_id)
    unsent = (
        _SendPosts(_pending_posts(host_paths.state_dir, session_id, delivery))
        if delivery is not None and delivery.posts
        else ()
    )
    if delivery is not None and delivery.batch == batch_token:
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

    turn_ctx = format_turn_context(cwd, repo, prompts_text, delta_text)
    specs = build_wave0_specs(
        snapshot, turn_ctx, max_input_tokens=_max_input_tokens_from_ctx(ctx)
    )
    if not specs:
        return unsent

    cache_key = (str(host_paths.state_dir), session_id, batch_token)
    cache_put(
        cache_key,
        SelectorRunState(
            snapshot=snapshot,
            cwd=cwd,
            repo=repo,
            turn_context=turn_ctx,
            wave_index=0,
            page_item_ids={s.key: s.item_ids for s in specs},
        ),
    )
    return tuple(_BatchRequest(s.key, s.system_prompt, s.user_prompt) for s in specs)


def handle(ctx: Any, results: Sequence[Any]) -> Any:
    """Handle Wave 0/1 replies, returning `_MoreRequests`, `_RetryBatch`, or `Posts`."""
    resolved = _session_from_ctx(ctx)
    if resolved is None:
        return ()
    host_paths, events, last_ev, session_id = resolved
    cursor = getattr(ctx, "cursor", None)
    batch_token, turn_digest = batch_fingerprint(session_id, events, cursor)
    cache_key = (str(host_paths.state_dir), session_id, batch_token)

    if not results:
        cache_pop(cache_key)
        return ()

    run = cache_get(cache_key)
    if run is None:
        cwd = str(last_ev.get("cwd") or "").strip()
        return _retry_partial(
            host_paths.state_dir,
            make_common_log(
                session_id,
                last_ev,
                cwd=cwd,
                repo=resolve_repo_name(cwd),
                wave=int(results[0].key.startswith("channel:")),
            ),
            ["wave0_state_lost"],
        )

    common_log = make_common_log(
        session_id, last_ev, cwd=run.cwd, repo=run.repo, wave=run.wave_index
    )
    parsed = parse_wave_batch(results, run.page_item_ids, common_log)
    for err_row in parsed.error_rows:
        safe_log_selector(host_paths.state_dir, err_row)

    if parsed.failed_keys:
        if not parsed.all_permanent:
            return _retry_partial(
                host_paths.state_dir, common_log, parsed.failed_keys, cache_key
            )
        _log_partial_scan(host_paths.state_dir, common_log, parsed.failed_keys)
        if not parsed.ok_rows and not run.ok_rows:
            cache_pop(cache_key)
            return ()

    run.picks.extend(parsed.picks)
    run.ok_rows.extend(parsed.ok_rows)

    if run.wave_index == 0 and parsed.saw_root and not ctx.final_round:
        valid_matched = {
            slug
            for slug, ch in run.snapshot.routing.channels.items()
            if ch.scan == "matched" and ch.all_members
        }
        nominated = merge_channel_nominations(parsed.root_nominations, valid_matched)
        if nominated:
            try:
                extended = extend_selector_snapshot(
                    run.snapshot,
                    host_paths.layout,
                    state_dir=host_paths.state_dir,
                    channel_slugs=nominated,
                )
            except (ValidationError, OSError):
                return _retry_partial(
                    host_paths.state_dir,
                    common_log,
                    ["wave1_snapshot_error"],
                    cache_key,
                )
            wave1_specs = build_wave1_specs(
                extended,
                nominated,
                run.turn_context,
                max_input_tokens=_max_input_tokens_from_ctx(ctx),
            )
            if wave1_specs:
                run.snapshot = extended
                run.matched_channels = nominated
                run.wave_index = 1
                run.page_item_ids = {s.key: s.item_ids for s in wave1_specs}
                cache_put(cache_key, run)
                return _MoreRequests(
                    requests=tuple(
                        _BatchRequest(s.key, s.system_prompt, s.user_prompt)
                        for s in wave1_specs
                    )
                )

    cache_pop(cache_key)
    try:
        delivery = plan_batch(
            run,
            host_paths=host_paths,
            session_id=session_id,
            batch_token=batch_token,
            turn_digest=turn_digest,
            common_log=common_log,
            host_config=_host_config_from_ctx(ctx),
        )
        open_delivery(
            host_paths.state_dir,
            session_id,
            delivery,
            target=target_from_ctx(events, cursor),
        )
    except (AgentKitMemoryError, OSError) as exc:
        return _RetryBatch(reason=f"cannot save the delivery plan: {exc}")
    for row in run.ok_rows:
        if run.matched_channels:
            row = {**row, "matched_channels": list(run.matched_channels)}
        safe_log_selector(host_paths.state_dir, row)
    return _pending_posts(host_paths.state_dir, session_id, delivery)


PLUGIN = _Plugin(_empty_preamble, _skip_shared_turn, handle, (), requests)
