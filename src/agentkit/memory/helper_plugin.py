"""Two-wave stateless background selector plugin for `agentkit memory` v3 pools."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from agentkit.memory import AgentKitMemoryError, ConfigError, HostPaths, ValidationError
from agentkit.memory._config import load_host_paths
from agentkit.memory._delivery_state import (
    commit_delivery,
    reconcile_delivered_receipts,
)
from agentkit.memory._hook_policy import is_organizer_env, is_organizer_payload
from agentkit.memory._selector_format import (
    format_catalog_system,
    format_turn_context,
    format_turn_prompt,
)
from agentkit.memory._selector_parse import merge_channel_nominations
from agentkit.memory._selector_runtime import (
    SelectorRunState,
    batch_fingerprint,
    build_wave0_specs,
    build_wave1_specs,
    cache_get,
    cache_pop,
    cache_put,
    chunk_tokens,
    extract_turn_text,
    finalize_delivery,
    is_int,
    load_catalog_entries,
    make_common_log,
    make_fallback_turn_context,
    parse_wave_batch,
    safe_log_selector,
    target_from_ctx,
)
from agentkit.memory._selector_snapshot import (
    extend_selector_snapshot,
    load_selector_snapshot,
)

__all__ = ["PLUGIN", "handle", "preamble", "prompt", "requests"]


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


def _reconcile_ctx_receipts(
    ctx: Any, state_dir: Path, session_id: str, batch_token: str
) -> bool:
    raw = getattr(ctx, "delivered_receipts", ()) or ()
    receipts = tuple(r for r in raw if isinstance(r, str) and r)
    if not receipts:
        return False
    try:
        reconcile_delivered_receipts(state_dir, session_id, receipts)
    except (AgentKitMemoryError, OSError):
        pass
    return batch_token in receipts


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


def _is_batch_sequence(obj: Any) -> bool:
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes, bytearray))
        and not hasattr(obj, "status")
    )


def _unpack_batch_result(item: Any) -> tuple[str, Any]:
    if hasattr(item, "key") and hasattr(item, "record"):
        return str(item.key), item.record
    if (
        isinstance(item, Sequence)
        and not isinstance(item, (str, bytes, bytearray))
        and len(item) == 2
    ):
        return str(item[0]), item[1]
    raise TypeError(f"invalid batch result item: {type(item).__name__}")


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


def preamble(ctx: Any) -> str:
    """Return session-independent selector instructions and sorted catalog (single-turn fallback)."""
    host_paths = _host_paths_from_ctx(ctx)
    if host_paths is None:
        return ""
    entries = load_catalog_entries(host_paths)
    return format_catalog_system(entries) if entries else ""


def prompt(ctx: Any) -> str | None:
    """Build per-turn workspace, prompt, and delta input without `already_injected`."""
    resolved = _session_from_ctx(ctx)
    if resolved is None:
        return None
    host_paths, events, last_ev, _ = resolved
    if not load_catalog_entries(host_paths):
        return None
    turn = extract_turn_text(events, getattr(ctx, "cursor", None), last_ev)
    return format_turn_prompt(*turn) if turn is not None else None


def requests(ctx: Any) -> tuple[_BatchRequest, ...]:
    """Reconcile delivered receipts and build paginated Wave 0 (`root` + `global`) requests."""
    resolved = _session_from_ctx(ctx)
    if resolved is None:
        return ()
    host_paths, events, last_ev, session_id = resolved
    cursor = getattr(ctx, "cursor", None)
    batch_token, _ = batch_fingerprint(session_id, events, cursor)

    if _reconcile_ctx_receipts(ctx, host_paths.state_dir, session_id, batch_token):
        return ()

    turn = extract_turn_text(events, cursor, last_ev)
    if turn is None or not host_paths.layout.is_configured:
        return ()
    cwd, repo, prompts_text, delta_text = turn
    try:
        snapshot = load_selector_snapshot(
            host_paths.layout,
            state_dir=host_paths.state_dir,
            include_wave0=True,
        )
    except (ValidationError, OSError):
        return ()

    turn_ctx = format_turn_context(cwd, repo, prompts_text, delta_text)
    specs = build_wave0_specs(
        snapshot, turn_ctx, max_input_tokens=_max_input_tokens_from_ctx(ctx)
    )
    if not specs:
        return ()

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


def handle(ctx: Any, record: Any) -> Any:
    """Handle Wave 0/1 selector replies, returning `_MoreRequests`, `_RetryBatch`, or `Posts`."""
    resolved = _session_from_ctx(ctx)
    if resolved is None:
        return ()
    host_paths, events, last_ev, session_id = resolved
    host_config = _host_config_from_ctx(ctx)
    cursor = getattr(ctx, "cursor", None)
    batch_token, turn_digest = batch_fingerprint(session_id, events, cursor)
    cache_key = (str(host_paths.state_dir), session_id, batch_token)

    if _reconcile_ctx_receipts(ctx, host_paths.state_dir, session_id, batch_token):
        cache_pop(cache_key)
        return ()

    is_batch = _is_batch_sequence(record)
    batch_items: list[tuple[str | None, Any]] = (
        [_unpack_batch_result(item) for item in record]
        if is_batch
        else [(None, record)]
    )
    if not batch_items:
        cache_pop(cache_key)
        return ()

    run = cache_get(cache_key)
    if run is None:
        if is_batch and all(
            isinstance(k, str) and k.startswith("channel:") for k, _ in batch_items
        ):
            cwd, repo, _ = make_fallback_turn_context(events, cursor, last_ev)
            return _retry_partial(
                host_paths.state_dir,
                make_common_log(session_id, last_ev, cwd=cwd, repo=repo, wave=1),
                ["wave0_state_lost"],
            )
        if not host_paths.layout.is_configured:
            return ()
        try:
            snap = load_selector_snapshot(
                host_paths.layout,
                state_dir=host_paths.state_dir,
                include_all=True,
            )
        except (ValidationError, OSError):
            return ()
        cwd, repo, t_ctx = make_fallback_turn_context(events, cursor, last_ev)
        run = SelectorRunState(snapshot=snap, cwd=cwd, repo=repo, turn_context=t_ctx)

    common_log = make_common_log(
        session_id, last_ev, cwd=run.cwd, repo=run.repo, wave=run.wave_index
    )
    parsed = parse_wave_batch(
        batch_items,
        run.snapshot,
        common_log,
        allowed_ids_by_key=run.page_item_ids or None,
    )
    for err_row in parsed.error_rows:
        safe_log_selector(host_paths.state_dir, err_row)

    if parsed.failed_keys:
        if not is_batch:
            cache_pop(cache_key)
            return ()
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

    is_final = (
        bool(ctx.final_round)
        if hasattr(ctx, "final_round")
        else (run.wave_index > 0 or not parsed.saw_root)
    )
    if run.wave_index == 0 and parsed.saw_root and not is_final:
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
    plan, final_rows = finalize_delivery(
        run,
        host_paths=host_paths,
        session_id=session_id,
        batch_token=batch_token,
        turn_digest=turn_digest,
        session_target=target_from_ctx(events, cursor),
        host_config=host_config,
    )
    if not plan.chunks:
        return ()

    tokens = chunk_tokens(batch_token, len(plan.chunks))
    committed_ids: set[str] = set()
    last_idx = len(plan.chunks) - 1

    def _on_chunk_delivered(
        tok: str, fallback_ids: tuple[str, ...], emit_logs: bool
    ) -> None:
        recorded = set(fallback_ids)
        try:
            committed = commit_delivery(host_paths.state_dir, session_id, tok)
            if committed:
                recorded = set(committed)
        except (AgentKitMemoryError, OSError):
            pass
        committed_ids.update(recorded)
        if emit_logs:
            for row in final_rows:
                logged_new = [i for i in row["newly_injected"] if i in committed_ids]
                safe_log_selector(
                    host_paths.state_dir, {**row, "newly_injected": logged_new}
                )

    return tuple(
        _Post(
            text=chunk.text,
            key=tok,
            on_delivered=partial(
                _on_chunk_delivered,
                tok,
                tuple(m.id for m in chunk.delivered_items),
                idx == last_idx,
            ),
        )
        for idx, (tok, chunk) in enumerate(zip(tokens, plan.chunks, strict=True))
    )


PLUGIN = _Plugin(preamble, prompt, handle, (), requests)
