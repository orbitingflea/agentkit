"""Wave 0/1 request construction, batch parsing, run-state cache, and telemetry for the selector."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

from agentkit.agent import (
    FileSessionTarget,
    SessionTarget,
    resolve_hook_session_target,
)
from agentkit.memory import (
    AgentKitMemoryError,
    CatalogEntry,
    HostPaths,
    ValidationError,
)
from agentkit.memory._delivery import CandidatePick, DeliveryPlan, plan_delivery
from agentkit.memory._hook_policy import git_worktree_main_root, safe_realpath
from agentkit.memory._ids import item_sort_key
from agentkit.memory._overflow import (
    advance_selector_round,
    record_pending_delivery,
    save_overflow_batch,
)
from agentkit.memory._routing import channel_sort_key
from agentkit.memory._selector_format import (
    PageSpec,
    collect_prompts,
    format_catalog_line,
    format_turn_context,
    paginate_channel_requests,
    paginate_root_requests,
)
from agentkit.memory._selector_parse import parse_channel_reply, parse_root_reply
from agentkit.memory._selector_snapshot import (
    SelectorSnapshot,
    SnapshotItem,
    extend_selector_snapshot,
)
from agentkit.memory._session import list_catalog
from agentkit.memory._session_state import (
    _SELECTOR_LOG_FILENAME,
    _append_jsonl,
    _load_session_state,
    _session_path,
    _SessionState,
    active_deferred_entries,
)

_MAX_ERROR_CHARS = 500
_MAX_RUN_CACHE = 32
_PERMANENT_ERRORS = frozenset({"input_too_large"})


@dataclass(slots=True)
class SelectorRunState:
    """In-process pinned state carried between Wave 0 and Wave 1 of one selector run."""

    snapshot: SelectorSnapshot
    cwd: str
    repo: str
    turn_context: str
    wave_index: int = 0
    picks: list[CandidatePick] = field(default_factory=list)
    ok_rows: list[dict[str, Any]] = field(default_factory=list)
    matched_channels: tuple[str, ...] = ()
    page_item_ids: dict[str, frozenset[str]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class WaveParseResult:
    """Parsed outcome of one wave of selector responses."""

    error_rows: tuple[dict[str, Any], ...]
    failed_keys: tuple[str, ...]
    all_permanent: bool
    saw_root: bool
    root_nominations: tuple[tuple[tuple[str, int], ...], ...]
    picks: tuple[CandidatePick, ...]
    ok_rows: tuple[dict[str, Any], ...]


_RUN_CACHE_LOCK = threading.Lock()
_RUN_CACHE: dict[tuple[str, str, str], SelectorRunState] = {}


def cache_put(key: tuple[str, str, str], state: SelectorRunState) -> None:
    with _RUN_CACHE_LOCK:
        _RUN_CACHE.pop(key, None)
        _RUN_CACHE[key] = state
        while len(_RUN_CACHE) > _MAX_RUN_CACHE:
            del _RUN_CACHE[next(iter(_RUN_CACHE))]


def cache_get(key: tuple[str, str, str]) -> SelectorRunState | None:
    with _RUN_CACHE_LOCK:
        return _RUN_CACHE.get(key)


def cache_pop(key: tuple[str, str, str]) -> SelectorRunState | None:
    with _RUN_CACHE_LOCK:
        return _RUN_CACHE.pop(key, None)


def is_int(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def resolve_repo_name(raw_cwd: object) -> str:
    if not isinstance(raw_cwd, str) or not raw_cwd.strip():
        return ""
    cwd_path = safe_realpath(raw_cwd.strip())
    if cwd_path is None:
        return ""
    main_root = git_worktree_main_root(cwd_path)
    if main_root is not None:
        return main_root.name
    try:
        for current in (cwd_path, *cwd_path.parents):
            if (current / ".git").exists():
                return current.name
    except OSError:
        return ""
    return ""


def usage_fields(record: Any) -> dict[str, int]:
    usage = getattr(record, "usage", None)
    if usage is None:
        return {}
    keys = (
        "input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "output_tokens",
        "context_tokens",
    )
    return {k: v for k in keys if is_int(v := getattr(usage, k, None))}


def safe_log_selector(state_dir: Path, payload: Mapping[str, Any]) -> None:
    with contextlib.suppress(Exception):
        _append_jsonl(state_dir, _SELECTOR_LOG_FILENAME, payload)


def batch_fingerprint(
    session_id: str, events: Sequence[Any], cursor: Any
) -> tuple[str, str]:
    ev_json = json.dumps(list(events), sort_keys=True, default=str, ensure_ascii=False)
    cur_sig = ""
    if cursor is not None:
        cur_sig = json.dumps(
            {
                "path": str(getattr(cursor, "path", "")),
                "total_lines": getattr(cursor, "total_lines", 0),
                "committed_line": getattr(cursor, "committed_line", 0),
                "delta": getattr(cursor, "delta", ""),
            },
            sort_keys=True,
            default=str,
        )
    digest = hashlib.sha256(f"{session_id}\0{ev_json}\0{cur_sig}".encode()).hexdigest()
    return digest[:8], digest


def target_from_ctx(events: Sequence[Any], cursor: Any) -> SessionTarget | None:
    cur_path = getattr(cursor, "path", None)
    raw_fallback: Path | str | None = (
        cur_path
        if isinstance(cur_path, (Path, str)) and str(cur_path).strip()
        else next(
            (
                tp.strip()
                for ev in reversed(events[:-1])
                if isinstance(ev, Mapping)
                and isinstance(tp := ev.get("transcript_path"), str)
                and tp.strip()
            ),
            None,
        )
    )
    fallback = (
        FileSessionTarget.from_input(raw_fallback) if raw_fallback is not None else None
    )
    if events and isinstance(events[-1], Mapping):
        return resolve_hook_session_target(events[-1], fallback_target=fallback)
    return fallback if fallback is not None and fallback.check() == "live" else None


def load_catalog_entries(host_paths: HostPaths) -> tuple[CatalogEntry, ...]:
    if not host_paths.layout.is_configured:
        return ()
    try:
        return list_catalog(host_paths.layout, state_dir=host_paths.state_dir).entries
    except (ValidationError, OSError):
        return ()


def extract_turn_text(
    events: Sequence[Any], cursor: Any, last_ev: Mapping[str, Any]
) -> tuple[str, str, str, str] | None:
    prompts_text = collect_prompts(events)
    raw_delta = getattr(cursor, "delta", "")
    delta_text = raw_delta.strip() if isinstance(raw_delta, str) else ""
    if not prompts_text and not delta_text:
        return None
    raw_cwd = last_ev.get("cwd")
    cwd = raw_cwd.strip() if isinstance(raw_cwd, str) else ""
    return cwd, resolve_repo_name(cwd), prompts_text, delta_text


def _deferred_ids_from_state(s_state: _SessionState) -> tuple[str, ...]:
    return tuple(
        iid for iid, _ in active_deferred_entries(s_state.deferred, s_state.round)
    )


def active_deferred_ids(state_dir: Path, session_id: str) -> tuple[str, ...]:
    """Return active deferred item IDs for the session's current round, if any."""
    try:
        s_state = _load_session_state(_session_path(state_dir, session_id))
    except (AgentKitMemoryError, OSError):
        return ()
    return _deferred_ids_from_state(s_state)


def _item_pair(it: SnapshotItem, *, is_buffer: bool | None = None) -> tuple[str, str]:
    return (
        it.id,
        format_catalog_line(
            it.id,
            it.as_of,
            it.keywords,
            it.summary,
            is_buffer=it.is_buffer if is_buffer is None else is_buffer,
        ),
    )


def _channel_items(
    snapshot: SelectorSnapshot, member_ids: Sequence[str]
) -> list[tuple[str, str]]:
    ordered = sorted(
        (mid for mid in member_ids if mid in snapshot.items), key=item_sort_key
    )
    return [_item_pair(snapshot.items[mid]) for mid in ordered]


def build_wave0_specs(
    snapshot: SelectorSnapshot,
    turn_context: str,
    *,
    max_input_tokens: int | None,
) -> list[PageSpec]:
    routing = snapshot.routing
    matched_chs = [
        ch
        for ch in routing.channels.values()
        if ch.scan == "matched" and ch.all_members
    ]
    buf_items = [
        _item_pair(it, is_buffer=True)
        for bid in routing.buffer_ids
        if (it := snapshot.items.get(bid)) is not None
    ]
    specs = paginate_root_requests(
        matched_chs, buf_items, turn_context, max_input_tokens=max_input_tokens
    )
    always_chs = sorted(
        (ch for ch in routing.channels.values() if ch.scan == "always"),
        key=lambda c: channel_sort_key(c.slug),
    )
    for ch in always_chs:
        items = _channel_items(snapshot, ch.all_members)
        prefix = "global" if ch.slug == "global" else f"always:{ch.slug}"
        specs.extend(
            paginate_channel_requests(
                ch.slug,
                ch.label,
                items,
                turn_context,
                key_prefix=prefix,
                max_input_tokens=max_input_tokens,
            )
        )
    return specs


def build_wave1_specs(
    snapshot: SelectorSnapshot,
    slugs: Sequence[str],
    turn_context: str,
    *,
    max_input_tokens: int | None,
) -> list[PageSpec]:
    specs: list[PageSpec] = []
    for slug in slugs:
        ch = snapshot.routing.channels.get(slug)
        if ch is None:
            continue
        items = _channel_items(snapshot, ch.all_members)
        specs.extend(
            paginate_channel_requests(
                ch.slug,
                ch.label,
                items,
                turn_context,
                key_prefix=f"channel:{slug}",
                max_input_tokens=max_input_tokens,
            )
        )
    return specs


def parse_wave_batch(
    batch_items: Sequence[tuple[str | None, Any]],
    snapshot: SelectorSnapshot,
    common_log: Mapping[str, Any],
    *,
    allowed_ids_by_key: Mapping[str, frozenset[str]] | None = None,
) -> WaveParseResult:
    error_rows: list[dict[str, Any]] = []
    failed_keys: list[str] = []
    all_permanent = True
    root_noms: list[tuple[tuple[str, int], ...]] = []
    saw_root = False
    picks: list[CandidatePick] = []
    ok_rows: list[dict[str, Any]] = []

    for batch_key, rec in batch_items:
        raw_dur = getattr(rec, "duration_ms", 0)
        base_row: dict[str, Any] = {
            **common_log,
            **({"batch_key": batch_key} if batch_key is not None else {}),
            "duration_ms": raw_dur if is_int(raw_dur) else 0,
            **usage_fields(rec),
        }
        status = getattr(rec, "status", None)
        reply = getattr(rec, "reply", None)
        if status != "ok" or not isinstance(reply, str) or not reply.strip():
            err_kind = getattr(rec, "error_kind", None)
            if not isinstance(err_kind, str) or not err_kind:
                err_kind = "empty_reply" if status == "ok" else "unknown"
            if err_kind not in _PERMANENT_ERRORS:
                all_permanent = False
            err_msg = str(getattr(rec, "error_message", "") or "").strip()
            error_rows.append(
                {
                    **base_row,
                    "status": "error",
                    "error_kind": err_kind,
                    "error_message": err_msg[:_MAX_ERROR_CHARS],
                }
            )
            failed_keys.append(batch_key or "single")
            continue

        head = batch_key.split("#", 1)[0] if batch_key else "single"
        is_root = head == "root"
        src_key = "buffer" if is_root else head
        if is_root:
            parsed_root = parse_root_reply(reply)
            parsed_ok, raw_picks = parsed_root.parsed, parsed_root.picks
            if parsed_ok:
                saw_root = True
                root_noms.append(parsed_root.channels)
        else:
            parsed_ch = parse_channel_reply(reply)
            parsed_ok, raw_picks = parsed_ch.parsed, parsed_ch.picks
        if not parsed_ok:
            all_permanent = False
            error_rows.append(
                {
                    **base_row,
                    "status": "error",
                    "error_kind": "invalid_json",
                    "error_message": (
                        "unparseable root selector JSON"
                        if is_root
                        else "unparseable selector JSON"
                    ),
                }
            )
            failed_keys.append(batch_key or ("root" if is_root else "single"))
            continue

        allowed = (
            allowed_ids_by_key.get(batch_key)
            if (allowed_ids_by_key is not None and batch_key is not None)
            else None
        )
        valid_ids: list[str] = []
        unknown_ids: list[str] = []
        for rank_idx, pk in enumerate(raw_picks):
            in_scope = allowed is None or pk.id in allowed
            if in_scope and (
                pk.id in snapshot.items or pk.id in snapshot.routing.redirects
            ):
                valid_ids.append(pk.id)
                picks.append(
                    CandidatePick(
                        id=pk.id,
                        grade=pk.grade,
                        source_key=src_key,
                        source_rank=rank_idx,
                    )
                )
            else:
                unknown_ids.append(pk.id)
        ok_row = {
            **base_row,
            "status": "ok",
            "selected": valid_ids,
            "newly_injected": [],
            "unknown_ids": unknown_ids,
        }
        ok_rows.append(ok_row)

    return WaveParseResult(
        error_rows=tuple(error_rows),
        failed_keys=tuple(failed_keys),
        all_permanent=bool(failed_keys) and all_permanent,
        saw_root=saw_root,
        root_nominations=tuple(root_noms),
        picks=tuple(picks),
        ok_rows=tuple(ok_rows),
    )


def finalize_delivery(
    run: SelectorRunState,
    *,
    host_paths: HostPaths,
    session_id: str,
    batch_token: str,
    turn_digest: str,
    session_target: SessionTarget | None,
    host_config: Path | None,
) -> tuple[DeliveryPlan, list[dict[str, Any]]]:
    """Run `plan_delivery`, persist overflow/pending delivery state, and prepare log rows."""
    s_state = _load_session_state(_session_path(host_paths.state_dir, session_id))
    def_ids = _deferred_ids_from_state(s_state)
    missing_def = [did for did in def_ids if did not in run.snapshot.items]
    if missing_def and host_paths.layout.is_configured:
        try:
            run.snapshot = extend_selector_snapshot(
                run.snapshot,
                host_paths.layout,
                state_dir=host_paths.state_dir,
                extra_item_ids=missing_def,
            )
        except (ValidationError, OSError):
            pass

    ovf_token = hashlib.sha256(
        f"ovf:{batch_token}:{s_state.round + 1}".encode()
    ).hexdigest()[:8]

    def _build_plan(token: str | None) -> DeliveryPlan:
        return plan_delivery(
            run.picks,
            run.snapshot,
            session_id=session_id,
            session_round=s_state.round,
            injected=s_state.injected,
            read_map=s_state.read,
            seen_conflicts=s_state.seen_conflicts,
            deferred=s_state.deferred,
            turn_key=turn_digest,
            overflow_token=token,
            host_config=host_config,
        )

    plan = _build_plan(ovf_token)
    if plan.overflow_token is not None:
        try:
            save_overflow_batch(
                host_paths.state_dir,
                plan.overflow_token,
                session=session_id,
                conflict_groups=plan.overflow_groups,
                items=plan.overflow_items,
            )
        except (AgentKitMemoryError, OSError):
            plan = _build_plan(None)

    delivered_ids = [m.id for m in plan.delivered_items]
    overflow_ids = list(plan.overflow_ids)
    last_idx = len(run.ok_rows) - 1
    final_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(run.ok_rows):
        is_last = idx == last_idx
        out_row = {
            **row,
            "newly_injected": list(delivered_ids) if is_last else [],
            **(
                {"matched_channels": list(run.matched_channels)}
                if run.matched_channels
                else {}
            ),
            **({"overflow_ids": overflow_ids} if is_last and overflow_ids else {}),
        }
        final_rows.append(out_row)

    if not plan.text:
        try:
            advance_selector_round(
                host_paths.state_dir,
                session_id,
                plan.next_round,
                target=session_target,
            )
        except (AgentKitMemoryError, OSError):
            pass
        for row in final_rows:
            safe_log_selector(host_paths.state_dir, row)
        return plan, final_rows

    try:
        record_pending_delivery(
            host_paths.state_dir,
            session_id,
            batch_token,
            target_round=plan.next_round,
            items=[
                {"id": m.id, "line_hash": m.line_hash, "grade": m.grade}
                for m in plan.delivered_items
            ],
            seen_conflicts=plan.delivered_conflicts,
            deferred=[{"id": did, "grade": g} for did, g in plan.deferred_items],
            target=session_target,
        )
    except (AgentKitMemoryError, OSError):
        pass
    return plan, final_rows


def make_common_log(
    session_id: str,
    last_ev: Mapping[str, Any],
    *,
    cwd: str,
    repo: str,
    wave: int,
) -> dict[str, Any]:
    return {
        "ts": datetime.datetime.now(datetime.UTC).isoformat(),
        "session": session_id,
        "event": str(last_ev.get("event") or ""),
        "launch": str(last_ev.get("launch") or ""),
        "cwd": cwd,
        "repo": repo,
        "wave": wave,
    }


def make_fallback_turn_context(
    events: Sequence[Any], cursor: Any, last_ev: Mapping[str, Any]
) -> tuple[str, str, str]:
    turn = extract_turn_text(events, cursor, last_ev)
    if turn is not None:
        return turn[0], turn[1], format_turn_context(*turn)
    cwd = str(last_ev.get("cwd") or "").strip()
    repo = resolve_repo_name(cwd)
    return cwd, repo, format_turn_context(cwd, repo, "", "")
