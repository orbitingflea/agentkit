"""Scan request construction, batch parsing, run-state cache, and telemetry for the selector."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeGuard

from agentkit.agent import (
    ConfigError,
    FileSessionTarget,
    SessionTarget,
    resolve_hook_batch_target,
)
from agentkit.memory import HostPaths
from agentkit.memory._delivery import CandidatePick, plan_delivery
from agentkit.memory._delivery_state import pending_posts, with_unsent
from agentkit.memory._hook_policy import (
    git_worktree_main_root,
    safe_realpath,
    worktree_root,
)
from agentkit.memory._ids import item_sort_key
from agentkit.memory._routing import channel_sort_key
from agentkit.memory._selector_check import CHECK_KEY
from agentkit.memory._selector_format import (
    PageSpec,
    collect_prompts,
    paginate_channel_requests,
    paginate_root_requests,
)
from agentkit.memory._selector_parse import (
    parse_channel_reply,
    parse_check_reply,
    parse_root_reply,
)
from agentkit.memory._selector_progress import ProgressEntry
from agentkit.memory._selector_snapshot import (
    SelectorSnapshot,
    format_item_line,
)
from agentkit.memory._session_state import (
    _SELECTOR_LOG_FILENAME,
    SessionDelivery,
    SessionTask,
    _append_jsonl,
    _locked_session,
    _validate_session_id,
)

_MAX_ERROR_CHARS = 500
_MAX_RUN_CACHE = 32
_PERMANENT_ERRORS = frozenset({"input_too_large"})


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """Validated parsed outcome of one succeeded selector request in a wave."""

    key: str
    root_nominations: tuple[str, ...]
    candidates: tuple[str, ...]
    picks: tuple[CandidatePick, ...]
    ok_row: dict[str, Any]


@dataclass(slots=True)
class SelectorRunState:
    """In-process pinned state carried between the waves of one selector run."""

    snapshot: SelectorSnapshot
    cwd: str
    repo: str
    turn_context: str
    task: SessionTask
    wave_index: int = 0
    candidates: list[str] = field(default_factory=list)
    picks: list[CandidatePick] = field(default_factory=list)
    ok_rows: list[dict[str, Any]] = field(default_factory=list)
    matched_channels: tuple[str, ...] = ()
    page_item_ids: dict[str, frozenset[str]] = field(default_factory=dict)
    page_channel_slugs: dict[str, frozenset[str]] = field(default_factory=dict)
    wave_stage: Literal["wave0", "wave1", "check"] = "wave0"
    wave0_keys: tuple[str, ...] = ()
    root_nominations_by_key: dict[str, tuple[str, ...]] = field(default_factory=dict)
    page_digests: dict[str, str] = field(default_factory=dict)
    progress_entries: dict[str, ProgressEntry] = field(default_factory=dict)
    progress_dirty: bool = False


@dataclass(frozen=True, slots=True)
class WaveParseResult:
    """Parsed outcome of one wave of selector responses."""

    error_rows: tuple[dict[str, Any], ...]
    failed_keys: tuple[str, ...]
    all_permanent: bool
    root_nominations: tuple[tuple[str, ...], ...]
    candidates: tuple[str, ...]
    picks: tuple[CandidatePick, ...]
    ok_rows: tuple[dict[str, Any], ...]
    parsed_pages: tuple[ParsedPage, ...] = ()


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
    root = git_worktree_main_root(cwd_path) or worktree_root(str(cwd_path))
    return root.name if root is not None else ""


def usage_fields(record: Any) -> dict[str, int]:
    keys = (
        "input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "output_tokens",
        "context_tokens",
    )
    return {k: v for k in keys if is_int(v := getattr(record.usage, k, None))}


def safe_log_selector(state_dir: Path, payload: Mapping[str, Any]) -> None:
    with contextlib.suppress(Exception):
        _append_jsonl(state_dir, _SELECTOR_LOG_FILENAME, payload)


def batch_fingerprint(session_id: str, events: Sequence[Any], cursor: Any) -> str:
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
    digest = hashlib.sha256(f"{session_id}\0{ev_json}\0{cur_sig}".encode())
    return digest.hexdigest()[:8]


def target_from_ctx(events: Sequence[Any], cursor: Any) -> SessionTarget | None:
    fallback: SessionTarget | None = None
    cur_path = getattr(cursor, "path", None)
    if isinstance(cur_path, (Path, str)) and str(cur_path).strip():
        try:
            fallback = FileSessionTarget.from_input(cur_path)
        except ConfigError:
            fallback = None
    return resolve_hook_batch_target(events, fallback_target=fallback)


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


def _channel_items(
    snapshot: SelectorSnapshot, member_ids: Sequence[str], scan_ids: Collection[str]
) -> list[tuple[str, str]]:
    ordered = sorted((mid for mid in member_ids if mid in scan_ids), key=item_sort_key)
    return [(mid, format_item_line(snapshot.items[mid])) for mid in ordered]


def build_wave0_specs(
    snapshot: SelectorSnapshot,
    turn_context: str,
    *,
    scan_ids: Collection[str],
    max_input_tokens: int | None,
    prompt_budget: int | None = None,
) -> list[PageSpec]:
    """Build the Wave 0 requests with only the items of `scan_ids`, a part of `snapshot.items`."""
    routing = snapshot.routing
    matched_chs = [
        ch
        for ch in routing.channels.values()
        if ch.scan == "matched" and ch.all_members
    ]
    buf_items = [
        (bid, format_item_line(snapshot.items[bid]))
        for bid in routing.buffer_ids
        if bid in scan_ids
    ]
    specs = paginate_root_requests(
        matched_chs,
        buf_items,
        turn_context,
        max_input_tokens=max_input_tokens,
        prompt_budget=prompt_budget,
    )
    always_chs = sorted(
        (ch for ch in routing.channels.values() if ch.scan == "always"),
        key=lambda c: channel_sort_key(c.slug),
    )
    for ch in always_chs:
        items = _channel_items(snapshot, ch.all_members, scan_ids)
        prefix = "global" if ch.slug == "global" else f"always:{ch.slug}"
        specs.extend(
            paginate_channel_requests(
                ch.slug,
                items,
                turn_context,
                key_prefix=prefix,
                max_input_tokens=max_input_tokens,
                prompt_budget=prompt_budget,
            )
        )
    return specs


def build_wave1_specs(
    snapshot: SelectorSnapshot,
    slugs: Sequence[str],
    turn_context: str,
    *,
    scan_ids: Collection[str],
    max_input_tokens: int | None,
    prompt_budget: int | None = None,
) -> list[PageSpec]:
    """Build the Wave 1 requests with only the items of `scan_ids`, a part of `snapshot.items`."""
    specs: list[PageSpec] = []
    for slug in slugs:
        ch = snapshot.routing.channels.get(slug)
        if ch is None:
            continue
        items = _channel_items(snapshot, ch.all_members, scan_ids)
        specs.extend(
            paginate_channel_requests(
                ch.slug,
                items,
                turn_context,
                key_prefix=f"channel:{slug}",
                max_input_tokens=max_input_tokens,
                prompt_budget=prompt_budget,
            )
        )
    return specs


def parse_wave_batch(
    results: Sequence[Any],
    page_item_ids: Mapping[str, frozenset[str]],
    common_log: Mapping[str, Any],
    *,
    page_channel_slugs: Mapping[str, frozenset[str]] | None = None,
) -> WaveParseResult:
    error_rows: list[dict[str, Any]] = []
    failed_keys: list[str] = []
    all_permanent = True
    root_noms: list[tuple[str, ...]] = []
    candidates: list[str] = []
    picks: list[CandidatePick] = []
    ok_rows: list[dict[str, Any]] = []
    parsed_pages: list[ParsedPage] = []

    for result in results:
        batch_key, rec = result.key, result.record
        base_row: dict[str, Any] = {
            **common_log,
            "batch_key": batch_key,
            "duration_ms": rec.duration_ms,
            **usage_fields(rec),
        }
        reply = rec.reply or ""
        if rec.status != "ok" or not reply.strip():
            err_kind = rec.error_kind or (
                "empty_reply" if rec.status == "ok" else "unknown"
            )
            if err_kind not in _PERMANENT_ERRORS:
                all_permanent = False
            err_msg = rec.error_message.strip()
            error_rows.append(
                {
                    **base_row,
                    "status": "error",
                    "error_kind": err_kind,
                    "error_message": err_msg[:_MAX_ERROR_CHARS],
                }
            )
            failed_keys.append(batch_key)
            continue

        head = batch_key.split("#", 1)[0]
        is_root = head == "root"
        allowed_slugs = (
            page_channel_slugs.get(batch_key)
            if page_channel_slugs is not None
            else None
        )
        named: Sequence[str] | None
        scores: dict[str, int] | None = None
        page_noms: tuple[str, ...] = ()
        if is_root and (allowed_slugs is None or allowed_slugs):
            root = parse_root_reply(reply)
            named = root.picks if root is not None else None
            if root is not None:
                if allowed_slugs is None:
                    page_noms = root.channels
                    root_noms.append(page_noms)
                elif filtered := tuple(
                    slug for slug in root.channels if slug in allowed_slugs
                ):
                    page_noms = filtered
                    root_noms.append(filtered)
        elif head == CHECK_KEY:
            scores = parse_check_reply(reply)
            named = tuple(scores) if scores is not None else None
        else:
            named = parse_channel_reply(reply)
        if named is None:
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
            failed_keys.append(batch_key)
            continue

        page_ids = page_item_ids.get(batch_key, frozenset())
        valid_ids = [item_id for item_id in named if item_id in page_ids]
        if scores is not None and (missing := sorted(page_ids - set(valid_ids))):
            all_permanent = False
            msg = f"check reply omitted {len(missing)} item(s): {', '.join(missing)}"
            error_rows.append(
                {
                    **base_row,
                    "status": "error",
                    "error_kind": "incomplete_check",
                    "error_message": msg[:_MAX_ERROR_CHARS],
                }
            )
            failed_keys.append(batch_key)
            continue
        ok_row = {
            **base_row,
            "status": "ok",
            "selected": valid_ids,
            "unknown_ids": [item_id for item_id in named if item_id not in page_ids],
        }
        page_cands: tuple[str, ...] = ()
        page_picks: tuple[CandidatePick, ...] = ()
        if scores is None:
            page_cands = tuple(valid_ids)
            candidates.extend(valid_ids)
        else:
            page_picks = tuple(
                CandidatePick(item_id, scores[item_id]) for item_id in valid_ids
            )
            picks.extend(page_picks)
            ok_row["scores"] = {item_id: scores[item_id] for item_id in valid_ids}
        ok_rows.append(ok_row)
        parsed_pages.append(
            ParsedPage(batch_key, page_noms, page_cands, page_picks, ok_row)
        )

    return WaveParseResult(
        error_rows=tuple(error_rows),
        failed_keys=tuple(failed_keys),
        all_permanent=bool(failed_keys) and all_permanent,
        root_nominations=tuple(root_noms),
        candidates=tuple(candidates),
        picks=tuple(picks),
        ok_rows=tuple(ok_rows),
        parsed_pages=tuple(parsed_pages),
    )


def plan_batch(
    run: SelectorRunState,
    *,
    host_paths: HostPaths,
    session_id: str,
    batch_token: str,
    min_grade: int,
    common_log: Mapping[str, Any],
    host_config: Path | None,
    target: SessionTarget | None,
) -> SessionDelivery:
    """Save and return the posts of one completed selector run, after earlier unsent posts."""
    _validate_session_id(session_id)
    # One lock covers the read and the save, because a compaction replay also changes the posts.
    with _locked_session(host_paths.state_dir, session_id) as state:
        if target is not None:
            state.target = target.to_dict()
        state.task = run.task
        s_state = with_unsent(state)
        unsent = s_state.delivery.posts if s_state.delivery is not None else []
        plan = plan_delivery(
            run.picks,
            run.snapshot,
            session_id=session_id,
            session_round=s_state.round,
            injected=s_state.injected,
            read_map=s_state.read,
            seen_conflicts=s_state.seen_conflicts,
            min_grade=min_grade,
            host_config=host_config,
        )
        delivery = SessionDelivery(
            batch=batch_token,
            round=plan.next_round,
            log=dict(common_log),
            posts=unsent + pending_posts(plan.chunks),
        )
        state.delivery = delivery
        if not delivery.posts:
            state.round = delivery.round
    return delivery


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
