"""Stage 1 hard draft validation, correction loops, and Stage 2 soft write-lint coordination."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agentkit._source_hash import sanitize_source_session_id
from agentkit.agent import ConfigError as AgentConfigError
from agentkit.agent import FileSessionTarget, iter_native_transcripts
from agentkit.memory import (
    MAX_BODY_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
    HostConfig,
    OrganizerResult,
    Pool,
    RunnerFn,
    ValidationError,
)
from agentkit.memory._ids import (
    extract_local_item_id_refs,
    pool_for_item_id,
    validate_item_id,
)
from agentkit.memory._lint import _DEFAULT_FORBIDDEN_PATTERNS, _RELATIVE_MD_LINK_RE
from agentkit.memory._prompts import (
    build_hard_correction_prompt,
    build_soft_correction_prompt,
)
from agentkit.memory._runners import _parse_json_reply
from agentkit.memory._transcript_window import (
    TranscriptWindow,
    derive_as_of_date,
    evidence_touches_new_content,
    verify_quote_in_window,
)
from agentkit.memory._write_lint import evaluate_soft_write_lint, log_write_lint_event

_MAX_HARD_CORRECTION_ROUNDS = 2


def _source_session_id(window: TranscriptWindow, session: str | None) -> str | None:
    target = window.stream.target
    if isinstance(target, FileSessionTarget):
        for _, native_id, _ in iter_native_transcripts([Path(target.path)]):
            return native_id
    return sanitize_source_session_id(session)


@dataclass(frozen=True, slots=True)
class _ValidatedDraft:
    pool: Pool
    keywords: str
    summary: str
    body: str
    sources: tuple[str, ...]
    as_of: str
    revises: tuple[str, ...]
    raw_dict: Mapping[str, Any]
    forced: bool = False
    force_reason: str = ""


def _parse_drafts_json(reply: str) -> tuple[list[Any] | None, str]:
    return _parse_json_reply(
        reply,
        expected=list,
        invalid_prefix="extractor returned invalid JSON",
        wrong_type_msg="extractor output must be a JSON array of draft objects",
    )


def _retry_hard_correction(
    *,
    failed_items: Sequence[tuple[Any, str]],
    available_pools: Sequence[Pool],
    turn: Callable[[str], OrganizerResult],
) -> tuple[list[Any] | None, str, OrganizerResult]:
    res = turn(
        build_hard_correction_prompt(
            failed_items=failed_items,
            available_pools=available_pools,
        )
    )
    if res.error_kind is not None or res.reply is None:
        return None, "", res
    parsed, parse_err = _parse_drafts_json(res.reply)
    return parsed, parse_err, res


def _synced_h5_error(texts: Sequence[str]) -> str | None:
    for pat, desc in _DEFAULT_FORBIDDEN_PATTERNS:
        if any(pat.search(txt) for txt in texts):
            return f"H5 synced pool rejects {desc}; use local pool or remove host path"
    for txt in texts:
        l_refs = extract_local_item_id_refs(txt)
        if l_refs:
            return (
                f"H5 synced card cannot reference local item(s): "
                f"{', '.join(sorted(l_refs))}"
            )
    return None


def _validate_draft_text_fields(
    keywords: Any,
    summary: Any,
    body: Any,
    *,
    pool: Pool,
) -> tuple[tuple[str, str, str] | None, str]:
    for field_name, field_val, limit in (
        ("keywords", keywords, MAX_KEYWORDS_CHARS),
        ("summary", summary, MAX_SUMMARY_CHARS),
    ):
        if (
            not isinstance(field_val, str)
            or not field_val.strip()
            or "\n" in field_val
            or "\r" in field_val
        ):
            return None, f"{field_name} must be a non-empty single-line string"
        if len(field_val.strip()) > limit:
            return None, f"{field_name} length exceeds {limit}-char limit"
    assert isinstance(keywords, str) and isinstance(summary, str)
    if not isinstance(body, str) or not body.strip():
        return None, "body must be a non-empty string"
    clean_body = body.strip()
    if len(clean_body) > MAX_BODY_CHARS:
        return (
            None,
            (
                f"body length {len(clean_body)} exceeds {MAX_BODY_CHARS}-char limit: "
                "split into independent atomic items, do not compress"
            ),
        )
    if _RELATIVE_MD_LINK_RE.search(clean_body):
        return None, "H3 relative .md links are forbidden in body; use bare item IDs"
    clean_kw = keywords.strip()
    clean_sum = summary.strip()
    if pool is Pool.SYNCED:
        h5_err = _synced_h5_error((clean_kw, clean_sum, clean_body))
        if h5_err is not None:
            return None, h5_err
    return (clean_kw, clean_sum, clean_body), ""


def _validate_single_draft(
    raw: Any,
    *,
    window: TranscriptWindow,
    session: str | None,
    available_pools: Sequence[Pool],
    delivered_ids: frozenset[str],
) -> tuple[_ValidatedDraft | None, str]:
    if not isinstance(raw, Mapping):
        return None, "draft entry must be a JSON object"

    raw_pool = raw.get("pool")
    if raw_pool is None and len(available_pools) == 1:
        pool = available_pools[0]
    elif isinstance(raw_pool, str) and raw_pool in {"synced", "local"}:
        pool = Pool(raw_pool)
    else:
        allowed = ", ".join(p.value for p in available_pools)
        return None, f"invalid or missing pool {raw_pool!r}; expected one of: {allowed}"
    if pool not in available_pools:
        return None, f"target pool {pool.value!r} is not configured/initialized"

    text_fields, text_err = _validate_draft_text_fields(
        raw.get("keywords"),
        raw.get("summary"),
        raw.get("body"),
        pool=pool,
    )
    if text_fields is None:
        return None, text_err
    clean_kw, clean_sum, clean_body = text_fields

    raw_ev = raw.get("evidence")
    if not isinstance(raw_ev, list) or not raw_ev:
        return (
            None,
            "H1 evidence must be a non-empty list of {line_start, line_end, quote}",
        )
    sources: list[str] = []
    line_ranges: list[tuple[int, int]] = []
    touches_new = False
    source_session = _source_session_id(window, session)
    for entry in raw_ev:
        if not isinstance(entry, Mapping):
            return None, "evidence entry must be an object"
        ls = entry.get("line_start")
        le = entry.get("line_end")
        qt = entry.get("quote")
        if (
            isinstance(ls, bool)
            or not isinstance(ls, int)
            or isinstance(le, bool)
            or not isinstance(le, int)
            or not isinstance(qt, str)
        ):
            return (
                None,
                "evidence requires integer line_start, line_end and string quote",
            )
        ok, raw_slice, err = verify_quote_in_window(
            window, line_start=ls, line_end=le, quote=qt
        )
        if not ok:
            return None, err
        if evidence_touches_new_content(window, line_start=ls, line_end=le, quote=qt):
            touches_new = True
        try:
            src_ref = window.stream.source_locator(
                ls, le, raw_slice, session_id=source_session
            )
        except AgentConfigError as exc:
            return None, str(exc)
        if src_ref not in sources:
            sources.append(src_ref)
        line_ranges.append((ls, le))
    if not touches_new:
        return (
            None,
            (
                "H1 evidence must ground in [NEW CONTENT TO EXTRACT] "
                f"(L{window.new_start_line}-L{window.new_end_line}), not preceding context alone"
            ),
        )
    if pool is Pool.SYNCED:
        h5_src_err = _synced_h5_error(sources)
        if h5_src_err is not None:
            return None, h5_src_err

    raw_rev = raw.get("revises", [])
    if raw_rev is None:
        raw_rev = []
    if not isinstance(raw_rev, list) or not all(isinstance(x, str) for x in raw_rev):
        return None, "revises must be a list of item IDs"
    revises: list[str] = []
    for rid in raw_rev:
        try:
            valid_rid = validate_item_id(rid.strip())
        except ValidationError as exc:
            return None, f"invalid revises ID: {exc}"
        if not delivered_ids or valid_rid not in delivered_ids:
            return (
                None,
                f"revises ID {valid_rid} was not injected or read in this session",
            )
        if pool is Pool.SYNCED and pool_for_item_id(valid_rid) is Pool.LOCAL:
            return None, f"H5 synced card cannot revise local item {valid_rid}"
        if valid_rid not in revises:
            revises.append(valid_rid)

    forced = raw.get("force") is True
    raw_fr = raw.get("force_reason")
    force_reason = raw_fr.strip() if isinstance(raw_fr, str) else ""
    as_of = derive_as_of_date(window, line_ranges)
    return (
        _ValidatedDraft(
            pool=pool,
            keywords=clean_kw,
            summary=clean_sum,
            body=clean_body,
            sources=tuple(sources),
            as_of=as_of,
            revises=tuple(revises),
            raw_dict=dict(raw),
            forced=forced,
            force_reason=force_reason,
        ),
        "",
    )


def _run_hard_validation_loop(
    raw_drafts: list[Any],
    *,
    window: TranscriptWindow,
    session: str | None,
    available_pools: Sequence[Pool],
    delivered_ids: frozenset[str],
    turn: Callable[[str], OrganizerResult],
    allow_forced: bool = False,
) -> tuple[list[_ValidatedDraft], list[tuple[Any, str]], OrganizerResult | None]:
    accepted: list[_ValidatedDraft] = []
    pending_raw: list[Any] | None = list(raw_drafts)
    failed: list[tuple[Any, str]] = []

    for round_idx in range(_MAX_HARD_CORRECTION_ROUNDS + 1):
        if pending_raw is not None:
            failed = []
            for entry in pending_raw:
                valid, err = _validate_single_draft(
                    entry,
                    window=window,
                    session=session,
                    available_pools=available_pools,
                    delivered_ids=delivered_ids,
                )
                if valid is not None:
                    if not allow_forced and valid.forced:
                        valid = replace(valid, forced=False, force_reason="")
                    accepted.append(valid)
                else:
                    failed.append((entry, err))
        if not failed or round_idx >= _MAX_HARD_CORRECTION_ROUNDS:
            break
        parsed, parse_err, res = _retry_hard_correction(
            failed_items=failed,
            available_pools=available_pools,
            turn=turn,
        )
        if res.error_kind is not None or res.reply is None:
            return accepted, failed, res
        if parsed is None:
            failed = [
                (entry, f"{err}; retry failed: {parse_err}") for entry, err in failed
            ]
            pending_raw = None
            continue
        pending_raw = parsed
    return accepted, failed, None


def _run_soft_lint_stage(
    drafts: list[_ValidatedDraft],
    *,
    window: TranscriptWindow,
    session: str | None,
    session_summaries: Sequence[Mapping[str, str]],
    available_pools: Sequence[Pool],
    delivered_ids: frozenset[str],
    config: HostConfig,
    state_dir: Path,
    turn: Callable[[str], OrganizerResult],
    runner_override: Mapping[str, RunnerFn] | None,
) -> tuple[list[_ValidatedDraft], list[tuple[Any, str]], OrganizerResult | None]:
    if not config.write_lint.enabled or not drafts:
        return drafts, [], None

    clean: list[_ValidatedDraft] = []
    flagged: list[tuple[_ValidatedDraft, tuple[tuple[str, str], ...]]] = []

    for draft in drafts:
        res = evaluate_soft_write_lint(
            keywords=draft.keywords,
            summary=draft.summary,
            body=draft.body,
            config=config,
            state_dir=state_dir,
            pool=draft.pool,
            session=session,
            session_summaries=session_summaries,
            runner_override=runner_override,
        )
        if not res.warnings:
            log_write_lint_event(
                state_dir, outcome="pass", pool=draft.pool, session=session
            )
            clean.append(draft)
        else:
            warn_pairs = tuple((w.rule, w.reason) for w in res.warnings)
            log_write_lint_event(
                state_dir,
                outcome="warn",
                pool=draft.pool,
                session=session,
                rules=[w.rule for w in res.warnings],
            )
            flagged.append((draft, warn_pairs))

    if not flagged:
        return clean, [], None

    flagged_items = [(d.raw_dict, w) for d, w in flagged]
    soft_res = turn(
        build_soft_correction_prompt(
            flagged_items=flagged_items,
        )
    )
    if soft_res.error_kind is not None or soft_res.reply is None:
        return clean, [], soft_res
    parsed, parse_err = _parse_drafts_json(soft_res.reply)
    if parsed is None:
        return (
            clean,
            [
                (d.raw_dict, f"soft-lint retry returned invalid JSON: {parse_err}")
                for d, _ in flagged
            ],
            None,
        )
    revised, failed_after_soft, hard_err = _run_hard_validation_loop(
        parsed,
        window=window,
        session=session,
        available_pools=available_pools,
        delivered_ids=delivered_ids,
        turn=turn,
        allow_forced=True,
    )
    flagged_sigs = {
        (d.pool, d.keywords, d.summary, d.body): [rule for rule, _ in pairs]
        for d, pairs in flagged
    }
    flagged_rules = [rule for _, pairs in flagged for rule, _ in pairs]
    kept_revised: list[_ValidatedDraft] = []
    for rev in revised:
        sig = (rev.pool, rev.keywords, rev.summary, rev.body)
        if sig in flagged_sigs:
            if not (rev.forced and rev.force_reason):
                failed_after_soft.append(
                    (
                        rev.raw_dict,
                        "soft-lint flagged draft returned unchanged without force=true and force_reason",
                    )
                )
                continue
            log_write_lint_event(
                state_dir,
                outcome="force",
                pool=rev.pool,
                session=session,
                rules=flagged_sigs[sig],
                force_reason=rev.force_reason,
            )
            kept_revised.append(rev)
        else:
            if rev.forced:
                log_write_lint_event(
                    state_dir,
                    outcome="force",
                    pool=rev.pool,
                    session=session,
                    rules=flagged_rules,
                    force_reason=rev.force_reason or "extractor confirmed force",
                )
            kept_revised.append(rev)
    return [*clean, *kept_revised], failed_after_soft, hard_err
