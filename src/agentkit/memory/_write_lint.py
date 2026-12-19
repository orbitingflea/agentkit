"""Single-card soft write-lint reminder (deterministic + optional fast small model)."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory import (
    ConfigError,
    HostConfig,
    Pool,
    RunnerFn,
    SeatProfile,
)
from agentkit.memory._prompts import build_write_lint_prompt
from agentkit.memory._runners import (
    _invoke_runner,
    _parse_json_reply,
    _resolve_seat_runner,
    _scrub_secret_text,
)
from agentkit.memory._session_state import _append_jsonl
from agentkit.memory._yaml import utc_now_rfc3339

WRITE_LINT_LOG_FILENAME = "write_lint.jsonl"
_ALLOWED_MODEL_RULES: frozenset[str] = frozenset(
    {"multi_fact_bundle", "episodic_progress_log", "repository_fact", "writing_style"}
)
_PROGRESS_LOG_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:merged|shipped|opened|landed|closed)\s+(?:pr|pull request|issue)\s*#\d+"
    r"|\bpr\s*#\d+\s+(?:merged|landed|shipped|opened|closed)\b"
    r"|\b(?:completed|finished)\s+(?:step|phase|slice|stage)\s+\d+\b"
    r"|\bstatus\s+update\b"
    r"|\bprogress\s+log\b"
    r")"
)
_HEADING_RE = re.compile(r"(?m)^#{1,4}\s+\S")
_BULLET_RE = re.compile(r"(?m)^\s*[-*]\s+\S")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_SHINGLE_K = 3
_NEAR_DUP_JACCARD = 0.70


@dataclass(frozen=True, slots=True)
class SoftLintWarning:
    """One single-card soft write-lint reminder warning."""

    rule: str
    reason: str


@dataclass(frozen=True, slots=True)
class SoftLintResult:
    """Outcome of evaluating one hard-checked draft card."""

    warnings: tuple[SoftLintWarning, ...] = ()
    model_error_kind: str | None = None
    model_error_detail: str = ""


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < _SHINGLE_K:
        return {tuple(words)} if words else set()
    return {
        tuple(words[i : i + _SHINGLE_K]) for i in range(len(words) - _SHINGLE_K + 1)
    }


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_deterministic_soft_lint(
    *,
    summary: str,
    body: str,
    session_summaries: Sequence[Mapping[str, str]] = (),
) -> tuple[SoftLintWarning, ...]:
    """Run high-precision single-card deterministic checks (never cross-card conflicts)."""
    warnings: list[SoftLintWarning] = []
    combined = f"{summary}\n{body}"
    if _PROGRESS_LOG_RE.search(combined):
        warnings.append(
            SoftLintWarning(
                rule="episodic_progress_log",
                reason="looks like a one-off PR/merge/step progress log rather than durable knowledge",
            )
        )
    headings = _HEADING_RE.findall(body)
    bullets = _BULLET_RE.findall(body)
    if len(headings) >= 2 or len(bullets) >= 5:
        warnings.append(
            SoftLintWarning(
                rule="multi_fact_bundle",
                reason="contains multiple headings or many bullet points; verify facts share read need and lifecycle",
            )
        )
    cand_shingles = _shingles(summary)
    if cand_shingles:
        for prior in session_summaries:
            prior_text = prior.get("summary", "")
            if not prior_text:
                continue
            prior_shingles = _shingles(prior_text)
            if (
                prior_shingles
                and _jaccard(cand_shingles, prior_shingles) >= _NEAR_DUP_JACCARD
            ):
                prior_id = prior.get("id", "")
                label = f" ({prior_id})" if prior_id else ""
                warnings.append(
                    SoftLintWarning(
                        rule="session_near_duplicate",
                        reason=f"near-duplicate of a card already extracted in this session{label}",
                    )
                )
                break
    return tuple(warnings)


def _parse_model_warnings(reply: str) -> tuple[list[SoftLintWarning] | None, str]:
    data, err = _parse_json_reply(
        reply,
        expected=dict,
        invalid_prefix="invalid JSON from write_lint model",
        wrong_type_msg="write_lint model response missing 'warnings' list",
    )
    if data is None or not isinstance(data.get("warnings"), list):
        return None, err or "write_lint model response missing 'warnings' list"
    found: list[SoftLintWarning] = []
    for entry in data["warnings"]:
        if not isinstance(entry, Mapping):
            return None, "write_lint warning entry must be an object"
        rule = entry.get("rule")
        reason = entry.get("reason")
        if (
            not isinstance(rule, str)
            or rule not in _ALLOWED_MODEL_RULES
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            continue
        found.append(SoftLintWarning(rule=rule, reason=reason.strip()[:300]))
    return found, ""


def log_write_lint_event(
    state_dir: Path,
    *,
    outcome: str,
    pool: Pool | None = None,
    session: str | None = None,
    rules: Sequence[str] = (),
    force_reason: str = "",
    error_kind: str | None = None,
    detail: str = "",
    profile: str | None = None,
) -> None:
    """Append one structured soft write-lint record to `<state_dir>/write_lint.jsonl`."""
    record: dict[str, Any] = {
        "ts": utc_now_rfc3339(),
        "outcome": outcome,
    }
    if pool is not None:
        record["pool"] = pool.value
    if session is not None:
        record["session"] = session
    if rules:
        record["rules"] = list(dict.fromkeys(rules))
    if force_reason.strip():
        record["force_reason"] = force_reason.strip()[:300]
    if error_kind is not None:
        record["error_kind"] = error_kind
    if detail.strip():
        record["detail"] = _scrub_secret_text(detail.strip())[:500]
    if profile is not None:
        record["profile"] = profile
    with contextlib.suppress(Exception):
        _append_jsonl(state_dir, WRITE_LINT_LOG_FILENAME, record)


def _run_model_soft_lint(
    *,
    keywords: str,
    summary: str,
    body: str,
    seat: SeatProfile,
    config: HostConfig,
    runner_override: Mapping[str, RunnerFn] | None,
    session: str | None,
) -> tuple[list[SoftLintWarning], str | None, str]:
    try:
        runner = _resolve_seat_runner(
            seat.runner, config, runner_override, reason="write_lint"
        )
    except Exception as exc:  # noqa: BLE001
        kind = "setup_failed" if isinstance(exc, ConfigError) else "runner_exception"
        return (
            [],
            kind,
            _scrub_secret_text(str(exc) or "write_lint runner failed"),
        )
    prompt = build_write_lint_prompt(keywords=keywords, summary=summary, body=body)
    res = _invoke_runner(
        prompt=prompt,
        seat=seat,
        timeout_seconds=config.write_lint.timeout_seconds,
        runner=runner,
        session=session,
        tmp_prefix="agentkit-memory-wlint-",
        exc_error_kind="runner_exception",
    )
    if res.error_kind is not None or res.reply is None:
        raw_err = res.error_message or "write_lint model returned no reply"
        return (
            [],
            res.error_kind or "empty_reply",
            _scrub_secret_text(raw_err, res.secrets),
        )
    parsed, err = _parse_model_warnings(res.reply)
    if parsed is None:
        return [], "invalid_output", _scrub_secret_text(err)
    return parsed, None, ""


def evaluate_soft_write_lint(
    *,
    keywords: str,
    summary: str,
    body: str,
    config: HostConfig,
    state_dir: Path,
    pool: Pool | None = None,
    session: str | None = None,
    session_summaries: Sequence[Mapping[str, str]] = (),
    runner_override: Mapping[str, RunnerFn] | None = None,
) -> SoftLintResult:
    """Evaluate single-card soft write-lint; fail open on small-model error with logging."""
    warnings = list(
        check_deterministic_soft_lint(
            summary=summary,
            body=body,
            session_summaries=session_summaries,
        )
    )
    err_kind: str | None = None
    err_detail = ""
    if config.write_lint.model_enabled and config.write_lint.profile is not None:
        seat = config.write_lint.profile
        model_warns, err_kind, err_detail = _run_model_soft_lint(
            keywords=keywords,
            summary=summary,
            body=body,
            seat=seat,
            config=config,
            runner_override=runner_override,
            session=session,
        )
        if err_kind is not None:
            log_write_lint_event(
                state_dir,
                outcome="error",
                pool=pool,
                session=session,
                error_kind=err_kind,
                detail=err_detail,
                profile=seat.name,
            )
        else:
            existing_rules = {w.rule for w in warnings}
            for w in model_warns:
                if w.rule not in existing_rules:
                    warnings.append(w)
                    existing_rules.add(w.rule)

    return SoftLintResult(
        warnings=tuple(warnings),
        model_error_kind=err_kind,
        model_error_detail=err_detail,
    )
