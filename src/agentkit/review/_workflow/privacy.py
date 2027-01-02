"""Host-owned privacy-check and hash-bound strong-model privacy-recheck workflows."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import TypeVar

from agentkit.agent import SecretScrubber
from agentkit.review import (
    DEFAULT_PROJECT_FILE,
    AgentKitReviewError,
    AttachmentInput,
    ClassifyResult,
    ConfigError,
    GitTarget,
    InputError,
    PathTarget,
    RefusalError,
    ReviewTarget,
    RunnerFn,
)
from agentkit.review._config import (
    BUILTIN_PRIVACY_COMMAND,
    BUILTIN_PRIVACY_RECHECK_COMMAND,
    PRIVACY_PASS_CHOICE,
    ClassifierSpec,
    HostConfig,
    SeatChain,
    check_boundaries,
    flatten_seat_chains,
    load_host_config,
)
from agentkit.review._git import infer_github_repo_slug, parse_repo_slug
from agentkit.review._runner import initial_scrubber, preflight_runners
from agentkit.review._shell import shell_quote
from agentkit.review._store import (
    PrivacyStage,
    PrivacyVerdict,
    now_utc_iso,
    read_privacy_verdict,
    read_privacy_verdict_by_id,
    save_privacy_verdict,
)
from agentkit.review._workflow.flows import _choice_reminder
from agentkit.review._workflow.privacy_fast import (
    run_fast_privacy_stage,
    run_sandbox_classify,
)
from agentkit.review._workflow.privacy_regex import privacy_rules_digest
from agentkit.review._workflow.privacy_snapshot import (
    delete_recheck_snapshot,
    load_recheck_snapshot,
    save_recheck_snapshot,
    snapshot_root,
)
from agentkit.review._workflow.run import _archive_run, scrub_result
from agentkit.review._workflow.seats import SeatRunner
from agentkit.review._workspace import (
    FrozenWorkspace,
    GitSource,
    ResolvedInputs,
    freeze_workspace,
    resolve_inputs,
)

_T = TypeVar("_T")
_DB_ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error)
CHECK_ERRORS = (AgentKitReviewError, *_DB_ERRORS)


def _db_op(fn: Callable[[], _T]) -> _T:
    try:
        return fn()
    except _DB_ERRORS as exc:
        raise ConfigError(f"runs_database: {type(exc).__name__}: {exc}") from exc


def _seats_for_slug(
    host: HostConfig, repo_slug: str | None
) -> tuple[tuple[SeatChain, ...], int | None]:
    """Return the first-stage classifier seats, which are empty for a pre-scan-only repo."""
    if host.privacy_check.is_prescan_only(repo_slug):
        return (), None
    return host.privacy_check.effective_classifiers(
        host.panel.classifiers, host.panel.min_classifiers
    )


def _policy_for_slug(
    host: HostConfig, repo_slug: str | None
) -> tuple[ClassifierSpec, str]:
    pc = host.privacy_check
    is_secrets = pc.is_secrets_only(repo_slug)
    spec = pc.gate_spec(repo_slug)
    classifiers, min_classifiers = _seats_for_slug(host, repo_slug)
    digest = privacy_rules_digest(
        spec,
        secrets_only=is_secrets,
        classifiers=classifiers,
        min_classifiers=min_classifiers,
        recheck_classifiers=pc.recheck_classifiers,
        min_recheck_classifiers=pc.min_recheck_classifiers,
        mode=pc.mode,
        regex_rules=pc.regex_rules_for_repo(repo_slug),
        gitleaks=pc.gitleaks,
    )
    return spec, digest


def format_recheck_hint(verdict_id: str, *, host_config: Path | None = None) -> str:
    """Return the hidden strong-model recheck command hint for a fast-blocked verdict."""
    cmd = f"agentkit review {BUILTIN_PRIVACY_RECHECK_COMMAND} {verdict_id}"
    if host_config is not None:
        cmd = f"{cmd} --host {shell_quote(str(host_config))}"
    return (
        "If you believe this is a false positive, re-check the exact same input "
        f"with a stronger model by running: {cmd}"
    )


def _hint_if_eligible(
    host: HostConfig,
    stage: PrivacyStage,
    choice: str | None,
    verdict_id: str | None,
    *,
    host_config: Path | None = None,
    scrubber: SecretScrubber | None = None,
) -> str | None:
    if (
        stage != "fast"
        or choice is None
        or choice == PRIVACY_PASS_CHOICE
        or verdict_id is None
        or not host.privacy_check.recheck_classifiers
        or host.runs_database is None
        or load_recheck_snapshot(host.runs_database, verdict_id) is None
    ):
        return None
    hint = format_recheck_hint(verdict_id, host_config=host_config)
    return hint if scrubber is None else scrubber.scrub_text(hint)


def _validate_privacy_target(target: ReviewTarget) -> None:
    if isinstance(target, GitTarget):
        if target.config_ref is not None or target.project_file != PurePosixPath(
            DEFAULT_PROJECT_FILE
        ):
            raise ConfigError(
                "privacy-check is host-owned and does not accept project config overrides"
            )
    elif isinstance(target, PathTarget) and target.project_file is not None:
        raise ConfigError(
            "privacy-check is host-owned and does not accept project_file overrides"
        )


def resolve_privacy_repo_slug(
    resolved: ResolvedInputs, explicit: str | None
) -> str | None:
    """Normalize an explicit owner/repo slug or infer one from git remote.origin.url."""
    if explicit is not None:
        try:
            return parse_repo_slug(explicit)
        except ValueError as exc:
            raise InputError(f"invalid repo_slug: {exc}") from exc
    if isinstance(resolved.source, GitSource):
        return infer_github_repo_slug(resolved.source.repo.git_dir)
    return None


def _verdict_result(
    host: HostConfig,
    command: str,
    verdict: PrivacyVerdict,
    *,
    spec: ClassifierSpec | None = None,
    host_config: Path | None = None,
    scrubber: SecretScrubber | None = None,
) -> ClassifyResult:
    rem = None if spec is None else _choice_reminder(spec, "ok", verdict.choice)
    if rem is not None and scrubber is not None:
        rem = scrubber.scrub_text(rem)
    return ClassifyResult(
        run_id=verdict.run_id,
        command=command,
        input_id=verdict.payload_hash,
        status="ok",
        choice=verdict.choice,
        reason=verdict.reason,
        verdict_id=verdict.verdict_id,
        verdict_stage=verdict.stage,
        recheck_hint=_hint_if_eligible(
            host,
            verdict.stage,
            verdict.choice,
            verdict.verdict_id,
            host_config=host_config,
            scrubber=scrubber,
        ),
        reminder=rem,
    )


def _archive_and_finalize(
    run_id: str,
    command: str,
    host: HostConfig,
    spec: ClassifierSpec,
    ws: FrozenWorkspace,
    seats: SeatRunner | None,
    scrubber: SecretScrubber,
    result: ClassifyResult,
    winning_verdict: PrivacyVerdict | None,
    *,
    host_config: Path | None,
) -> ClassifyResult:
    archive_error = _archive_run(
        run_id,
        command,
        "classify",
        host,
        (*host.files_read, *spec.rules_files),
        ws,
        seats,
        scrubber,
        result,
    )
    final = (
        _verdict_result(
            host,
            command,
            winning_verdict,
            spec=spec,
            host_config=host_config,
            scrubber=scrubber,
        )
        if winning_verdict is not None
        else result
    )
    if archive_error is not None:
        return replace(final, archive_error=scrubber.scrub_text(archive_error))
    return final


def execute_privacy_check(
    target: ReviewTarget,
    *,
    host_config: Path | None,
    attachments: Mapping[str, AttachmentInput],
    runner_override: Mapping[str, RunnerFn] | None = None,
    repo_slug: str | None = None,
) -> ClassifyResult:
    """Run host-owned privacy-check with decoupled seats, repo context, and verdict ledger."""
    _validate_privacy_target(target)
    host = load_host_config(host_config)
    resolved = resolve_inputs(target, attachments)
    check_boundaries(host, None, resolved.input_roots)

    resolved_slug = resolve_privacy_repo_slug(resolved, repo_slug)
    classifiers, min_classifiers = _seats_for_slug(host, resolved_slug)
    if not host.privacy_check.is_prescan_only(resolved_slug):
        if not classifiers:
            raise ConfigError(
                "host.toml [privacy_check].classifier(s) or [panel].classifier(s) must be set for privacy-check"
            )
        preflight_seats = flatten_seat_chains(
            (*classifiers, *host.privacy_check.recheck_classifiers)
            if host.privacy_check.mode == "inline"
            else classifiers
        )
        preflight_runners(preflight_seats, host.runners, runner_override)

    spec, rules_digest = _policy_for_slug(host, resolved_slug)
    slug_key = resolved_slug or ""
    scrubber = initial_scrubber(host.harnesses)

    with freeze_workspace(
        resolved,
        staging_dir=host.limits.staging_dir,
        max_bytes=host.limits.max_bytes,
        defer_git_code=True,
        protected_paths=host.stage_protected_paths(),
    ) as ws:
        if host.runs_database is not None:
            runs_db = host.runs_database
            cached = _db_op(
                lambda: read_privacy_verdict(
                    runs_db, ws.input_id, rules_digest, slug_key
                )
            )
            if cached is not None:
                return _verdict_result(
                    host,
                    BUILTIN_PRIVACY_COMMAND,
                    cached,
                    spec=spec,
                    host_config=host_config,
                    scrubber=scrubber,
                )

        run_id = uuid.uuid4().hex
        raw_result, seats_used, verdict_stage = run_fast_privacy_stage(
            run_id,
            host,
            spec,
            ws,
            scrubber,
            classifiers,
            min_classifiers,
            repo_slug=resolved_slug,
            runner_override=runner_override,
        )
        result = scrub_result(raw_result, scrubber)
        winning_verdict: PrivacyVerdict | None = None
        if (
            result.status == "ok"
            and result.choice is not None
            and host.runs_database is not None
        ):
            runs_db = host.runs_database
            now = now_utc_iso()
            verdict = PrivacyVerdict(
                payload_hash=ws.input_id,
                rules_digest=rules_digest,
                repo_slug=slug_key,
                verdict_id=uuid.uuid4().hex[:16],
                stage=verdict_stage,
                choice=result.choice,
                reason=result.reason,
                run_id=run_id,
                created_at=now,
                updated_at=now,
            )
            stored = _db_op(lambda: save_privacy_verdict(runs_db, verdict, scrubber))
            if (
                stored.stage == "fast"
                and stored.choice != PRIVACY_PASS_CHOICE
                and host.privacy_check.recheck_classifiers
            ):
                save_recheck_snapshot(
                    runs_db,
                    stored.verdict_id,
                    resolved,
                    ws,
                    scrubber,
                )
                vid = stored.verdict_id
                current = _db_op(lambda: read_privacy_verdict_by_id(runs_db, vid))
                if current is not None:
                    stored = current
            if stored.stage == "recheck":
                delete_recheck_snapshot(runs_db, stored.verdict_id)
            if stored.run_id == run_id:
                result = replace(
                    result,
                    verdict_id=stored.verdict_id,
                    verdict_stage=stored.stage,
                    recheck_hint=_hint_if_eligible(
                        host,
                        stored.stage,
                        stored.choice,
                        stored.verdict_id,
                        host_config=host_config,
                        scrubber=scrubber,
                    ),
                )
            else:
                winning_verdict = stored

        return _archive_and_finalize(
            run_id,
            BUILTIN_PRIVACY_COMMAND,
            host,
            spec,
            ws,
            seats_used,
            scrubber,
            result,
            winning_verdict,
            host_config=host_config,
        )


def execute_privacy_recheck(
    target: ReviewTarget | None = None,
    *,
    verdict_id: str | None = None,
    repo_slug: str | None = None,
    host_config: Path | None = None,
    attachments: Mapping[str, AttachmentInput] | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
) -> ClassifyResult:
    """Re-judge a fast-blocked privacy-check payload once using stronger recheck seats."""
    atts = attachments or {}
    if (target is None) == (verdict_id is None):
        raise InputError("specify either target or verdict_id for privacy-recheck")
    if verdict_id is not None and (atts or repo_slug is not None):
        raise InputError("verdict_id cannot be combined with attachments or repo_slug")

    host = load_host_config(host_config)
    if host.runs_database is None:
        raise ConfigError(
            "privacy-recheck requires runs_database to be enabled in host.toml"
        )
    runs_db = host.runs_database
    recheck_seats = host.privacy_check.recheck_classifiers
    if not recheck_seats:
        raise ConfigError(
            "host.toml [privacy_check].recheck_classifier or recheck_classifiers must be set for privacy-recheck"
        )

    scrubber = initial_scrubber(host.harnesses)
    existing: PrivacyVerdict | None = None
    if verdict_id is not None:
        vid = verdict_id
        existing = _db_op(lambda: read_privacy_verdict_by_id(runs_db, vid))
        if existing is None:
            raise RefusalError(f"unknown privacy verdict {verdict_id!r}")
        resolved_slug: str | None = existing.repo_slug or None
        spec, rules_digest = _policy_for_slug(host, resolved_slug)
        if rules_digest != existing.rules_digest:
            raise RefusalError(
                "privacy rules changed since this verdict was recorded; retry the original operation"
            )
        if existing.stage == "recheck" or existing.choice == PRIVACY_PASS_CHOICE:
            return _verdict_result(
                host,
                BUILTIN_PRIVACY_RECHECK_COMMAND,
                existing,
                spec=spec,
                host_config=host_config,
                scrubber=scrubber,
            )
        loaded = load_recheck_snapshot(runs_db, existing.verdict_id)
        if loaded is None:
            raise InputError(
                f"recheck payload for verdict {verdict_id!r} is unavailable; pass --repo or --path to recheck"
            )
        snap_target, snap_atts = loaded
        _validate_privacy_target(snap_target)
        resolved = resolve_inputs(snap_target, snap_atts)
        snap_dir = snapshot_root(runs_db) / existing.verdict_id
        check_boundaries(
            host, None, resolved.input_roots, allowed_snapshot_dir=snap_dir
        )
    else:
        assert target is not None
        _validate_privacy_target(target)
        resolved = resolve_inputs(target, atts)
        check_boundaries(host, None, resolved.input_roots)
        resolved_slug = resolve_privacy_repo_slug(resolved, repo_slug)
        spec, rules_digest = _policy_for_slug(host, resolved_slug)

    preflight_runners(flatten_seat_chains(recheck_seats), host.runners, runner_override)
    slug_key = resolved_slug or ""

    with freeze_workspace(
        resolved,
        staging_dir=host.limits.staging_dir,
        max_bytes=host.limits.max_bytes,
        defer_git_code=True,
        protected_paths=host.stage_protected_paths(),
    ) as ws:
        if existing is not None:
            if ws.input_id != existing.payload_hash:
                raise RefusalError(
                    "input changed since the blocked verdict; retry the original operation"
                )
        else:
            existing = _db_op(
                lambda: read_privacy_verdict(
                    runs_db, ws.input_id, rules_digest, slug_key
                )
            )
            if existing is None:
                raise RefusalError(
                    "no blocked privacy-check verdict found for this input"
                )
            if existing.stage == "recheck" or existing.choice == PRIVACY_PASS_CHOICE:
                return _verdict_result(
                    host,
                    BUILTIN_PRIVACY_RECHECK_COMMAND,
                    existing,
                    spec=spec,
                    host_config=host_config,
                    scrubber=scrubber,
                )

        run_id = uuid.uuid4().hex
        raw_result, seats = run_sandbox_classify(
            run_id,
            BUILTIN_PRIVACY_RECHECK_COMMAND,
            host,
            spec,
            ws,
            scrubber,
            recheck_seats,
            host.privacy_check.min_recheck_classifiers,
            repo_slug=resolved_slug,
            runner_override=runner_override,
        )
        result = replace(
            scrub_result(raw_result, scrubber),
            command=BUILTIN_PRIVACY_RECHECK_COMMAND,
        )
        winning_verdict: PrivacyVerdict | None = None
        if result.status == "ok" and result.choice is not None:
            now = now_utc_iso()
            updated = PrivacyVerdict(
                payload_hash=existing.payload_hash,
                rules_digest=existing.rules_digest,
                repo_slug=existing.repo_slug,
                verdict_id=existing.verdict_id,
                stage="recheck",
                choice=result.choice,
                reason=result.reason,
                run_id=run_id,
                created_at=existing.created_at,
                updated_at=now,
            )
            stored = _db_op(lambda: save_privacy_verdict(runs_db, updated, scrubber))
            delete_recheck_snapshot(runs_db, stored.verdict_id)
            if stored.run_id == run_id:
                result = replace(
                    result,
                    verdict_id=stored.verdict_id,
                    verdict_stage=stored.stage,
                )
            else:
                winning_verdict = stored

        return _archive_and_finalize(
            run_id,
            BUILTIN_PRIVACY_RECHECK_COMMAND,
            host,
            spec,
            ws,
            seats,
            scrubber,
            result,
            winning_verdict,
            host_config=host_config,
        )
