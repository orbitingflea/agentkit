"""Workflow entry points, PREPARE pipeline, single-pass scrubbing, and archiving."""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, TypeAlias, TypeVar

from agentkit.agent import SecretScrubber
from agentkit.review import (
    DEFAULT_PROJECT_FILE,
    AttachmentInput,
    ClassifyResult,
    ConfigError,
    ConfigFileDigest,
    Finding,
    GitTarget,
    JudgedFinding,
    PathTarget,
    RefusalError,
    ReviewResult,
    ReviewTarget,
    RunnerFn,
    RunResult,
    SeatProfile,
    StepFailure,
    Vote,
    WorkflowKind,
)
from agentkit.review._config import (
    BUILTIN_PRIVACY_COMMAND,
    BUILTIN_PRIVACY_COMMANDS,
    DEFAULT_REVIEW_RULE,
    ClassifierSpec,
    CodeReviewSpec,
    HostConfig,
    ProjectConfig,
    ProjectSource,
    check_boundaries,
    collect_review_md,
    flatten_seat_chains,
    load_host_config,
    load_optional_project_config,
    load_project_config,
)
from agentkit.review._git import is_ancestor, resolve_commit
from agentkit.review._runner import initial_scrubber, preflight_runners
from agentkit.review._store import (
    RunRecord,
    now_utc_iso,
    read_latest_ok_review,
    read_run_outcome,
    save_run,
)
from agentkit.review._workflow.flows import _run_classify, _run_find_vote
from agentkit.review._workflow.seats import SeatRunner
from agentkit.review._workspace import (
    FrozenWorkspace,
    GitSource,
    ResolvedInputs,
    freeze_workspace,
    resolve_inputs,
)

_R = TypeVar("_R", ReviewResult, ClassifyResult)
_StepFn: TypeAlias = Callable[[str, FrozenWorkspace, SeatRunner], _R]
_PrepareStepFn: TypeAlias = Callable[
    [FrozenWorkspace], tuple[tuple[ConfigFileDigest, ...], _StepFn[_R]]
]
_Plan: TypeAlias = tuple[
    str,
    WorkflowKind,
    tuple[SeatProfile, ...],
    _PrepareStepFn[_R],
]


def _serialize_finding(
    item: JudgedFinding, *, include_duplicate_details: bool = False
) -> dict[str, object]:
    out: dict[str, object] = {
        "id": item.finding.id,
        "location": item.finding.location,
        "problem": item.finding.problem,
        "duplicates": [d.id for d in item.duplicates],
        "verdict": item.verdict,
        "blocking": item.blocking,
        "votes": [
            {"seat": v.seat, "verdict": v.verdict, "reason": v.reason}
            for v in item.votes
        ],
    }
    if include_duplicate_details and item.duplicates:
        out["duplicate_details"] = [
            {"id": d.id, "location": d.location, "problem": d.problem}
            for d in item.duplicates
        ]
    return out


def _serialize_outcome(
    result: RunResult, *, include_duplicate_details: bool = False
) -> dict[str, object]:
    out: dict[str, object] = {
        "run_id": result.run_id,
        "command": result.command,
        "input_id": result.input_id,
        "status": result.status,
    }
    if isinstance(result, ClassifyResult):
        out["choice"] = result.choice
        out["reason"] = result.reason
        out["ballots"] = dict(result.ballots)
        if result.verdict_id is not None:
            out["verdict_id"] = result.verdict_id
        if result.verdict_stage is not None:
            out["verdict_stage"] = result.verdict_stage
        if result.recheck_hint is not None:
            out["recheck_hint"] = result.recheck_hint
    else:
        out["findings"] = [
            _serialize_finding(f, include_duplicate_details=include_duplicate_details)
            for f in result.findings
        ]
        out["dropped"] = [
            _serialize_finding(f, include_duplicate_details=include_duplicate_details)
            for f in result.dropped
        ]
        if result.pull_request is not None:
            out["pull_request"] = result.pull_request
    out["step_failures"] = [
        {"stage": s.stage, "seat": s.seat, "error": s.error}
        for s in result.step_failures
    ]
    out["call_ids"] = list(result.call_ids)
    out["archive_error"] = result.archive_error
    if result.reminder is not None:
        out["reminder"] = result.reminder
    return out


def scrub_result(result: _R, scrubber: SecretScrubber) -> _R:
    """Apply SecretScrubber once across every text field of a RunResult."""
    scrub = scrubber.scrub_text
    failures = tuple(
        StepFailure(f.stage, f.seat, scrub(f.error)) for f in result.step_failures
    )
    archive_err = None if result.archive_error is None else scrub(result.archive_error)
    if isinstance(result, ClassifyResult):
        return replace(
            result,
            reason=scrub(result.reason),
            step_failures=failures,
            archive_error=archive_err,
            recheck_hint=(
                None if result.recheck_hint is None else scrub(result.recheck_hint)
            ),
            reminder=None if result.reminder is None else scrub(result.reminder),
        )

    def _scrub_finding(f: Finding) -> Finding:
        return replace(f, location=scrub(f.location), problem=scrub(f.problem))

    def _scrub_judged(jf: JudgedFinding) -> JudgedFinding:
        return replace(
            jf,
            finding=_scrub_finding(jf.finding),
            duplicates=tuple(_scrub_finding(d) for d in jf.duplicates),
            votes=tuple(Vote(v.seat, v.verdict, scrub(v.reason)) for v in jf.votes),
        )

    return replace(
        result,
        findings=tuple(_scrub_judged(jf) for jf in result.findings),
        dropped=tuple(_scrub_judged(jf) for jf in result.dropped),
        step_failures=failures,
        archive_error=archive_err,
        reminder=None if result.reminder is None else scrub(result.reminder),
    )


def _build_code_review_rules(
    spec: CodeReviewSpec,
    host: HostConfig,
    resolved: ResolvedInputs,
    ws: FrozenWorkspace,
    *,
    review_md_commit: str | None = None,
) -> tuple[str, tuple[ConfigFileDigest, ...]]:
    chunks: list[str] = [spec.rules_text or DEFAULT_REVIEW_RULE]
    rmd_files: tuple[ConfigFileDigest, ...] = ()
    if spec.review_md and isinstance(resolved.source, GitSource):
        rmd = collect_review_md(
            resolved.source.repo.git_dir,
            review_md_commit or resolved.source.base_commit,
            ws.changed_paths,
        )
        rmd_files = (
            ConfigFileDigest(
                "<review_md>",
                hashlib.sha256((rmd or "").encode("utf-8")).hexdigest(),
            ),
        )
        if rmd:
            chunks.append(rmd)
    if host.extra_rules:
        chunks.append(host.extra_rules)
    return "\n\n".join(chunks), rmd_files


def _deserialize_finding(raw: Mapping[str, Any]) -> JudgedFinding:
    finding = Finding(
        id=str(raw["id"]),
        location=str(raw["location"]),
        problem=str(raw["problem"]),
    )
    if "duplicate_details" in raw:
        duplicates = tuple(
            Finding(str(d["id"]), str(d["location"]), str(d["problem"]))
            for d in raw["duplicate_details"]
        )
    else:
        duplicates = tuple(
            Finding(str(did), "", "") for did in raw.get("duplicates", ())
        )
    votes = tuple(
        Vote(str(v["seat"]), str(v["verdict"]), str(v["reason"]))
        for v in raw.get("votes", ())
    )
    return JudgedFinding(
        finding=finding,
        duplicates=duplicates,
        votes=votes,
        verdict=str(raw["verdict"]),
        blocking=bool(raw["blocking"]),
    )


def _deserialize_review(out: Mapping[str, Any]) -> ReviewResult:
    return ReviewResult(
        run_id=out["run_id"],
        command=out["command"],
        input_id=out["input_id"],
        status="ok",
        findings=tuple(_deserialize_finding(f) for f in out["findings"]),
        dropped=tuple(_deserialize_finding(f) for f in out["dropped"]),
        step_failures=tuple(
            StepFailure(s["stage"], s["seat"], s["error"]) for s in out["step_failures"]
        ),
        call_ids=(),
        archive_error=None,
        reminder=out.get("reminder"),
        pull_request=out.get("pull_request"),
    )


def read_pr_review(db_path: Path, run_id: str) -> ReviewResult | None:
    """Return the complete saved pull request review with this run ID, if any."""
    try:
        outcome = read_run_outcome(db_path, run_id)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        raise ConfigError(f"runs_database: {type(exc).__name__}: {exc}") from exc
    if outcome is None or "pull_request" not in outcome or outcome["status"] != "ok":
        return None
    return _deserialize_review(outcome)


def _archive_run(
    run_id: str,
    command: str,
    workflow: WorkflowKind,
    host: HostConfig,
    config_files: tuple[ConfigFileDigest, ...],
    ws: FrozenWorkspace,
    seats: SeatRunner | None,
    scrubber: SecretScrubber,
    result: RunResult,
) -> str | None:
    errors = list(seats.archive_errors) if seats is not None else []
    pre_error = "; ".join(dict.fromkeys(errors)) if errors else None
    if host.runs_database is not None:
        stored = (
            result if pre_error is None else replace(result, archive_error=pre_error)
        )
        run_rec = RunRecord(
            run_id=run_id,
            written=now_utc_iso(),
            command=command,
            workflow=workflow,
            loader=ws.loader,
            input_id=ws.input_id,
            base_commit=ws.base_commit,
            diff_base=ws.diff_base,
            head_commit=ws.head_commit,
            commits=ws.commits,
            changed_paths=ws.changed_paths,
            diff_bytes=ws.diff_bytes,
            attachments=ws.attachment_digests,
            config_files=tuple(dict.fromkeys(config_files)),
            call_ids=tuple(seats.call_ids) if seats is not None else (),
            outcome=_serialize_outcome(stored, include_duplicate_details=True),
        )
        try:
            save_run(host.runs_database, run_rec, scrubber)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            errors.append(f"runs_database: {type(exc).__name__}: {exc}")
    return "; ".join(dict.fromkeys(errors)) if errors else None


def _effective_project(
    target: ReviewTarget,
    resolved: ResolvedInputs,
    config_file: Path | None,
    *,
    defaults: ProjectConfig,
    has_host_default: bool,
) -> ProjectConfig:
    if config_file is not None:
        return load_project_config(config_file, defaults=defaults)
    if isinstance(target, PathTarget):
        if target.project_file is None:
            if not has_host_default:
                raise ConfigError(
                    "PathTarget requires project_file (or config_file) when host.toml does not define a default"
                )
            return defaults
        return load_project_config(target.project_file, defaults=defaults)
    assert isinstance(resolved.source, GitSource)
    source = ProjectSource(
        git_dir=resolved.source.repo.git_dir,
        base_commit=resolved.source.base_commit,
        project_file=target.project_file,
        config_ref=target.config_ref,
    )
    if target.project_file == PurePosixPath(DEFAULT_PROJECT_FILE):
        return load_optional_project_config(source, defaults=defaults) or defaults
    return load_project_config(source, defaults=defaults)


def _execute(
    target: ReviewTarget,
    *,
    host_config: Path | None,
    attachments: Mapping[str, AttachmentInput],
    runner_override: Mapping[str, RunnerFn] | None,
    build_plan: Callable[[HostConfig, ProjectConfig, ResolvedInputs], _Plan[_R]],
    has_host_default: Callable[[HostConfig], bool],
    config_file: Path | None = None,
    load_project: bool = True,
    load_cached: (
        Callable[
            [HostConfig, FrozenWorkspace, tuple[ConfigFileDigest, ...], SecretScrubber],
            _R | None,
        ]
        | None
    ) = None,
) -> _R:
    host = load_host_config(host_config)
    resolved = resolve_inputs(target, attachments)
    defaults = ProjectConfig(host.code_review, host.classifiers)
    project = (
        _effective_project(
            target,
            resolved,
            config_file,
            defaults=defaults,
            has_host_default=has_host_default(host),
        )
        if load_project
        else defaults
    )
    check_boundaries(host, project, resolved.input_roots)
    command, workflow, seats_used, prepare_step = build_plan(host, project, resolved)
    preflight_runners(seats_used, host.runners, runner_override)
    scrubber = initial_scrubber(host.harnesses)
    with freeze_workspace(
        resolved,
        staging_dir=host.limits.staging_dir,
        max_bytes=host.limits.max_bytes,
        defer_git_code=True,
        protected_paths=(*host.stage_protected_paths(), *project.host_paths),
    ) as ws:
        config_files, run_step = prepare_step(ws)
        if load_cached is not None:
            cached = load_cached(host, ws, config_files, scrubber)
            if cached is not None:
                return scrub_result(cached, scrubber)

        run_id = uuid.uuid4().hex
        with SeatRunner(run_id, command, host, ws, scrubber, runner_override) as seats:
            raw_result = run_step(run_id, ws, seats)
        result = scrub_result(raw_result, scrubber)
        archive_error = _archive_run(
            run_id,
            command,
            workflow,
            host,
            config_files,
            ws,
            seats,
            scrubber,
            result,
        )
        if archive_error is None:
            return result
        return replace(result, archive_error=scrubber.scrub_text(archive_error))


def _classify_plan(
    spec: ClassifierSpec,
    host: HostConfig,
    config_files: tuple[ConfigFileDigest, ...],
) -> _Plan[ClassifyResult]:
    if not host.panel.classifiers:
        raise ConfigError(
            "host.toml [panel].classifier or [panel].classifiers must be set for classify runs"
        )
    return (
        spec.name,
        "classify",
        flatten_seat_chains(host.panel.classifiers),
        lambda _ws: (
            config_files,
            lambda run_id, ws, seats: _run_classify(
                run_id,
                spec,
                ws,
                seats,
                host.panel.classifiers,
                min_classifiers=host.panel.min_classifiers,
            ).result,
        ),
    )


def execute_review(
    target: ReviewTarget,
    *,
    host_config: Path | None,
    attachments: Mapping[str, AttachmentInput],
    runner_override: Mapping[str, RunnerFn] | None = None,
    config_file: Path | None = None,
    reuse_cached_ok: bool = False,
    pull_request: str | None = None,
) -> ReviewResult:
    def _plan(
        host: HostConfig, project: ProjectConfig, resolved: ResolvedInputs
    ) -> _Plan[ReviewResult]:
        spec = project.code_review
        if spec is None:
            raise RefusalError(
                "neither host.toml nor project config defines [code_review]"
            )
        if not host.panel.finders:
            raise ConfigError(
                "host.toml [panel].finders must list at least one profile"
            )
        if not host.panel.voters:
            raise ConfigError("host.toml [panel].voters must list at least one profile")
        rmd_commit = project.config_commit
        if (
            rmd_commit is None
            and isinstance(target, GitTarget)
            and target.config_ref is not None
            and isinstance(resolved.source, GitSource)
        ):
            rmd_commit = resolve_commit(resolved.source.repo.git_dir, target.config_ref)
            if not is_ancestor(
                resolved.source.repo.git_dir, rmd_commit, resolved.source.base_commit
            ):
                raise RefusalError(
                    f"config commit {rmd_commit} is not an ancestor of base {resolved.source.base_commit}"
                )
        base_config_files = (
            *project.files_read,
            *spec.rules_files,
            *host.files_read,
            *host.extra_rules_files,
        )

        def _prepare(
            ws: FrozenWorkspace,
        ) -> tuple[tuple[ConfigFileDigest, ...], _StepFn[ReviewResult]]:
            rules_text, rmd_files = _build_code_review_rules(
                spec, host, resolved, ws, review_md_commit=rmd_commit
            )
            return (
                (*base_config_files, *rmd_files),
                lambda run_id, ws, seats: replace(
                    _run_find_vote(run_id, spec, rules_text, ws, seats, host),
                    pull_request=pull_request,
                ),
            )

        return (
            "code-review",
            "find-dedupe-vote",
            (
                *flatten_seat_chains(host.panel.finders),
                *host.panel.dedupers,
                *flatten_seat_chains(host.panel.voters),
            ),
            _prepare,
        )

    def _load_cached(
        host: HostConfig,
        ws: FrozenWorkspace,
        config_files: tuple[ConfigFileDigest, ...],
        scrubber: SecretScrubber,
    ) -> ReviewResult | None:
        if host.runs_database is None:
            return None
        expected_cfg = tuple(
            ConfigFileDigest(scrubber.scrub_text(f.path), f.sha256)
            for f in dict.fromkeys(config_files)
        )
        try:
            cached = read_latest_ok_review(
                host.runs_database, ws.input_id, expected_cfg
            )
        except (OSError, RuntimeError, ValueError, sqlite3.Error):
            return None
        return None if cached is None else _deserialize_review(cached.outcome)

    return _execute(
        target,
        host_config=host_config,
        attachments=attachments,
        config_file=config_file,
        has_host_default=lambda h: h.code_review is not None,
        runner_override=runner_override,
        build_plan=_plan,
        load_cached=_load_cached if reuse_cached_ok else None,
    )


def execute_classify(
    name: str,
    target: ReviewTarget,
    *,
    host_config: Path | None,
    attachments: Mapping[str, AttachmentInput],
    runner_override: Mapping[str, RunnerFn] | None = None,
    config_file: Path | None = None,
    host_only: bool = False,
    tie_priority: frozenset[str] = frozenset(),
    addendum: str | None = None,
) -> ClassifyResult:
    if name in BUILTIN_PRIVACY_COMMANDS:
        raise RefusalError(
            f"{name!r} is host-owned; use {BUILTIN_PRIVACY_COMMAND} instead"
        )

    def _plan(
        host: HostConfig, project: ProjectConfig, _resolved: ResolvedInputs
    ) -> _Plan[ClassifyResult]:
        spec = project.classifiers.get(name)
        if spec is None:
            raise RefusalError(f"unknown classifier {name!r}")
        if tie_priority:
            spec = replace(spec, tie_priority=tie_priority)
        if addendum is not None:
            spec = replace(spec, question=f"{spec.question}\n\n{addendum}")
        return _classify_plan(
            spec, host, (*project.files_read, *spec.rules_files, *host.files_read)
        )

    return _execute(
        target,
        host_config=host_config,
        attachments=attachments,
        config_file=None if host_only else config_file,
        load_project=not host_only,
        has_host_default=lambda h: name in h.classifiers,
        runner_override=runner_override,
        build_plan=_plan,
    )
