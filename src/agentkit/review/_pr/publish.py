"""Deterministic PR auto-publisher with ownership policy, live state routing, idempotency, and 1-shot redaction."""

from __future__ import annotations

import sqlite3
import tempfile
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from agentkit.agent import SecretScrubber
from agentkit.review import (
    AgentKitReviewError,
    GitTarget,
    InputError,
    JudgedFinding,
    PathTarget,
    ReviewResult,
    RunnerFn,
)
from agentkit.review._config import (
    PRIVACY_PASS_CHOICE,
    HostConfig,
    load_host_config,
)
from agentkit.review._git import discover_repo, merge_base, parse_repo_slug, run_git
from agentkit.review._pr.format import (
    PublishCandidate,
    finding_fingerprint,
    parse_diff_right_lines,
    render_candidate,
    summarize_publish,
)
from agentkit.review._pr.github import GitHubClient
from agentkit.review._pr.models import (
    InlineCommentUnsupportedError,
    PrivacyGateBlockedError,
    PrMetadata,
    PrPublishSummary,
    PrRef,
    PublishedItem,
    PublishItemStatus,
    PublishSummaryStatus,
)
from agentkit.review._pr.redact import redact_finding
from agentkit.review._store import (
    PrPublication,
    PublicationStatus,
    now_utc_iso,
    read_pr_publication,
    read_privacy_verdict,
    save_pr_publication,
)
from agentkit.review._workflow.privacy import _policy_for_slug, execute_privacy_check

_DB_ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error)
_PublishOutcome = tuple[
    PrMetadata,
    Mapping[str, PublishedItem],
    PrPublishSummary,
    tuple[str, ...],
    tuple[str, ...],
]


def _compute_pr_diff_hunks(
    repo: Path, base_rev: str, head_rev: str
) -> dict[str, tuple[frozenset[int], ...]]:
    info = discover_repo(repo)
    try:
        dbase = merge_base(info.git_dir, base_rev, head_rev)
        proc = run_git(
            info.git_dir,
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--unified=3",
            dbase,
            head_rev,
            "--",
            check=False,
        )
    except AgentKitReviewError:
        return {}
    if proc.returncode != 0:
        return {}
    return parse_diff_right_lines(proc.stdout.decode("utf-8", "replace"))


@dataclass(frozen=True, slots=True)
class _PrivacyPolicyState:
    host: HostConfig
    repo_slug: str
    rules_digest: str


@dataclass(frozen=True, slots=True)
class _PrefetchedPrivacyCheck:
    passed: bool
    retryable: bool
    reason: str
    call_ids: tuple[str, ...]
    status_ok: bool
    input_id: str | None
    rules_digest: str | None
    repo_slug: str
    runs_database: Path | None


def _load_privacy_policy(
    host_config: Path | None, repo_slug: str
) -> _PrivacyPolicyState:
    live_host = load_host_config(host_config)
    try:
        resolved_slug = parse_repo_slug(repo_slug)
    except ValueError as exc:
        raise InputError(f"invalid repo_slug: {exc}") from exc
    _, rules_digest = _policy_for_slug(live_host, resolved_slug)
    return _PrivacyPolicyState(
        host=live_host,
        repo_slug=resolved_slug,
        rules_digest=rules_digest,
    )


def _run_finding_privacy_check(
    payload_text: str,
    *,
    repo_slug: str,
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
    seat_semaphore: threading.Semaphore | None = None,
) -> tuple[bool, bool, str, tuple[str, ...], bool, str | None]:
    """Return (passed, retryable_privacy_block, reason, call_ids, status_ok, input_id)."""
    with tempfile.TemporaryDirectory(prefix="agentkit-review-pr-priv-") as tmp_dir:
        payload_file = Path(tmp_dir) / "finding.md"
        payload_file.write_text(payload_text, encoding="utf-8")
        try:
            res = execute_privacy_check(
                PathTarget(path=payload_file),
                host_config=host_config,
                attachments={},
                runner_override=runner_override,
                repo_slug=repo_slug,
                seat_semaphore=seat_semaphore,
            )
        except AgentKitReviewError as exc:
            return False, False, f"privacy-check unavailable: {exc}", (), False, None
    if res.status == "ok" and res.choice == PRIVACY_PASS_CHOICE:
        return True, False, "", res.call_ids, True, res.input_id
    if res.status == "ok":
        return (
            False,
            True,
            res.reason or "blocked by privacy policy",
            res.call_ids,
            True,
            res.input_id,
        )
    return (
        False,
        False,
        f"privacy-check {res.status}: {res.reason}",
        res.call_ids,
        False,
        res.input_id,
    )


def _check_finding_privacy(
    payload_text: str,
    *,
    repo_slug: str,
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
) -> tuple[bool, bool, str, tuple[str, ...]]:
    """Return (passed, retryable_privacy_block, reason, call_ids)."""
    passed, retryable, reason, call_ids, _, _ = _run_finding_privacy_check(
        payload_text,
        repo_slug=repo_slug,
        host_config=host_config,
        runner_override=runner_override,
    )
    return passed, retryable, reason, call_ids


def _prefetch_initial_privacy_checks(
    findings: Sequence[JudgedFinding],
    *,
    live_pr: PrMetadata,
    diff_hunks: Mapping[str, Sequence[frozenset[int]]],
    host: HostConfig,
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
) -> dict[str, _PrefetchedPrivacyCheck]:
    """Run deduplicated initial per-finding privacy checks with total concurrency bounded by max_parallel."""
    if len(findings) <= 1:
        return {}
    try:
        pre_policy = _load_privacy_policy(host_config, live_pr.repo_slug)
    except AgentKitReviewError:
        return {}

    budget = max(1, min(host.limits.max_parallel, pre_policy.host.limits.max_parallel))
    if budget <= 1:
        return {}

    unique_payloads: list[str] = []
    seen_payloads: set[str] = set()
    candidate_count = 0
    for jf in findings:
        fkey = finding_fingerprint(jf.finding.location, jf.finding.problem)
        if host.runs_database is not None:
            try:
                existing = read_pr_publication(
                    host.runs_database, live_pr.repo_slug, live_pr.number, fkey
                )
            except _DB_ERRORS:
                continue
            if existing is not None and existing.status == "published":
                continue
        candidate_count += 1
        cand = render_candidate(
            live_pr.state,
            live_pr.number,
            jf.verdict,
            jf.finding.location,
            jf.finding.problem,
            diff_hunks,
            force_fallback=False,
        )
        if cand.privacy_payload not in seen_payloads:
            seen_payloads.add(cand.privacy_payload)
            unique_payloads.append(cand.privacy_payload)

    if not unique_payloads or candidate_count <= 1:
        return {}

    def _run_one(
        payload_text: str, seat_semaphore: threading.Semaphore | None
    ) -> _PrefetchedPrivacyCheck:
        passed, retryable, reason, call_ids, status_ok, input_id = (
            _run_finding_privacy_check(
                payload_text,
                repo_slug=live_pr.repo_slug,
                host_config=host_config,
                runner_override=runner_override,
                seat_semaphore=seat_semaphore,
            )
        )
        effective_digest: str | None = pre_policy.rules_digest
        effective_db: Path | None = pre_policy.host.runs_database
        try:
            post_policy = _load_privacy_policy(host_config, live_pr.repo_slug)
            if (
                post_policy.repo_slug != pre_policy.repo_slug
                or post_policy.rules_digest != pre_policy.rules_digest
                or post_policy.host.runs_database != pre_policy.host.runs_database
            ):
                effective_digest = None
                effective_db = None
        except AgentKitReviewError:
            effective_digest = None
            effective_db = None
        return _PrefetchedPrivacyCheck(
            passed=passed,
            retryable=retryable,
            reason=reason,
            call_ids=call_ids,
            status_ok=status_ok,
            input_id=input_id,
            rules_digest=effective_digest,
            repo_slug=pre_policy.repo_slug,
            runs_database=effective_db,
        )

    if len(unique_payloads) == 1:
        only = unique_payloads[0]
        return {only: _run_one(only, None)}

    seat_semaphore = threading.Semaphore(budget)
    outer_workers = min(len(unique_payloads), budget)
    results: dict[str, _PrefetchedPrivacyCheck] = {}
    pool = ThreadPoolExecutor(max_workers=outer_workers)
    try:
        futures = [
            (payload, pool.submit(_run_one, payload, seat_semaphore))
            for payload in unique_payloads
        ]
        for payload, fut in futures:
            results[payload] = fut.result()
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return results


def _resolve_prefetched_privacy(
    payload_text: str,
    prefetched: _PrefetchedPrivacyCheck,
    *,
    repo_slug: str,
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
    consumed_prefetch_calls: set[str],
) -> tuple[bool, bool, str, tuple[str, ...]]:
    """Re-validate a prefetched verdict against live policy and stored runs.sqlite verdicts."""
    pre_calls = () if payload_text in consumed_prefetch_calls else prefetched.call_ids
    consumed_prefetch_calls.add(payload_text)

    try:
        live_policy = _load_privacy_policy(host_config, repo_slug)
    except AgentKitReviewError as exc:
        return False, False, f"privacy-check unavailable: {exc}", pre_calls

    policy_matches = (
        prefetched.rules_digest is not None
        and live_policy.repo_slug == prefetched.repo_slug
        and live_policy.rules_digest == prefetched.rules_digest
        and live_policy.host.runs_database == prefetched.runs_database
    )
    if not policy_matches:
        passed, retryable, reason, fresh_calls = _check_finding_privacy(
            payload_text,
            repo_slug=repo_slug,
            host_config=host_config,
            runner_override=runner_override,
        )
        return passed, retryable, reason, (*pre_calls, *fresh_calls)

    runs_db = live_policy.host.runs_database
    if runs_db is not None:
        if prefetched.input_id is not None:
            try:
                stored = read_privacy_verdict(
                    runs_db,
                    prefetched.input_id,
                    live_policy.rules_digest,
                    live_policy.repo_slug,
                )
            except _DB_ERRORS as exc:
                return (
                    False,
                    False,
                    f"privacy-check unavailable: runs_database: {type(exc).__name__}: {exc}",
                    pre_calls,
                )
            if stored is not None:
                if stored.choice == PRIVACY_PASS_CHOICE:
                    return True, False, "", pre_calls
                return (
                    False,
                    True,
                    stored.reason or "blocked by privacy policy",
                    pre_calls,
                )
            if prefetched.status_ok:
                passed, retryable, reason, fresh_calls = _check_finding_privacy(
                    payload_text,
                    repo_slug=repo_slug,
                    host_config=host_config,
                    runner_override=runner_override,
                )
                return passed, retryable, reason, (*pre_calls, *fresh_calls)
        return prefetched.passed, prefetched.retryable, prefetched.reason, pre_calls

    return prefetched.passed, prefetched.retryable, prefetched.reason, pre_calls


def _publish_one_finding(
    jf: JudgedFinding,
    *,
    live_pr: PrMetadata,
    ref: PrRef,
    target: GitTarget,
    diff_hunks: Mapping[str, Sequence[frozenset[int]]],
    host: HostConfig,
    host_config: Path | None,
    github: GitHubClient,
    scrubber: SecretScrubber,
    runner_override: Mapping[str, RunnerFn] | None,
    run_id: str,
    extra_call_ids: list[str],
    db_errors: list[str],
    prefetched_privacy: Mapping[str, _PrefetchedPrivacyCheck] = MappingProxyType({}),
    consumed_prefetch_calls: set[str] | None = None,
) -> PublishedItem:
    fkey = finding_fingerprint(jf.finding.location, jf.finding.problem)
    if host.runs_database is not None:
        try:
            existing = read_pr_publication(
                host.runs_database, live_pr.repo_slug, live_pr.number, fkey
            )
        except _DB_ERRORS as exc:
            msg = f"runs_database: {type(exc).__name__}: {exc}"
            db_errors.append(msg)
            return PublishedItem(
                status="failed",
                kind="none",
                reason=msg,
            )
        if existing is not None and existing.status == "published":
            return PublishedItem(
                status="skipped_duplicate",
                kind=existing.kind,
                url=existing.remote_url,
                redacted=existing.redacted,
                reason="already_published",
            )

    cur_loc = jf.finding.location
    cur_prob = jf.finding.problem
    redaction_tried = False
    redacted = False
    force_fallback = False

    def _finish(
        status: PublicationStatus,
        cand: PublishCandidate,
        *,
        remote_id: str | None = None,
        remote_url: str | None = None,
        privacy_reason: str = "",
        error: str = "",
    ) -> PublishedItem:
        stored: PrPublication | None = None
        if host.runs_database is not None:
            now = now_utc_iso()
            pub = PrPublication(
                repo_slug=live_pr.repo_slug,
                pr_number=live_pr.number,
                finding_key=fkey,
                status=status,
                kind=cand.kind,
                verdict=jf.verdict,
                location=cur_loc,
                problem=cur_prob,
                published_body=cand.privacy_payload,
                remote_id=remote_id,
                remote_url=remote_url,
                redacted=redacted,
                privacy_reason=privacy_reason,
                error=error,
                run_id=run_id,
                head_sha=target.head,
                created_at=now,
                updated_at=now,
            )
            try:
                stored = save_pr_publication(host.runs_database, pub, scrubber)
            except _DB_ERRORS as exc:
                db_errors.append(f"runs_database: {type(exc).__name__}: {exc}")
        if stored is not None and status == "published":
            return PublishedItem(
                status=status,
                kind=stored.kind,
                url=stored.remote_url,
                redacted=stored.redacted,
                reason=privacy_reason or error,
            )
        return PublishedItem(
            status=status,
            kind=cand.kind,
            url=remote_url,
            redacted=redacted,
            reason=privacy_reason or error,
        )

    def _on_privacy_block(cand: PublishCandidate, reason: str) -> PublishedItem | None:
        nonlocal cur_loc, cur_prob, redaction_tried, redacted
        if redaction_tried:
            return _finish("blocked_privacy", cand, privacy_reason=reason)
        redaction_tried = True
        try:
            rewritten, r_calls, r_err = redact_finding(
                target,
                location=cur_loc,
                problem=cur_prob,
                privacy_reason=reason,
                host=host,
                scrubber=scrubber,
                runner_override=runner_override,
            )
        except (AgentKitReviewError, OSError, RuntimeError) as exc:
            rewritten, r_calls, r_err = None, (), str(exc) or type(exc).__name__
        extra_call_ids.extend(r_calls)
        if rewritten is None:
            return _finish(
                "blocked_privacy",
                cand,
                privacy_reason=f"{reason}; redaction failed: {r_err}",
            )
        cur_loc, cur_prob = rewritten
        redacted = True
        return None

    while True:
        cand = render_candidate(
            live_pr.state,
            live_pr.number,
            jf.verdict,
            cur_loc,
            cur_prob,
            diff_hunks,
            force_fallback=force_fallback,
        )
        prefetched = (
            prefetched_privacy.get(cand.privacy_payload)
            if not redaction_tried and not force_fallback
            else None
        )
        if prefetched is not None:
            passed, retryable, p_reason, p_calls = _resolve_prefetched_privacy(
                cand.privacy_payload,
                prefetched,
                repo_slug=live_pr.repo_slug,
                host_config=host_config,
                runner_override=runner_override,
                consumed_prefetch_calls=(
                    consumed_prefetch_calls
                    if consumed_prefetch_calls is not None
                    else set()
                ),
            )
        else:
            passed, retryable, p_reason, p_calls = _check_finding_privacy(
                cand.privacy_payload,
                repo_slug=live_pr.repo_slug,
                host_config=host_config,
                runner_override=runner_override,
            )
        extra_call_ids.extend(p_calls)
        if not passed:
            if not retryable:
                return _finish("failed", cand, error=p_reason)
            blocked = _on_privacy_block(cand, p_reason)
            if blocked is None:
                continue
            return blocked

        try:
            if cand.kind == "review_comment":
                assert cand.inline_target is not None
                path, line, start_line = cand.inline_target
                remote_id, remote_url = github.create_review_comment(
                    ref,
                    commit_id=target.head,
                    path=path,
                    line=line,
                    start_line=start_line,
                    body=cand.body,
                )
            elif cand.kind == "issue_comment":
                remote_id, remote_url = github.create_issue_comment(ref, body=cand.body)
            else:
                labels = (jf.verdict,) if jf.verdict.strip() else ()
                remote_id, remote_url = github.create_issue(
                    ref, title=cand.title, body=cand.body, labels=labels
                )
        except InlineCommentUnsupportedError:
            force_fallback = True
            continue
        except PrivacyGateBlockedError as exc:
            blocked = _on_privacy_block(cand, str(exc) or "blocked by privacy gate")
            if blocked is None:
                continue
            return blocked
        except (AgentKitReviewError, OSError, RuntimeError) as exc:
            return _finish("failed", cand, error=str(exc) or type(exc).__name__)

        return _finish("published", cand, remote_id=remote_id, remote_url=remote_url)


def publish_pr_findings(
    pr: PrMetadata,
    review_result: ReviewResult,
    *,
    target: GitTarget,
    pr_diff_base: str,
    host: HostConfig,
    host_config: Path | None,
    github: GitHubClient,
    scrubber: SecretScrubber,
    runner_override: Mapping[str, RunnerFn] | None = None,
) -> _PublishOutcome:
    """Check policy and live PR state, then deterministically publish kept findings."""
    findings = review_result.findings
    pr_tag = f"{pr.repo_slug}#{pr.number}"

    def _uniform(
        meta: PrMetadata,
        *,
        eligible: bool,
        policy_reason: str,
        summary_status: PublishSummaryStatus,
        message: str,
        item_status: PublishItemStatus = "not_published",
        item_reason: str = "",
        failed_count: int = 0,
    ) -> _PublishOutcome:
        items = MappingProxyType(
            {
                jf.finding.id: PublishedItem(
                    status=item_status,
                    kind="none",
                    reason=item_reason,
                )
                for jf in findings
            }
        )
        return (
            meta,
            items,
            PrPublishSummary(
                eligible=eligible,
                policy_reason=policy_reason,
                pr_state=meta.state,
                status=summary_status,
                failed_count=failed_count,
                message=message,
            ),
            (),
            (),
        )

    if review_result.status != "ok":
        return _uniform(
            pr,
            eligible=False,
            policy_reason="review_incomplete",
            summary_status="skipped_review_incomplete",
            item_reason="review_incomplete",
            message=f"Review status is {review_result.status}; nothing published for {pr_tag}.",
        )

    viewer_loaded = False
    viewer: str | None = None

    def _policy_check(meta: PrMetadata) -> tuple[str, _PublishOutcome | None]:
        nonlocal viewer_loaded, viewer
        tag = f"{meta.repo_slug}#{meta.number}"
        if host.pr_publish.needs_viewer_login(meta.repo_slug) and not viewer_loaded:
            try:
                viewer = github.viewer_login()
            except (AgentKitReviewError, OSError, RuntimeError) as exc:
                if not findings:
                    return "viewer_login_failed", _uniform(
                        meta,
                        eligible=False,
                        policy_reason="viewer_login_failed",
                        summary_status="nothing_to_publish",
                        message=f"No findings to publish for {tag} (could not determine GitHub user: {exc}).",
                    )
                return "viewer_login_failed", _uniform(
                    meta,
                    eligible=False,
                    policy_reason="viewer_login_failed",
                    summary_status="failed",
                    item_status="failed",
                    item_reason=f"failed to resolve GitHub user: {exc}",
                    failed_count=len(findings),
                    message=f"Could not resolve authenticated GitHub user for {tag}: {exc}",
                )
            viewer_loaded = True
        eligible, reason = host.pr_publish.check_repo(
            meta.repo_slug, viewer_login=viewer
        )
        if eligible:
            return reason, None
        if findings:
            why = (
                "this repository is on the auto-publish denylist"
                if reason == "repo_denied"
                else "this is an external repository"
            )
            msg = (
                f"Found {len(findings)} issue(s), not published to {tag} because "
                f"{why} ({reason}). Decide how to handle them according to "
                "the user's instructions and workflow."
            )
        else:
            msg = f"No issues found for {tag}; auto-publish is disabled for this repository ({reason})."
        skip = _uniform(
            meta,
            eligible=False,
            policy_reason=reason,
            summary_status=(
                "skipped_denied" if reason == "repo_denied" else "skipped_external"
            ),
            item_reason=reason,
            message=msg,
        )
        return reason, skip

    policy_reason, skipped = _policy_check(pr)
    if skipped is not None:
        return skipped

    ref = PrRef(pr.repo_slug, pr.number)
    try:
        live_pr = github.get_pr(ref)
    except (AgentKitReviewError, OSError, RuntimeError) as exc:
        if findings:
            return _uniform(
                pr,
                eligible=True,
                policy_reason=policy_reason,
                summary_status="failed",
                item_status="failed",
                item_reason=f"failed to refresh PR state: {exc}",
                failed_count=len(findings),
                message=f"Could not refresh PR {pr_tag} before publishing: {exc}",
            )
        live_pr = pr

    if live_pr.repo_slug != pr.repo_slug:
        policy_reason, skipped = _policy_check(live_pr)
        if skipped is not None:
            return skipped
        ref = PrRef(live_pr.repo_slug, live_pr.number)
        pr_tag = f"{live_pr.repo_slug}#{live_pr.number}"

    if live_pr.state == "closed":
        return _uniform(
            live_pr,
            eligible=True,
            policy_reason=policy_reason,
            summary_status="skipped_closed",
            item_reason="pr_closed",
            message=f"Skipped publishing {len(findings)} finding(s) because PR {pr_tag} is closed without merge.",
        )

    if live_pr.head_sha.lower() != target.head.lower():
        return _uniform(
            live_pr,
            eligible=True,
            policy_reason=policy_reason,
            summary_status="skipped_stale",
            item_reason="pr_head_changed",
            message=(
                f"Skipped publishing {len(findings)} finding(s) because PR "
                f"{pr_tag} head changed during review "
                f"({target.head[:12]} -> {live_pr.head_sha[:12]})."
            ),
        )

    if not findings:
        return _uniform(
            live_pr,
            eligible=True,
            policy_reason=policy_reason,
            summary_status="nothing_to_publish",
            message=f"No findings to publish for {pr_tag}.",
        )

    diff_hunks = (
        _compute_pr_diff_hunks(target.repo, pr_diff_base, target.head)
        if live_pr.state == "open"
        else {}
    )
    prefetched_privacy = _prefetch_initial_privacy_checks(
        findings,
        live_pr=live_pr,
        diff_hunks=diff_hunks,
        host=host,
        host_config=host_config,
        runner_override=runner_override,
    )
    consumed_prefetch_calls: set[str] = set()
    extra_call_ids: list[str] = []
    db_errors: list[str] = []
    pub_map = {
        jf.finding.id: _publish_one_finding(
            jf,
            live_pr=live_pr,
            ref=ref,
            target=target,
            diff_hunks=diff_hunks,
            host=host,
            host_config=host_config,
            github=github,
            scrubber=scrubber,
            runner_override=runner_override,
            run_id=review_result.run_id,
            extra_call_ids=extra_call_ids,
            db_errors=db_errors,
            prefetched_privacy=prefetched_privacy,
            consumed_prefetch_calls=consumed_prefetch_calls,
        )
        for jf in findings
    }
    for payload_text, outcome in prefetched_privacy.items():
        if payload_text not in consumed_prefetch_calls:
            extra_call_ids.extend(outcome.call_ids)

    summary = summarize_publish(
        live_pr,
        policy_reason,
        list(pub_map.values()),
        recorded_locally=host.runs_database is not None,
    )
    return (
        live_pr,
        MappingProxyType(pub_map),
        summary,
        tuple(extra_call_ids),
        tuple(dict.fromkeys(db_errors)),
    )
