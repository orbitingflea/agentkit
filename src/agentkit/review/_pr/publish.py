"""Deterministic PR auto-publisher with ownership policy, live state routing, idempotency, and 1-shot redaction."""

from __future__ import annotations

import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from agentkit.agent import SecretScrubber
from agentkit.review import (
    AgentKitReviewError,
    GitTarget,
    JudgedFinding,
    PathTarget,
    ReviewResult,
    RunnerFn,
)
from agentkit.review._config import PRIVACY_PASS_CHOICE, HostConfig
from agentkit.review._git import discover_repo, merge_base, run_git
from agentkit.review._pr.format import (
    finding_fingerprint,
    format_inline_comment,
    format_issue_body,
    format_issue_title,
    format_pr_comment,
    parse_diff_right_lines,
    resolve_inline_target,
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
    PublicationKind,
    PublicationStatus,
    now_utc_iso,
    read_pr_publication,
    save_pr_publication,
)
from agentkit.review._workflow.privacy import execute_privacy_check

_DB_ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error)
_PublishOutcome = tuple[
    PrMetadata,
    Mapping[str, PublishedItem],
    PrPublishSummary,
    tuple[str, ...],
    tuple[str, ...],
]


@dataclass(frozen=True, slots=True)
class _Candidate:
    kind: PublicationKind
    title: str
    body: str
    inline_target: tuple[str, int, int | None] | None
    privacy_payload: str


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


def _check_finding_privacy(
    payload_text: str,
    *,
    repo_slug: str,
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
) -> tuple[bool, bool, str, tuple[str, ...]]:
    """Return (passed, retryable_privacy_block, reason, call_ids)."""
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
            )
        except AgentKitReviewError as exc:
            return False, False, f"privacy-check unavailable: {exc}", ()
    if res.status == "ok" and res.choice == PRIVACY_PASS_CHOICE:
        return True, False, "", res.call_ids
    if res.status == "ok":
        return False, True, res.reason or "blocked by privacy policy", res.call_ids
    return False, False, f"privacy-check {res.status}: {res.reason}", res.call_ids


def _render_candidate(
    pr_state: str,
    pr_number: int,
    verdict: str,
    location: str,
    problem: str,
    diff_hunks: Mapping[str, Sequence[frozenset[int]]],
    *,
    force_fallback: bool = False,
) -> _Candidate:
    if pr_state == "open":
        inline = None if force_fallback else resolve_inline_target(location, diff_hunks)
        if inline is not None:
            body = format_inline_comment(verdict, problem)
            return _Candidate("review_comment", "", body, inline, body)
        body = format_pr_comment(verdict, location, problem)
        return _Candidate("issue_comment", "", body, None, body)
    title = format_issue_title(location, problem)
    body = format_issue_body(verdict, location, problem, pr_number)
    raw_verdict = verdict.strip()
    label_line = f"Labels: {raw_verdict}\n" if raw_verdict else ""
    return _Candidate(
        "issue", title, body, None, f"Title: {title}\n{label_line}\n{body}"
    )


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
        cand: _Candidate,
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
        use_stored = stored is not None and status == "published"
        return PublishedItem(
            status=status,
            kind=stored.kind if use_stored and stored is not None else cand.kind,
            url=stored.remote_url if use_stored and stored is not None else remote_url,
            redacted=redacted,
            reason=privacy_reason or error,
        )

    def _on_privacy_block(cand: _Candidate, reason: str) -> PublishedItem | None:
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
        cand = _render_candidate(
            live_pr.state,
            live_pr.number,
            jf.verdict,
            cur_loc,
            cur_prob,
            diff_hunks,
            force_fallback=force_fallback,
        )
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


def _summarize_publish(
    live_pr: PrMetadata,
    policy_reason: str,
    items: Sequence[PublishedItem],
    *,
    recorded_locally: bool,
) -> PrPublishSummary:
    pub_n = sum(1 for i in items if i.status == "published")
    dup_n = sum(1 for i in items if i.status == "skipped_duplicate")
    blk_n = sum(1 for i in items if i.status == "blocked_privacy")
    fail_n = sum(1 for i in items if i.status == "failed")
    total = len(items)
    pr_tag = f"{live_pr.repo_slug}#{live_pr.number}"
    noun = "PR comments" if live_pr.state == "open" else "GitHub issues"
    local_note = " and recorded locally" if recorded_locally else ""

    if blk_n == 0 and fail_n == 0:
        if pub_n > 0:
            status: PublishSummaryStatus = "published"
            extra = f" ({dup_n} already published)" if dup_n else ""
            msg = f"Published {pub_n} finding(s) as {noun} on {pr_tag}{extra}."
        else:
            status = "nothing_to_publish"
            msg = f"All {dup_n} finding(s) were already published for {pr_tag}; nothing new posted."
    elif pub_n > 0 or dup_n > 0:
        status = "partial"
        parts = [f"Published {pub_n} of {total} finding(s) as {noun} on {pr_tag}"]
        if dup_n:
            parts.append(f"{dup_n} already published")
        if blk_n:
            parts.append(f"{blk_n} blocked by privacy policy{local_note}")
        if fail_n:
            parts.append(f"{fail_n} failed to post")
        msg = "; ".join(parts) + "."
    elif blk_n > 0 and fail_n == 0:
        status = "blocked"
        msg = f"Blocked {blk_n} finding(s) for {pr_tag} by privacy policy{local_note}."
    else:
        status = "failed"
        parts = []
        if fail_n:
            parts.append(f"{fail_n} failed to post")
        if blk_n:
            parts.append(f"{blk_n} blocked by privacy policy{local_note}")
        msg = f"Could not publish findings for {pr_tag}: " + "; ".join(parts) + "."

    return PrPublishSummary(
        eligible=True,
        policy_reason=policy_reason,
        pr_state=live_pr.state,
        status=status,
        published_count=pub_n,
        skipped_duplicate_count=dup_n,
        blocked_privacy_count=blk_n,
        failed_count=fail_n,
        message=msg,
    )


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
        )
        for jf in findings
    }

    summary = _summarize_publish(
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
