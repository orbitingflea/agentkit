"""End-to-end PR-first review workflow (`agentkit review pr`)."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Literal

from agentkit.review import (
    DEFAULT_PROJECT_FILE,
    AttachmentInput,
    GitTarget,
    InputError,
    RunnerFn,
)
from agentkit.review._config import (
    DEFAULT_HOST_CONFIG,
    _expand_abs_path,
    check_boundaries,
    load_host_config,
)
from agentkit.review._git import (
    RepoInfo,
    discover_repo,
    infer_github_repo_slug,
    merge_base,
    resolve_commit,
)
from agentkit.review._pr.format import format_pr_attachment
from agentkit.review._pr.github import (
    GhCliGitHubClient,
    GitHubClient,
    _has_pr_history,
    parse_pr_ref,
)
from agentkit.review._pr.models import PrReviewResult, scrub_pr_result
from agentkit.review._pr.publish import publish_pr_findings
from agentkit.review._runner import initial_scrubber
from agentkit.review._workflow.run import execute_review


def _infer_local_repo_and_slug(
    repo: Path | None,
) -> tuple[Path | None, RepoInfo | None, str | None]:
    candidate = repo if repo is not None else Path.cwd()
    try:
        info = discover_repo(candidate)
    except InputError:
        if repo is not None:
            raise
        return None, None, None
    return candidate, info, infer_github_repo_slug(info.git_dir)


def _repo_roots(info: RepoInfo) -> tuple[Path, ...]:
    if info.work_tree is not None:
        return (info.given, info.git_dir, info.common_dir, info.work_tree)
    return (info.given, info.git_dir, info.common_dir)


def _pr_attachment_name(existing: Mapping[str, AttachmentInput]) -> str:
    folded = {k.casefold() for k in existing}
    for name in ("pr.md", "pr-context.md", "pull-request.md"):
        if name.casefold() not in folded:
            return name
    idx = 1
    while f"pr-context-{idx}.md" in folded:
        idx += 1
    return f"pr-context-{idx}.md"


def execute_pr_review(
    pr: str,
    *,
    since: str | None = None,
    repo: Path | None = None,
    host_config: Path | None = None,
    attachments: Mapping[str, AttachmentInput] | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    config_file: Path | None = None,
    project_file: PurePosixPath | None = None,
    config_ref: str | None = None,
    github_client: GitHubClient | None = None,
) -> PrReviewResult:
    """Fetch PR metadata, run code-review over the PR range, and auto-publish when eligible."""
    eff_project_file = (
        project_file
        if project_file is not None
        else PurePosixPath(DEFAULT_PROJECT_FILE)
    )
    host_path = (
        host_config
        if host_config is not None
        else _expand_abs_path(DEFAULT_HOST_CONFIG, "host config")
    )
    host = load_host_config(host_path)
    gh: GitHubClient = (
        github_client if github_client is not None else GhCliGitHubClient()
    )

    local_repo, local_info, local_slug = _infer_local_repo_and_slug(repo)
    ref = parse_pr_ref(pr, default_repo_slug=local_slug)
    initial_pr = gh.get_pr(ref)
    extra_revs = tuple(dict.fromkeys(r for r in (since, config_ref) if r is not None))

    if (
        repo is None
        and local_info is not None
        and local_slug != initial_pr.repo_slug
        and not _has_pr_history(local_info.git_dir, initial_pr, extra_revs)
    ):
        local_repo = None
        local_info = None

    if local_info is not None:
        check_boundaries(host, None, _repo_roots(local_info))
    host.limits.staging_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="agentkit-review-pr-repo-", dir=host.limits.staging_dir
    ) as tmp_dir:
        repo_path = gh.ensure_pr_repo(
            initial_pr,
            dest_dir=Path(tmp_dir),
            local_repo=local_repo,
            extra_revs=extra_revs,
        )
        info = discover_repo(repo_path)
        base_sha = resolve_commit(info.git_dir, initial_pr.base_sha)
        head_sha = resolve_commit(info.git_dir, initial_pr.head_sha)
        reviewed_base = (
            resolve_commit(info.git_dir, since) if since is not None else base_sha
        )
        reviewed_head = head_sha
        eff_config_ref = config_ref
        if eff_config_ref is None and since is not None:
            eff_config_ref = merge_base(info.git_dir, base_sha, reviewed_base)

        merged_attachments: dict[str, AttachmentInput] = dict(attachments or {})
        att_name = _pr_attachment_name(merged_attachments)
        merged_attachments[att_name] = format_pr_attachment(initial_pr)

        target = GitTarget(
            repo=repo_path,
            base=reviewed_base,
            head=reviewed_head,
            project_file=eff_project_file,
            config_ref=eff_config_ref,
        )
        review_res = execute_review(
            target,
            host_config=host_path,
            attachments=merged_attachments,
            runner_override=runner_override,
            config_file=config_file,
            reuse_cached_ok=True,
        )
        scrubber = initial_scrubber(host.harnesses)
        live_pr, publications, summary, extra_calls, db_errors = publish_pr_findings(
            initial_pr,
            review_res,
            target=target,
            pr_diff_base=base_sha,
            host=host,
            host_config=host_path,
            github=gh,
            scrubber=scrubber,
            runner_override=runner_override,
        )

    archive_parts = [p for p in (review_res.archive_error, *db_errors) if p]
    archive_error = "; ".join(dict.fromkeys(archive_parts)) if archive_parts else None

    status: Literal["ok", "partial", "failed"] = review_res.status
    if status == "ok" and (
        summary.blocked_privacy_count > 0 or summary.failed_count > 0
    ):
        status = "partial"

    raw_result = PrReviewResult(
        run_id=review_res.run_id,
        command="pr",
        input_id=review_res.input_id,
        status=status,
        pr=live_pr,
        reviewed_base=reviewed_base,
        reviewed_head=reviewed_head,
        findings=review_res.findings,
        dropped=review_res.dropped,
        publications=publications,
        publish=summary,
        step_failures=review_res.step_failures,
        call_ids=(*review_res.call_ids, *extra_calls),
        archive_error=archive_error,
        reminder=review_res.reminder if status == "ok" else None,
    )
    return scrub_pr_result(raw_result, scrubber)
