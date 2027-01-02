"""End-to-end PR-first review workflow (`agentkit review pr`)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from agentkit._issue_tracker import IssueTracker
from agentkit.modules import enabled as enabled_modules
from agentkit.review import (
    DEFAULT_PROJECT_FILE,
    Attachment,
    AttachmentInput,
    ConfigError,
    GitTarget,
    InputError,
    RunnerFn,
)
from agentkit.review._config import (
    ProjectConfig,
    check_boundaries,
    load_host_config,
    load_project_config,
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
from agentkit.review._pr.issues import file_run_findings, format_issue_hint
from agentkit.review._pr.models import PrReviewResult, scrub_pr_result
from agentkit.review._runner import initial_scrubber
from agentkit.review._workflow.run import execute_review, read_pr_review
from agentkit.review._workspace import PR_REPO_STAGE_PREFIX, open_stage
from agentkit.review._workspace.inputs import repo_roots
from agentkit.review._workspace.stage import _ancestor_dir_ids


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


def _pr_attachment_name(existing: Mapping[str, AttachmentInput]) -> str:
    folded = {k.casefold() for k in existing}
    if "pr.md" not in folded:
        return "pr.md"
    idx = 1
    while f"pr-context-{idx}.md" in folded:
        idx += 1
    return f"pr-context-{idx}.md"


def _is_issue_module_enabled() -> bool:
    try:
        return "issue" in enabled_modules(Path.home())
    except (OSError, TypeError, ValueError):
        return False


def _has_saved_pr_review(db_path: Path | None, run_id: str) -> bool:
    if db_path is None:
        return False
    try:
        saved = read_pr_review(db_path, run_id)
    except ConfigError:
        return False
    return saved is not None and saved.pull_request is not None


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
    issue_tracker: IssueTracker | None = None,
) -> PrReviewResult:
    """Fetch PR metadata, run code-review over the PR range, and file a merged PR's findings."""
    eff_project_file = (
        project_file
        if project_file is not None
        else PurePosixPath(DEFAULT_PROJECT_FILE)
    )
    host = load_host_config(host_config)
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
        and not _has_pr_history(
            local_info.git_dir,
            initial_pr,
            extra_revs,
            shallow_file=local_info.shallow,
        )
    ):
        local_repo = None
        local_info = None

    protected_paths: list[Path] = list(host.stage_protected_paths())
    config_project: ProjectConfig | None = None
    if config_file is not None:
        config_project = load_project_config(
            config_file, defaults=ProjectConfig(host.code_review, host.classifiers)
        )
        protected_paths.extend(config_project.host_paths)
    if local_info is not None:
        local_roots = repo_roots(local_info)
        check_boundaries(host, config_project, local_roots)
        protected_paths.extend(local_roots)
    if local_repo is not None:
        protected_paths.append(local_repo)
    for raw in (attachments or {}).values():
        src = raw.content if isinstance(raw, Attachment) else raw
        if isinstance(src, Path):
            protected_paths.append(src)
    host.limits.staging_dir.mkdir(parents=True, exist_ok=True)
    with open_stage(
        host.limits.staging_dir,
        prefix=PR_REPO_STAGE_PREFIX,
        protected_dirs=_ancestor_dir_ids(protected_paths),
    ) as tmp_dir:
        repo_path = gh.ensure_pr_repo(
            initial_pr,
            dest_dir=tmp_dir,
            local_repo=local_repo,
            extra_revs=extra_revs,
        )
        info = discover_repo(repo_path)
        base_sha = resolve_commit(info.git_dir, initial_pr.base_sha)
        head_sha = resolve_commit(info.git_dir, initial_pr.head_sha)
        reviewed_base = (
            resolve_commit(info.git_dir, since) if since is not None else base_sha
        )
        eff_config_ref = config_ref
        if eff_config_ref is None and since is not None:
            eff_config_ref = merge_base(info.git_dir, base_sha, reviewed_base)

        merged_attachments: dict[str, AttachmentInput] = dict(attachments or {})
        att_name = _pr_attachment_name(merged_attachments)
        merged_attachments[att_name] = format_pr_attachment(initial_pr)

        target = GitTarget(
            repo=repo_path,
            base=reviewed_base,
            head=head_sha,
            project_file=eff_project_file,
            config_ref=eff_config_ref,
        )
        review_res = execute_review(
            target,
            host_config=host_config,
            attachments=merged_attachments,
            runner_override=runner_override,
            config_file=config_file,
            reuse_cached_ok=True,
            pull_request=initial_pr.url,
        )
        scrubber = initial_scrubber(host.harnesses)

    issues: dict[str, str] = {}
    issue_error: str | None = None
    filing_archive_error: str | None = None
    if (
        review_res.findings
        and review_res.status == "ok"
        and initial_pr.state == "merged"
    ):
        try:
            filing_enabled = issue_tracker is not None or "issue" in enabled_modules(
                Path.home()
            )
        except (OSError, TypeError, ValueError) as exc:
            issue_error = str(exc)
        else:
            if filing_enabled:
                filing = file_run_findings(
                    initial_pr,
                    review_res.findings,
                    scrubber,
                    runs_database=host.runs_database,
                    run_id=review_res.run_id,
                    tracker=issue_tracker,
                )
                issues = filing.issues
                issue_error = filing.issue_error
                filing_archive_error = filing.archive_error
    archive_parts = [
        part
        for err in (review_res.archive_error, filing_archive_error)
        if err
        for part in err.split("; ")
    ]
    archive_error = "; ".join(dict.fromkeys(archive_parts)) or None
    can_file_later = (
        bool(review_res.findings)
        and review_res.status == "ok"
        and initial_pr.state == "open"
        and _is_issue_module_enabled()
        and _has_saved_pr_review(host.runs_database, review_res.run_id)
    )
    status = "partial" if issue_error is not None else review_res.status

    raw_result = PrReviewResult(
        run_id=review_res.run_id,
        command="pr",
        input_id=review_res.input_id,
        status=status,
        pr=initial_pr,
        reviewed_base=reviewed_base,
        reviewed_head=head_sha,
        findings=review_res.findings,
        dropped=review_res.dropped,
        issues=issues,
        issue_error=issue_error,
        issue_hint=(
            format_issue_hint(review_res.run_id, host_config=host_config)
            if can_file_later
            else None
        ),
        step_failures=review_res.step_failures,
        call_ids=review_res.call_ids,
        archive_error=archive_error,
        reminder=review_res.reminder if status == "ok" else None,
    )
    return scrub_pr_result(raw_result, scrubber)
