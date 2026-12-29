"""Command-line entry point for agentkit.review."""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from agentkit._markdown import render
from agentkit.review import (
    DEFAULT_PROJECT_FILE,
    AgentKitReviewError,
    Attachment,
    AttachmentInput,
    ClassifyResult,
    GitTarget,
    InputError,
    PathTarget,
    RunResult,
    classify,
    pr_review,
    privacy_check,
    privacy_recheck,
    review,
)
from agentkit.review._config import DEFAULT_HOST_CONFIG
from agentkit.review._egress import (
    render_git_wrapper,
    run_git_push_gate,
    serve_privacy_proxy,
)
from agentkit.review._git_windows import write_git_wrapper
from agentkit.review._pr import (
    PrReviewResult,
    file_saved_findings,
    serialize_pr_outcome,
)
from agentkit.review._workflow import (
    BUILTIN_PRIVACY_RECHECK_COMMAND,
    _serialize_outcome,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE_OR_ERROR = 2
EXIT_PARTIAL = 3


def _add_attachment_flags(p: argparse.ArgumentParser) -> None:
    for flag, metavar, help_text in (
        (
            "--attachment",
            "NAME=PATH",
            "attach a read-only reference file or folder at /attachments/NAME (context only)",
        ),
        (
            "--attachment-text",
            "NAME=TEXT",
            "attach inline UTF-8 reference text at /attachments/NAME (context only)",
        ),
        (
            "--inspect-attachment",
            "NAME=PATH",
            "attach a read-only file or folder at /attachments/NAME and check it against Rules",
        ),
        (
            "--inspect-attachment-text",
            "NAME=TEXT",
            "attach inline UTF-8 text at /attachments/NAME and check it against Rules",
        ),
    ):
        p.add_argument(
            flag, action="append", default=[], metavar=metavar, help=help_text
        )


def _add_project_flags(p: argparse.ArgumentParser) -> None:
    proj = p.add_mutually_exclusive_group()
    proj.add_argument(
        "--project", metavar="FILE", help="host path to agentkit.review.toml"
    )
    proj.add_argument(
        "--project-git",
        nargs=2,
        metavar=("REV", "PATH"),
        help="read agentkit.review.toml at REV:PATH inside --repo (defaults to BASE:agentkit.review.toml)",
    )


def _add_common_flags(
    p: argparse.ArgumentParser, *, allow_project: bool = True
) -> None:
    p.add_argument(
        "--host",
        metavar="FILE",
        help=f"path to host.toml (default: {DEFAULT_HOST_CONFIG})",
    )
    if allow_project:
        _add_project_flags(p)
    p.add_argument(
        "--repo",
        metavar="DIR",
        help="git repository to review (requires --base and --head)",
    )
    p.add_argument("--base", metavar="REV", help="base revision for --repo")
    p.add_argument("--head", metavar="REV", help="head revision for --repo")
    p.add_argument("--path", metavar="PATH", help="plain file or folder to review")
    _add_attachment_flags(p)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentkit review",
        description=(render("review/cli#description")),
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="mode", required=True, metavar="mode")

    pr_p = sub.add_parser(
        "pr",
        help="review a GitHub pull request and file the findings in the issue tracker",
        allow_abbrev=False,
    )
    pr_p.add_argument(
        "pr",
        help="GitHub PR URL (https://github.com/owner/repo/pull/N), owner/repo#N, or #N",
    )
    pr_p.add_argument(
        "--since",
        metavar="REV",
        help="optional previously reviewed commit for incremental review",
    )
    pr_p.add_argument(
        "--repo",
        metavar="DIR",
        help="optional local git repository to read commits from",
    )
    pr_p.add_argument(
        "--host",
        metavar="FILE",
        help=f"path to host.toml (default: {DEFAULT_HOST_CONFIG})",
    )
    _add_project_flags(pr_p)
    _add_attachment_flags(pr_p)

    file_p = sub.add_parser(
        "file-issues",
        help="file findings of a saved review of a merged pull request in the issue tracker",
        allow_abbrev=False,
    )
    file_p.add_argument("run_id", help="run_id in the output of a pull request review")
    file_p.add_argument(
        "finding_ids",
        nargs="+",
        metavar="finding_id",
        help="id of a finding in the same output",
    )
    file_p.add_argument(
        "--host",
        metavar="FILE",
        help=f"path to host.toml (default: {DEFAULT_HOST_CONFIG})",
    )

    rev = sub.add_parser(
        "code-review",
        help="run the [code_review] find-dedupe-vote workflow",
        allow_abbrev=False,
    )
    _add_common_flags(rev)

    priv = sub.add_parser(
        "privacy-check",
        help="run the host-owned privacy classifier (configured in host.toml)",
        allow_abbrev=False,
    )
    _add_common_flags(priv, allow_project=False)
    priv.add_argument(
        "--repo-slug",
        metavar="OWNER/REPO",
        help="target repository slug (owner/repo) for policy matching and context",
    )

    recheck = sub.add_parser(
        BUILTIN_PRIVACY_RECHECK_COMMAND,
        allow_abbrev=False,
    )
    recheck.add_argument(
        "verdict_id",
        nargs="?",
        help="verdict id reported by a blocked privacy-check run",
    )
    _add_common_flags(recheck, allow_project=False)
    recheck.add_argument(
        "--repo-slug",
        metavar="OWNER/REPO",
        help="target repository slug (owner/repo) for policy matching and context",
    )

    cls = sub.add_parser(
        "classify",
        help="run a named [classifiers.<name>] workflow from agentkit.review.toml or host.toml",
        allow_abbrev=False,
    )
    cls.add_argument(
        "name", help="classifier name defined in agentkit.review.toml or host.toml"
    )
    _add_common_flags(cls)

    proxy = sub.add_parser(
        "privacy-proxy",
        help="serve a local Unix-socket HTTP proxy gating outbound GitHub API writes",
        allow_abbrev=False,
    )
    proxy.add_argument(
        "--socket",
        required=True,
        metavar="PATH",
        help="Unix domain socket path to listen on (for gh http_unix_socket)",
    )
    proxy.add_argument(
        "--host",
        metavar="FILE",
        help=f"path to host.toml (default: {DEFAULT_HOST_CONFIG})",
    )
    proxy.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="additional allowed upstream hostname (repeatable)",
    )

    gate = sub.add_parser(
        "git-push-gate",
        help="gate an outbound git push against host privacy and push-gate policies",
        allow_abbrev=False,
    )
    gate.add_argument(
        "--host",
        metavar="FILE",
        help=f"path to host.toml (default: {DEFAULT_HOST_CONFIG})",
    )
    gate.add_argument(
        "--real-git",
        default="git",
        metavar="PATH",
        help="path to the underlying git binary (default: git)",
    )
    gate.add_argument(
        "--exec",
        dest="execute",
        action="store_true",
        help="execute the gated git push directly inside a single git invocation",
    )
    if sys.platform == "win32":
        gate.add_argument(
            "--write-wrapper",
            metavar="DIR",
            help="write a git.exe that gates git push to DIR, which must come before Git on PATH, and exit",
        )
    else:
        gate.add_argument(
            "--print-wrapper",
            action="store_true",
            help="print the portable POSIX sh git wrapper script and exit",
        )
    gate.add_argument(
        "git_args",
        nargs=argparse.REMAINDER,
        help="arguments passed to git (prefix with --)",
    )
    return p


def _parse_attachments(
    parser: argparse.ArgumentParser,
    files: Sequence[str],
    texts: Sequence[str],
    inspect_files: Sequence[str],
    inspect_texts: Sequence[str],
) -> dict[str, AttachmentInput]:
    specs: tuple[tuple[str, Sequence[str], bool, bool], ...] = (
        ("--attachment", files, True, False),
        ("--attachment-text", texts, False, False),
        ("--inspect-attachment", inspect_files, True, True),
        ("--inspect-attachment-text", inspect_texts, False, True),
    )
    out: dict[str, AttachmentInput] = {}
    for flag, items, is_path, inspect in specs:
        for raw in items:
            name, eq, rest = raw.partition("=")
            if not eq or not name:
                parser.error(f"{flag} requires NAME=VALUE")
            if name in out:
                parser.error(f"duplicate attachment name {name!r}")
            if is_path:
                if not rest or "\0" in rest:
                    parser.error(f"{flag} requires a valid non-empty PATH")
                value: Path | str = Path(rest)
            else:
                value = rest
            out[name] = Attachment(value, inspect=True) if inspect else value
    return out


def _is_invalid_file_path(raw: str) -> bool:
    return not raw or raw == "." or raw.endswith(("/", "/.")) or "\0" in raw


def exit_code_for(result: RunResult | PrReviewResult) -> int:
    return {"ok": EXIT_OK, "partial": EXIT_PARTIAL}.get(result.status, EXIT_FAILED)


def _file_issues(run_id: str, finding_ids: list[str], host_path: Path | None) -> int:
    try:
        filing = file_saved_findings(run_id, finding_ids, host_config=host_path)
    except AgentKitReviewError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE_OR_ERROR
    print(
        json.dumps(
            {
                "run_id": run_id,
                "issues": filing.issues,
                "issue_error": filing.issue_error,
                "archive_error": filing.archive_error,
            }
        )
    )
    if filing.archive_error is not None:
        print(f"warning: archive failed: {filing.archive_error}", file=sys.stderr)
    return EXIT_OK if filing.issue_error is None else EXIT_PARTIAL


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        if args.host is not None and _is_invalid_file_path(args.host):
            parser.error(f"--host must be a file path: {args.host!r}")
        host_path = None if args.host is None else Path(args.host)
        if args.mode == "privacy-proxy":
            if _is_invalid_file_path(args.socket):
                parser.error(f"--socket must be a file path: {args.socket!r}")
            try:
                return serve_privacy_proxy(
                    Path(args.socket),
                    host_config=host_path,
                    extra_allowed_hosts=args.allow_host,
                )
            except AgentKitReviewError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_USAGE_OR_ERROR
        if args.mode == "file-issues":
            return _file_issues(args.run_id, args.finding_ids, host_path)
        if args.mode == "git-push-gate":
            if sys.platform == "win32":
                if args.write_wrapper:
                    try:
                        print(
                            write_git_wrapper(
                                Path(args.write_wrapper), host_config=host_path
                            )
                        )
                    except InputError as exc:
                        print(f"error: {exc}", file=sys.stderr)
                        return EXIT_USAGE_OR_ERROR
                    return EXIT_OK
            elif args.print_wrapper:
                sys.stdout.write(render_git_wrapper(host_config=host_path))
                return EXIT_OK
            git_args = list(args.git_args)
            if git_args and git_args[0] == "--":
                git_args = git_args[1:]
            if not git_args:
                parser.error("git-push-gate requires git arguments after --")
            return run_git_push_gate(
                git_args,
                host_config=host_path,
                real_git=args.real_git,
                execute=args.execute,
            )
        verdict_id = getattr(args, "verdict_id", None)
        repo_slug = getattr(args, "repo_slug", None)
        is_pr = args.mode == "pr"
        is_recheck = args.mode == BUILTIN_PRIVACY_RECHECK_COMMAND
        if args.repo is not None and (not args.repo or "\0" in args.repo):
            parser.error(f"--repo must be a non-empty path: {args.repo!r}")
        if is_pr:
            if not args.pr or "\0" in args.pr:
                parser.error(f"pr must be non-empty: {args.pr!r}")
            if args.since is not None and (not args.since or "\0" in args.since):
                parser.error(f"--since must be a non-empty revision: {args.since!r}")
        elif is_recheck and verdict_id is not None:
            if args.repo is not None or args.path is not None:
                parser.error("verdict_id cannot be combined with --repo or --path")
            if args.base is not None or args.head is not None:
                parser.error("verdict_id cannot be combined with --base or --head")
            if repo_slug is not None:
                parser.error("verdict_id cannot be combined with --repo-slug")
            if (
                args.attachment
                or args.attachment_text
                or args.inspect_attachment
                or args.inspect_attachment_text
            ):
                parser.error("verdict_id cannot be combined with attachments")
        else:
            if (args.repo is None) == (args.path is None):
                parser.error("specify exactly one of --repo or --path")
        if not is_pr:
            if args.path is not None and (not args.path or "\0" in args.path):
                parser.error(f"--path must be a non-empty path: {args.path!r}")
            if args.repo is not None and (args.base is None or args.head is None):
                parser.error("--repo requires --base and --head")
            if args.path is not None and (
                args.base is not None or args.head is not None
            ):
                parser.error("--base and --head require --repo")
        project_arg = getattr(args, "project", None)
        project_git_arg = getattr(args, "project_git", None)
        if not is_pr and args.path is not None and project_git_arg is not None:
            parser.error("--project-git requires --repo")
        if project_arg is not None and _is_invalid_file_path(project_arg):
            parser.error(f"--project must be a file path: {project_arg!r}")
        if project_git_arg is not None:
            _, raw_rel = project_git_arg
            if _is_invalid_file_path(raw_rel):
                parser.error(
                    f"--project-git path must be a relative file path: {raw_rel!r}"
                )
        attachments = _parse_attachments(
            parser,
            args.attachment,
            args.attachment_text,
            args.inspect_attachment,
            args.inspect_attachment_text,
        )
    except SystemExit as stop:
        return EXIT_OK if stop.code == 0 else EXIT_USAGE_OR_ERROR

    config_file: Path | None = None
    target: GitTarget | PathTarget | None = None
    config_ref: str | None = None
    rel_path = PurePosixPath(DEFAULT_PROJECT_FILE)
    if project_git_arg is not None:
        config_ref, raw_rel = project_git_arg
        rel_path = PurePosixPath(raw_rel)
    elif project_arg is not None:
        config_file = Path(project_arg)
    if not is_pr and args.repo is not None:
        target = GitTarget(
            repo=Path(args.repo),
            base=args.base,
            head=args.head,
            project_file=rel_path,
            config_ref=config_ref,
        )
    elif not is_pr and args.path is not None:
        target = PathTarget(path=Path(args.path), project_file=config_file)

    try:
        if is_pr:
            result: RunResult | PrReviewResult = pr_review(
                args.pr,
                since=args.since,
                repo=None if args.repo is None else Path(args.repo),
                host_config=host_path,
                attachments=attachments,
                config_file=config_file,
                project_file=rel_path,
                config_ref=config_ref,
            )
        elif args.mode == "code-review":
            assert target is not None
            result = review(
                target,
                host_config=host_path,
                attachments=attachments,
                config_file=config_file,
            )
        elif args.mode == "privacy-check":
            assert target is not None
            result = privacy_check(
                target,
                host_config=host_path,
                attachments=attachments,
                repo_slug=repo_slug,
            )
        elif args.mode == BUILTIN_PRIVACY_RECHECK_COMMAND:
            result = privacy_recheck(
                target,
                verdict_id=verdict_id,
                repo_slug=repo_slug,
                host_config=host_path,
                attachments=attachments,
            )
        else:
            assert target is not None
            result = classify(
                args.name,
                target,
                host_config=host_path,
                attachments=attachments,
                config_file=config_file,
            )
    except AgentKitReviewError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE_OR_ERROR

    payload = (
        serialize_pr_outcome(result)
        if isinstance(result, PrReviewResult)
        else _serialize_outcome(result)
    )
    print(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False))
    if isinstance(result, ClassifyResult) and result.recheck_hint is not None:
        print(result.recheck_hint, file=sys.stderr)
    if result.archive_error is not None:
        print(f"warning: archive failed: {result.archive_error}", file=sys.stderr)
    if isinstance(result, PrReviewResult) and result.issue_error is not None:
        print(f"warning: findings not filed: {result.issue_error}", file=sys.stderr)
    return exit_code_for(result)


def entrypoint(argv: Sequence[str] | None = None) -> int:
    """Console script entry point with main-thread SIGTERM handling."""

    def _on_sigterm(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt()

    with contextlib.ExitStack() as cleanup:
        with contextlib.suppress(ValueError):
            previous = signal.signal(signal.SIGTERM, _on_sigterm)
            cleanup.callback(signal.signal, signal.SIGTERM, previous)
        try:
            return main(argv)
        except KeyboardInterrupt:
            return 130
