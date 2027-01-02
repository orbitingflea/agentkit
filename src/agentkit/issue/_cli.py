"""Command line of the issue tracker."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentkit._issue_tracker._types import Issue, IssueTracker


def _body(args: argparse.Namespace) -> str | None:
    if args.body_file is None:
        return args.body
    if args.body_file == "-":
        return sys.stdin.read()
    return Path(args.body_file).read_text(encoding="utf-8")


def _line(issue: Issue) -> str:
    labels = f" [{', '.join(issue.labels)}]" if issue.labels else ""
    return f"{issue.id} {issue.state} {issue.repo}{labels} {issue.title}"


def _run(args: argparse.Namespace, tracker: IssueTracker) -> None:
    if args.command == "create":
        issue = tracker.create(
            repo=args.repo, title=args.title, body=_body(args) or "", labels=args.label
        )
        print(_line(issue))
    elif args.command == "list":
        state = None if args.state == "all" else args.state
        issues = tracker.find(repo=args.repo, label=args.label, state=state)
        if args.json:
            import json

            print(
                json.dumps([i.fields() for i in issues], ensure_ascii=False, indent=2)
            )
        else:
            for issue in issues:
                print(_line(issue))
    elif args.command == "show":
        from agentkit._issue_tracker._folder import format_issue

        print(format_issue(tracker.get(args.id)), end="")
    elif args.command == "update":
        issue = tracker.update(
            args.id, title=args.title, body=_body(args), labels=args.label
        )
        print(_line(issue))
    else:
        state = "closed" if args.command == "close" else "open"
        for issue_id in args.ids:
            print(_line(tracker.update(issue_id, state=state)))


def _serve(args: argparse.Namespace) -> None:
    from agentkit._issue_tracker._open import default_root, owner_url
    from agentkit._issue_tracker._types import IssueError

    if url := owner_url():
        raise IssueError(f"this machine uses the issues of {url}; only one can serve")
    from agentkit._issue_tracker._server import IssueServer

    IssueServer(
        (args.bind, args.port), root=default_root(), tokens_path=args.tokens
    ).serve_until_stopped()


def _add_body(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--body", help="Markdown text.")
    group.add_argument(
        "--body-file", metavar="PATH", help="Markdown file, or - for stdin."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit issue", description="Track issues, one document each."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser(
        "create", help="Add an issue, or find the one with the same text."
    )
    create.add_argument("--repo", required=True, metavar="OWNER/NAME")
    create.add_argument("--title", required=True)
    create.add_argument("--label", action="append", default=[])
    _add_body(create)

    listing = commands.add_parser("list", help="List issues, oldest first.")
    listing.add_argument("--repo", metavar="OWNER/NAME")
    listing.add_argument("--label")
    listing.add_argument("--state", choices=("open", "closed", "all"), default="open")
    listing.add_argument("--json", action="store_true", help="Include every field.")

    show = commands.add_parser("show", help="Print one issue.")
    show.add_argument("id")

    update = commands.add_parser("update", help="Replace the given fields.")
    update.add_argument("id")
    update.add_argument("--title")
    update.add_argument("--label", action="append", help="Replace all labels.")
    _add_body(update)

    for name in ("close", "reopen"):
        change = commands.add_parser(name, help=f"{name.capitalize()} issues.")
        change.add_argument("ids", nargs="+", metavar="id")

    serve = commands.add_parser("serve", help="Share the issues of this machine.")
    serve.add_argument(
        "--tokens",
        type=Path,
        required=True,
        help="Token file written by `agentkit store token issue`.",
    )
    serve.add_argument("--bind", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8767)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from agentkit._issue_tracker._types import IssueError

    try:
        if args.command == "serve":
            _serve(args)
        else:
            from agentkit._issue_tracker._open import open_tracker

            _run(args, open_tracker())
    except (IssueError, OSError, UnicodeDecodeError) as exc:
        print(f"agentkit issue: {exc}", file=sys.stderr)
        return 1
    return 0
