"""CLI wiring for the `agentkit view` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import agentkit.agent


def _looks_like_path(target: str) -> bool:
    if not target:
        return False
    if "/" in target or "\\" in target or target.startswith("."):
        return True
    if target.endswith((".jsonl", ".ndjson")):
        return True
    return Path(target).exists()


def _nonempty_path(text: str) -> Path:
    if not text.strip() or "\0" in text:
        raise argparse.ArgumentTypeError("path must be a non-empty string without NUL")
    return Path(text)


def _view_attachments(args: argparse.Namespace) -> int:
    import json

    from agentkit.agent._view_archive import resolve_archived_attachments
    from agentkit.agent._view_archive_config import resolve_archive_config

    if (
        not args.target
        or args.path is not None
        or args.thread is not None
        or args.environment is not None
        or args.base_dir is not None
        or args.source
        or args.raw
        or args.view is not None
        or args.all
        or args.limit
        or args.start_line is not None
        or args.end_line
        or args.max_chars
        or (args.attachment is not None and (args.attachments or args.json))
    ):
        raise agentkit.agent.ConfigError(
            {"attachments": args.attachments, "attachment": args.attachment}
        )
    config = resolve_archive_config(
        archive_dir=args.archive_dir, archive_index=args.archive_index
    )
    members = resolve_archived_attachments(args.target, config)
    if args.attachments:
        sources = (member.source for member in members)
        listing = [{"rel": s.rel, "size": s.size, "sha256": s.digest} for s in sources]
        print(json.dumps(listing))
        return 0
    for member in members:
        if member.source.rel == args.attachment:
            sys.stdout.buffer.write(member.read(config))
            return 0
    raise agentkit.agent.SessionViewError(
        {"uid": args.target, "attachment": args.attachment}
    )


def _view_runners(args: argparse.Namespace) -> int:
    import json

    if (
        args.path is not None
        or args.runner is not None
        or args.native_session is not None
        or args.merge_native
        or args.source
        or args.raw
        or args.archive_only
        or args.view is not None
        or args.all
        or args.limit
        or args.start_line is not None
        or args.end_line is not None
        or args.max_chars is not None
    ):
        raise agentkit.agent.ConfigError({"runners": True})
    if (args.target, args.thread).count(None) != 1:
        raise agentkit.agent.ConfigError(
            "provide exactly one thread target for --runners"
        )
    thread_id = args.thread if args.thread is not None else args.target
    if not thread_id or (args.thread is None and _looks_like_path(thread_id)):
        raise agentkit.agent.ConfigError("--runners requires a T3 thread ID")
    info = agentkit.agent.list_session_runners(
        thread_id,
        base_dir=args.base_dir,
        environment_id=args.environment,
        archive_dir=args.archive_dir,
        archive_index=args.archive_index,
    )
    if args.json:
        print(json.dumps(info.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(agentkit.agent.render_logical_session_info(info))
    return 0


def _view(args: argparse.Namespace) -> int:
    import json

    if args.attachments or args.attachment is not None:
        if (
            args.runners
            or args.runner is not None
            or args.native_session is not None
            or args.merge_native
        ):
            raise agentkit.agent.ConfigError(
                {"attachments": args.attachments, "attachment": args.attachment}
            )
        try:
            return _view_attachments(args)
        except agentkit.agent.AgentKitAgentError as exc:
            detail = exc.args[0]
            if not isinstance(detail, dict):
                detail = {"uid": args.target, "error": str(exc)}
            print(json.dumps(detail), file=sys.stderr)
            return 1
    if args.runners:
        return _view_runners(args)
    args.view = args.view or "trace"
    args.start_line = args.start_line or 1
    if (args.target, args.path, args.thread).count(None) != 2:
        raise agentkit.agent.ConfigError(
            "provide exactly one target: positional target, --path, or --thread"
        )
    if args.archive_only or args.source or args.raw:
        from agentkit.agent._view import _read_thread_archive
        from agentkit.agent._view_archive_config import resolve_archive_config
        from agentkit.agent._view_archive_t3 import read_t3_archive

        uid = args.target if args.target is not None else args.thread
        if (
            not uid
            or args.environment is not None
            or args.base_dir is not None
            or args.runner is not None
            or args.native_session is not None
            or args.merge_native
            or args.start_line != 1
            or args.end_line is not None
            or (
                args.raw
                and (args.source != "t3" or args.json or args.limit or args.max_chars)
            )
        ):
            raise agentkit.agent.ConfigError(
                {"archive_only": True, "source": args.source, "raw": args.raw}
            )
        config = resolve_archive_config(
            archive_dir=args.archive_dir, archive_index=args.archive_index
        )
        if args.source == "t3":
            archive = read_t3_archive(config, uid, view=args.view, limit=args.limit)
            if archive is None:
                raise agentkit.agent.SessionViewError({"t3thread1": uid})
            if args.raw:
                sys.stdout.buffer.write(archive.raw)
                return 0
            result = archive.view
        else:
            result = _read_thread_archive(uid, config, view=args.view, limit=args.limit)
            if result is None:
                raise agentkit.agent.SessionViewError({"archive": uid})
    else:
        path: Path | None = args.path
        thread_id: str | None = args.thread
        if args.target is not None:
            if not args.target:
                raise agentkit.agent.ConfigError("target must be non-empty")
            if _looks_like_path(args.target):
                path = Path(args.target)
            else:
                thread_id = args.target
        result = agentkit.agent.read_session_view(
            path=path,
            thread_id=thread_id,
            base_dir=args.base_dir,
            environment_id=args.environment,
            view=args.view,
            start_line=args.start_line,
            end_line=args.end_line,
            limit=args.limit,
            all_items=args.limit is None,
            archive_dir=args.archive_dir,
            archive_index=args.archive_index,
            runner=args.runner,
            native_session=args.native_session,
            merge_native=args.merge_native,
        )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    rendered = agentkit.agent.render_session_view(result, max_chars=args.max_chars)
    if rendered:
        print(rendered)
    return 0


def configure_view_parser(view: argparse.ArgumentParser) -> None:
    """Attach `agentkit view` arguments and handler to a parser."""
    from agentkit.agent._cli import _positive_int

    view.add_argument(
        "target",
        nargs="?",
        help="Local transcript path or T3 thread ID (use --path or --thread to disambiguate).",
    )
    view.add_argument("--path", type=Path, help="Explicit local JSONL transcript path.")
    view.add_argument("--thread", help="Explicit T3 thread identifier.")
    view.add_argument(
        "--base-dir",
        type=Path,
        help="T3 base directory forwarded as --base-dir (defaults to T3CODE_BASE_DIR / T3CODE_HOME).",
    )
    view.add_argument(
        "--environment",
        help="T3 linked environment identifier forwarded as --environment.",
    )
    view.add_argument(
        "--runners",
        action="store_true",
        help="List logical-session runners and their physical native sessions.",
    )
    view.add_argument(
        "--runner",
        help="Drill down into one logical-session runner by name, runner ID, or physical thread ID.",
    )
    view.add_argument(
        "--native-session",
        help="Drill down into one physical native transcript by session ID or provider:session ID.",
    )
    view.add_argument(
        "--merge-native",
        action="store_true",
        help="Merge multiple archived or stored physical native transcripts when no logical main log exists.",
    )
    view.add_argument(
        "--view",
        choices=sorted(agentkit.agent.SESSION_VIEWS),
        help="Session view granularity (default: trace).",
    )
    scope = view.add_mutually_exclusive_group()
    scope.add_argument(
        "--all",
        action="store_true",
        help="Return all items across the session (default when --limit is omitted).",
    )
    scope.add_argument(
        "--limit",
        type=_positive_int,
        help="Return at most the latest N events.",
    )
    view.add_argument(
        "--start-line",
        type=_positive_int,
        help="1-based start line for local transcript reads.",
    )
    view.add_argument(
        "--end-line",
        type=_positive_int,
        help="1-based inclusive end line for local transcript reads.",
    )
    view.add_argument(
        "--max-chars",
        type=_positive_int,
        help="Cap rendered text output to at most N trailing characters.",
    )
    view.add_argument(
        "--archive-dir",
        type=_nonempty_path,
        help="Archive root directory for fallback transcript lookup (defaults to AGENTKIT_TRANSCRIPT_ARCHIVE_DIR or ~/.agentkit/config.json).",
    )
    view.add_argument(
        "--archive-index",
        type=_nonempty_path,
        help="TSV archive index file for fallback transcript lookup (defaults to AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX or ~/.agentkit/config.json).",
    )
    view.add_argument("--json", action="store_true", help="Emit structured JSON.")
    view.add_argument("--archive-only", action="store_true")
    view.add_argument("--source", choices=["t3"])
    view.add_argument("--raw", action="store_true")
    view.add_argument("--attachments", action="store_true")
    view.add_argument("--attachment", metavar="REL")
    view.set_defaults(handler=_view)


def build_view_parser() -> argparse.ArgumentParser:
    """Build a standalone ArgumentParser for `agentkit view`."""
    parser = argparse.ArgumentParser(prog="agentkit view")
    configure_view_parser(parser)
    return parser
