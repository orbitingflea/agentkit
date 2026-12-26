# Thin ledger CLI: list calls, show one call, and prune old payloads.

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

import agentkit.agent
from agentkit.agent._sub_cli import register_subscription_commands
from agentkit.agent._types import MIN_MEMORY_LIMIT_MB
from agentkit.agent._view import _read_thread_archive
from agentkit.agent._view_archive import resolve_archived_attachments
from agentkit.agent._view_archive_config import resolve_archive_config
from agentkit.agent._view_archive_t3 import read_t3_archive

_PAYLOAD = ("prompt", "reply", "transcript")
_COLUMNS = (
    "written",
    "call_id",
    "source",
    "runner",
    "model",
    "status",
    "duration_ms",
    "input_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "output_tokens",
)


def _iso_time(text: str) -> datetime:
    # A time without an offset means UTC.
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid ISO 8601 time: {text!r}") from exc
    return moment if moment.utcoffset() is not None else moment.replace(tzinfo=UTC)


def _days_ago(text: str) -> datetime:
    try:
        days = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {text!r}") from exc
    if not math.isfinite(days) or days < 0:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0: {text!r}")
    try:
        return datetime.now(UTC) - timedelta(days=days)
    except OverflowError as exc:
        raise argparse.ArgumentTypeError(f"out of range: {text!r}") from exc


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from exc
    if not 0 < value < 2**63:
        raise argparse.ArgumentTypeError(f"must be in [1, 2**63): {text!r}")
    return value


def _as_json(record: agentkit.agent.CallRecord) -> dict[str, Any]:
    data = {field.name: getattr(record, field.name) for field in fields(record)}
    data["written"] = record.written.isoformat()
    data["tags"] = dict(record.tags)
    data["usage"] = asdict(record.usage)
    blob = record.transcript
    data["transcript"] = None if blob is None else blob.decode("utf-8", "replace")
    return data


def _cell(record: agentkit.agent.CallRecord, column: str) -> str:
    if column == "written":
        return record.written.isoformat(timespec="seconds")
    if column == "status":
        return record.error_kind or record.status
    value = getattr(record.usage if column.endswith("_tokens") else record, column)
    if value is None:
        return "-"
    return " ".join(str(value).replace("\t", " ").splitlines()) or "-"


def _calls(args: argparse.Namespace) -> int:
    records = agentkit.agent.list_calls(
        ledger_path=args.ledger,
        source=args.source,
        runner=args.runner,
        since=args.since,
        until=args.until,
        limit=args.limit,
    )
    if args.json:
        rows = [_as_json(record) for record in records]
        for row in rows:
            for key in _PAYLOAD:
                del row[key]
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print("\t".join(_COLUMNS))
    for record in records:
        print("\t".join(_cell(record, column) for column in _COLUMNS))
    return 0


def _show(args: argparse.Namespace) -> int:
    record = agentkit.agent.read_call(args.call_id, ledger_path=args.ledger)
    if record is None:
        print(f"agentkit: no call {args.call_id!r}", file=sys.stderr)
        return 1
    data = _as_json(record)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    for key, value in data.items():
        if key not in _PAYLOAD:
            shown = value if isinstance(value, str) else json.dumps(value)
            print(f"{key}: {shown}")
    for key in _PAYLOAD:
        if data[key] is not None:
            print(f"\n[{key}]\n{data[key]}")
    return 0


def _prune(args: argparse.Namespace) -> int:
    changed = agentkit.agent.prune_transcripts(
        before=args.before, ledger_path=args.ledger, vacuum=args.vacuum
    )
    print(changed)
    return 0


def _pair(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE: {text!r}")
    return key, value


def _mount(text: str) -> tuple[str, str]:
    target, sep, host = text.partition("=")
    if not sep or not target or not host:
        raise argparse.ArgumentTypeError(f"expected /target=/host/path: {text!r}")
    return target, host


def _memory_limit_mb(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from exc
    if value != 0 and not MIN_MEMORY_LIMIT_MB <= value < 2**63:
        raise argparse.ArgumentTypeError(
            f"must be 0 or in [{MIN_MEMORY_LIMIT_MB}, 2**63): {text!r}"
        )
    return value


def _run(args: argparse.Namespace) -> int:
    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    mounts = [(PurePosixPath(t), Path(h)) for t, h in args.mount]
    workspace = agentkit.agent.SandboxWorkspace(
        mounts=agentkit.agent.build_mounts_map(mounts),
        cwd=PurePosixPath(args.cwd),
        scratch_dir=args.scratch_dir,
        auth_files=args.auth_file,
        pass_env=args.pass_env,
        memory_limit_mb=args.memory_limit_mb,
    )
    config = agentkit.agent.LaunchConfig(
        runner=args.runner,
        model=args.model,
        effort=args.effort,
        timeout_seconds=args.timeout,
        secret_env=args.secret_env,
        lane=args.lane,
    )
    result = agentkit.agent.run(
        prompt,
        config=config,
        workspace=workspace,
        source=args.source,
        tags=dict(args.tag),
        ledger_path=None if args.no_ledger else args.ledger,
    )
    record = result.record
    if result.ledger_error is not None:
        print(f"agentkit: ledger not written: {result.ledger_error}", file=sys.stderr)
    if args.json:
        data = _as_json(record)
        del data["transcript"]
        data["ledger_error"] = result.ledger_error
        print(json.dumps(data, ensure_ascii=False, indent=2))
    elif record.ok:
        print(record.reply)
    else:
        print(f"agentkit: {record.error_kind}: {record.error_message}", file=sys.stderr)
    return 0 if record.ok else 1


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


def _view(args: argparse.Namespace) -> int:
    if args.attachments or args.attachment is not None:
        try:
            return _view_attachments(args)
        except agentkit.agent.AgentKitAgentError as exc:
            detail = exc.args[0]
            if not isinstance(detail, dict):
                detail = {"uid": args.target, "error": str(exc)}
            print(json.dumps(detail), file=sys.stderr)
            return 1
    args.view = args.view or "trace"
    args.start_line = args.start_line or 1
    if (args.target, args.path, args.thread).count(None) != 2:
        raise agentkit.agent.ConfigError(
            "provide exactly one target: positional target, --path, or --thread"
        )
    if args.archive_only or args.source or args.raw:
        uid = args.target if args.target is not None else args.thread
        if (
            not uid
            or args.environment is not None
            or args.base_dir is not None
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
        )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    rendered = agentkit.agent.render_session_view(result, max_chars=args.max_chars)
    if rendered:
        print(rendered)
    return 0


def _parser(extra_commands: dict[str, str] | None = None) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--ledger",
        type=Path,
        default=agentkit.agent.DEFAULT_LEDGER,
        help="Override SQLite ledger path.",
    )
    parser = argparse.ArgumentParser(
        prog="agentkit",
        description="Run sandboxed coding agents and query the shared call ledger.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    calls = commands.add_parser(
        "calls", parents=[common], help="List recorded calls newest-first."
    )
    calls.add_argument("--source", help="Filter by caller label.")
    calls.add_argument("--runner", help="Filter by runner name.")
    calls.add_argument(
        "--since", type=_iso_time, help="Lower ISO 8601 time bound (UTC)."
    )
    calls.add_argument(
        "--until", type=_iso_time, help="Upper ISO 8601 time bound (UTC)."
    )
    calls.add_argument("--limit", type=_positive_int, help="Maximum rows to return.")
    calls.add_argument("--json", action="store_true", help="Emit JSON output.")
    calls.set_defaults(handler=_calls)

    show = commands.add_parser(
        "show", parents=[common], help="Show one call record and its transcript."
    )
    show.add_argument("call_id", help="Recorded call identifier.")
    show.add_argument("--json", action="store_true", help="Emit JSON output.")
    show.set_defaults(handler=_show)

    prune = commands.add_parser(
        "prune",
        parents=[common],
        help="Clear prompt, reply, and transcript blobs older than a cutoff.",
    )
    cutoff = prune.add_mutually_exclusive_group(required=True)
    cutoff.add_argument("--before", type=_iso_time, help="ISO 8601 cutoff time (UTC).")
    cutoff.add_argument(
        "--older-than-days",
        dest="before",
        type=_days_ago,
        metavar="DAYS",
        help="Prune records older than DAYS days.",
    )
    prune.add_argument(
        "--vacuum", action="store_true", help="Run SQLite VACUUM after pruning."
    )
    prune.set_defaults(handler=_prune)

    run = commands.add_parser(
        "run", help="Run one stateless turn inside a read-only bwrap sandbox."
    )
    ledger = run.add_mutually_exclusive_group()
    ledger.add_argument(
        "--ledger",
        type=Path,
        default=agentkit.agent.DEFAULT_LEDGER,
        help="Override SQLite ledger path.",
    )
    ledger.add_argument(
        "--no-ledger", action="store_true", help="Skip recording this call."
    )
    run.add_argument(
        "--runner",
        required=True,
        choices=sorted(agentkit.agent.BUILT_IN_RUNNERS),
        help="Agent CLI backend.",
    )
    run.add_argument("--model", required=True, help="Model identifier.")
    run.add_argument("--effort", default="high", help="Reasoning effort level.")
    run.add_argument(
        "--lane",
        choices=sorted(agentkit.agent.LAUNCH_LANES),
        default=None,
        help="Launch hook routing lane (call, short, or long).",
    )
    run.add_argument(
        "--mount",
        type=_mount,
        action="append",
        default=[],
        help="Read-only mount as /target=/host/path (repeatable).",
    )
    run.add_argument(
        "--cwd",
        default=str(agentkit.agent.DEFAULT_SANDBOX_CWD),
        help="Working directory inside the sandbox (default: /work).",
    )
    run.add_argument(
        "--scratch-dir",
        type=Path,
        help="Host directory for temporary sandbox home folders.",
    )
    run.add_argument(
        "--auth-file",
        type=Path,
        action="append",
        default=[],
        help="Host credential file copied into the sandbox home (repeatable).",
    )
    run.add_argument(
        "--pass-env",
        action="append",
        default=[],
        help="Host environment variable forwarded to the sandbox (repeatable).",
    )
    run.add_argument(
        "--secret-env",
        action="append",
        default=[],
        help="Secret environment variable forwarded and scrubbed (repeatable).",
    )
    run.add_argument(
        "--memory-limit-mb",
        type=_memory_limit_mb,
        default=0,
        help="Memory limit in MB enforced via memrun/cgroup (0 disables; minimum 16).",
    )
    run.add_argument(
        "--timeout", type=float, default=300.0, help="Turn timeout in seconds."
    )
    run.add_argument(
        "--source", default="agentkit", help="Caller label stored in the ledger."
    )
    run.add_argument(
        "--tag",
        type=_pair,
        action="append",
        default=[],
        help="Metadata tag as KEY=VALUE (repeatable).",
    )
    run.add_argument("--json", action="store_true", help="Emit JSON output.")
    run.add_argument("prompt", help="Prompt text, or '-' to read stdin.")
    run.set_defaults(handler=_run)

    view = commands.add_parser(
        "view",
        help="Read a local 3-CLI transcript or a T3 thread at messages, trace, or activity granularity.",
    )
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
    register_subscription_commands(commands)
    for name, description in (extra_commands or {}).items():
        commands.add_parser(name, help=description)
    return parser


def main(
    argv: Sequence[str] | None = None, *, extra_commands: dict[str, str] | None = None
) -> int:
    args = _parser(extra_commands).parse_args(argv)
    try:
        return args.handler(args)
    except agentkit.agent.AgentKitAgentError as exc:
        print(f"agentkit: {exc}", file=sys.stderr)
        return 1


def entrypoint() -> None:
    sys.exit(main())
