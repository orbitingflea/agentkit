# Thin ledger CLI: list calls, show one call, and prune old payloads.

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import agentkit.agent
from agentkit.agent._platform import IS_WINDOWS

if TYPE_CHECKING:
    from datetime import datetime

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
_COMMAND_HELP: tuple[tuple[str, str], ...] = (
    ("calls", "List recorded calls newest-first."),
    ("show", "Show one call record and its transcript."),
    ("prune", "Clear prompt, reply, and transcript blobs older than a cutoff."),
    (
        "run",
        "Run one stateless turn inside a sandbox (bwrap, or Microsoft MXC on Windows).",
    ),
    (
        "view",
        "Read a local 3-CLI transcript or a T3 thread at messages, trace, or activity granularity.",
    ),
    ("subscribe", "Add regular file paths to a subscription list."),
    ("unsubscribe", "Remove file paths from a subscription list."),
    ("subscriptions", "List subscribed file paths for a scope."),
    ("restoration", "Emit subscription startup and post-compaction hook context."),
)
_SUB_COMMANDS = frozenset({"subscribe", "unsubscribe", "subscriptions", "restoration"})


def _iso_time(text: str) -> datetime:
    from datetime import UTC, datetime

    # A time without an offset means UTC.
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid ISO 8601 time: {text!r}") from exc
    return moment if moment.utcoffset() is not None else moment.replace(tzinfo=UTC)


def _days_ago(text: str) -> datetime:
    import math
    from datetime import UTC, datetime, timedelta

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
    from dataclasses import asdict, fields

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
    import json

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
    import json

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
    from agentkit.agent._types import MIN_MEMORY_LIMIT_MB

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
    import json
    from pathlib import PurePosixPath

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


def _add_ledger_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ledger",
        type=Path,
        default=agentkit.agent.DEFAULT_LEDGER,
        help="Override SQLite ledger path.",
    )


def _configure_calls(calls: argparse.ArgumentParser) -> None:
    _add_ledger_arg(calls)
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


def _configure_show(show: argparse.ArgumentParser) -> None:
    _add_ledger_arg(show)
    show.add_argument("call_id", help="Recorded call identifier.")
    show.add_argument("--json", action="store_true", help="Emit JSON output.")
    show.set_defaults(handler=_show)


def _configure_prune(prune: argparse.ArgumentParser) -> None:
    _add_ledger_arg(prune)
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


def _configure_run(run: argparse.ArgumentParser) -> None:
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
        help="Read-only mount as /target=/host/path (repeatable). On Windows the agent"
        " sees the host path, and /target only names the mount for --cwd.",
    )
    run.add_argument(
        "--cwd",
        default=str(agentkit.agent.DEFAULT_SANDBOX_CWD),
        help="Working directory as a sandbox path (default: /work, an empty directory).",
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
        help="Hard memory limit in MB for the whole process tree, enforced by memrun or"
        " a Windows Job Object (0 disables; minimum 16).",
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


_LOCAL_CONFIGURERS: dict[str, Callable[[argparse.ArgumentParser], None]] = {
    "calls": _configure_calls,
    "show": _configure_show,
    "prune": _configure_prune,
    "run": _configure_run,
}


def _root_parser(
    extra_commands: dict[str, str] | None = None,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit",
        description="Run sandboxed coding agents and query the shared call ledger.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in _COMMAND_HELP:
        if not IS_WINDOWS or name in _LOCAL_CONFIGURERS:
            commands.add_parser(name, help=help_text)
    for name, description in (extra_commands or {}).items():
        commands.add_parser(name, help=description)
    return parser


def _parser(extra_commands: dict[str, str] | None = None) -> argparse.ArgumentParser:
    from agentkit.agent._sub_cli import register_subscription_commands
    from agentkit.agent._view_cli import configure_view_parser

    parser = argparse.ArgumentParser(
        prog="agentkit",
        description="Run sandboxed coding agents and query the shared call ledger.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in _COMMAND_HELP:
        if name in _LOCAL_CONFIGURERS:
            _LOCAL_CONFIGURERS[name](commands.add_parser(name, help=help_text))
        elif name == "view":
            configure_view_parser(commands.add_parser(name, help=help_text))
    register_subscription_commands(commands)
    for name, description in (extra_commands or {}).items():
        commands.add_parser(name, help=description)
    return parser


def _build_command_parser(name: str) -> argparse.ArgumentParser:
    if name in _SUB_COMMANDS:
        from agentkit.agent._sub_cli import build_subscription_parser

        return build_subscription_parser(name)
    if name == "view":
        from agentkit.agent._view_cli import build_view_parser

        return build_view_parser()
    parser = argparse.ArgumentParser(prog=f"agentkit {name}")
    _LOCAL_CONFIGURERS[name](parser)
    return parser


_KNOWN_COMMANDS = frozenset(name for name, _ in _COMMAND_HELP)


def use_utf8_streams() -> None:
    # Python gives Windows pipes and files the legacy code page, unlike the console.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors=stream.errors)


def main(
    argv: Sequence[str] | None = None, *, extra_commands: dict[str, str] | None = None
) -> int:
    if IS_WINDOWS:
        use_utf8_streams()
    args_list = list(sys.argv[1:] if argv is None else argv)
    cmd = args_list[0] if args_list else ""
    if IS_WINDOWS and cmd in _KNOWN_COMMANDS and cmd not in _LOCAL_CONFIGURERS:
        print(f"agentkit: {cmd} is not supported on Windows", file=sys.stderr)
        return 1
    if cmd in _KNOWN_COMMANDS:
        args = _build_command_parser(cmd).parse_args(args_list[1:])
    elif (
        not args_list
        or cmd in {"-h", "--help"}
        or not (_KNOWN_COMMANDS & set(args_list))
    ):
        args = _root_parser(extra_commands).parse_args(args_list)
    else:
        args = _parser(extra_commands).parse_args(args_list)
    try:
        return args.handler(args)
    except agentkit.agent.AgentKitAgentError as exc:
        print(f"agentkit: {exc}", file=sys.stderr)
        return 1


def entrypoint() -> None:
    sys.exit(main())


def _looks_like_path(target: str) -> bool:
    from agentkit.agent._view_cli import _looks_like_path as impl

    return impl(target)


def _view(args: argparse.Namespace) -> int:
    from agentkit.agent._view_cli import _view as impl

    return impl(args)
