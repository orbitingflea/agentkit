"""CLI wiring for subscribe, unsubscribe, subscriptions, and restoration commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit.agent._errors import ConfigError

if TYPE_CHECKING:
    from agentkit.agent._sub_scope import SubscriptionScope


def _nonneg_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from exc
    if value < 0 or value >= 2**63:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer: {text!r}")
    return value


def _allow_spec(text: str) -> tuple[str, str]:
    from agentkit.agent._sub_scope import validate_allow_name

    name, sep, path = text.partition("=")
    if not sep or not path.strip():
        raise argparse.ArgumentTypeError(f"expected NAME=PATH: {text!r}")
    try:
        clean_name = validate_allow_name(name.strip())
    except ConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return clean_name, path.strip()


def _default_spec(text: str) -> tuple[str, str]:
    from agentkit.agent._sub_scope import LAUNCH_KINDS

    launch, sep, path = text.partition("=")
    if not sep or launch not in LAUNCH_KINDS or not path.strip():
        raise argparse.ArgumentTypeError(
            f"expected <launch>=<path> with launch in {{{', '.join(sorted(LAUNCH_KINDS))}}}: {text!r}"
        )
    return launch, path.strip()


def _read_event_stdin() -> dict[str, Any]:
    try:
        parsed = json.loads(sys.stdin.read())
    except (ValueError, RecursionError) as exc:
        raise ConfigError(f"invalid HookEvent JSON on stdin: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError("HookEvent on stdin must be a JSON object")
    return parsed


def _cli_scope(
    args: argparse.Namespace, attr: str
) -> tuple[SubscriptionScope, Path | None, str | None]:
    from agentkit.agent._sub_scope import resolve_subscription_scope, scope_from_event

    if not args.event:
        return resolve_subscription_scope(getattr(args, attr)), None, None
    ev = _read_event_stdin()
    cwd_raw, sid_raw = ev.get("cwd"), ev.get("session_id")
    return (
        scope_from_event(ev),
        Path(cwd_raw) if isinstance(cwd_raw, str) and cwd_raw.strip() else None,
        sid_raw if isinstance(sid_raw, str) and sid_raw.strip() else None,
    )


def _cmd_subscribe(args: argparse.Namespace) -> int:
    from agentkit.agent._sub_store import subscribe

    scope, cwd, sid = _cli_scope(args, "to")
    for entry in subscribe(
        scope, args.paths, home=args.home, cwd=cwd, session_id=sid
    ).entries:
        print(entry)
    return 0


def _cmd_unsubscribe(args: argparse.Namespace) -> int:
    from agentkit.agent._sub_store import unsubscribe

    scope, cwd, _ = _cli_scope(args, "to")
    state = unsubscribe(scope, args.paths, home=args.home, cwd=cwd)
    for entry in state.entries if state is not None else ():
        print(entry)
    return 0


def _cmd_subscriptions(args: argparse.Namespace) -> int:
    from agentkit.agent._sub_store import read_subscriptions

    scope, _, _ = _cli_scope(args, "of")
    state = read_subscriptions(scope, home=args.home)
    entries = list(state.entries) if state is not None else []
    if args.json:
        payload: dict[str, Any] = {
            "scope": scope.scope_id,
            "token": scope.token,
            "entries": entries,
            "last_session_id": state.last_session_id if state else None,
            "updated_at": state.updated_at if state else None,
        }
        if state is not None and state.allowlist is not None:
            payload["allowlist"] = dict(state.allowlist)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    for entry in entries:
        print(entry)
    return 0


def _cmd_restoration(args: argparse.Namespace) -> int:
    from agentkit.agent._sub_restore import run_restoration

    ctx = run_restoration(
        _read_event_stdin(),
        note=args.note,
        defaults=args.defaults,
        allowlist=args.allowlist or None,
        max_nudges=args.max_nudges,
        home=args.home,
    )
    if ctx is not None and ctx.strip():
        print(json.dumps({"context": ctx}, ensure_ascii=False))
    return 0


_SUB_SPECS = {
    "subscribe": (
        "--to",
        "Add regular file paths to a subscription list.",
        _cmd_subscribe,
    ),
    "unsubscribe": (
        "--to",
        "Remove file paths from a subscription list.",
        _cmd_unsubscribe,
    ),
    "subscriptions": (
        "--of",
        "List subscribed file paths for a scope.",
        _cmd_subscriptions,
    ),
}


def _configure_sub_command(parser: argparse.ArgumentParser, name: str) -> None:
    flag, _, handler = _SUB_SPECS[name]
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(flag, help="Opaque T3 target token or raw session id.")
    target.add_argument(
        "--event", action="store_true", help="Read HookEvent JSON from stdin."
    )
    parser.add_argument("--home", type=Path, help="Override home directory for state.")
    if name == "subscriptions":
        parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    else:
        parser.add_argument("paths", nargs="+", metavar="path", help="File paths.")
    parser.set_defaults(handler=handler)


def _configure_restoration(restore: argparse.ArgumentParser) -> None:
    from agentkit.agent._sub_restore import DEFAULT_MAX_NUDGES

    restore.add_argument(
        "--note", help="Policy note text included in PostCompact header."
    )
    restore.add_argument(
        "--default",
        dest="defaults",
        type=_default_spec,
        action="append",
        default=[],
        metavar="LAUNCH=PATH",
        help="Seed PATH for brand-new scopes matching LAUNCH (repeatable).",
    )
    restore.add_argument(
        "--allow",
        dest="allowlist",
        type=_allow_spec,
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Restrict subscriptions for this scope to NAME=PATH entries (repeatable).",
    )
    restore.add_argument(
        "--max-nudges",
        type=_nonneg_int,
        default=DEFAULT_MAX_NUDGES,
        help=f"Maximum unread-file nudges on PostTool (default: {DEFAULT_MAX_NUDGES}).",
    )
    restore.add_argument("--home", type=Path, help="Override home directory for state.")
    restore.set_defaults(handler=_cmd_restoration)


def build_subscription_parser(name: str) -> argparse.ArgumentParser:
    """Build a standalone ArgumentParser for one subscription or restoration subcommand."""
    parser = argparse.ArgumentParser(prog=f"agentkit {name}")
    if name == "restoration":
        _configure_restoration(parser)
    else:
        _configure_sub_command(parser, name)
    return parser


def register_subscription_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register subscribe, unsubscribe, subscriptions, and restoration subcommands."""
    for name, (_, help_text, _) in _SUB_SPECS.items():
        _configure_sub_command(commands.add_parser(name, help=help_text), name)
    restore = commands.add_parser(
        "restoration",
        help="Emit subscription startup and post-compaction hook context.",
    )
    _configure_restoration(restore)
