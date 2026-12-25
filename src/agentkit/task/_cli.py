from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agentkit.task._mcp import serve_state_mcp
from agentkit.task._skill import run_render_skill
from agentkit.task._store import TaskStore, default_root
from agentkit.task._types import (
    ENV_PROJECT,
    STATES,
    AgentKitTaskError,
    Task,
    TaskEvent,
    ValidationError,
)
from agentkit.task._watch import watch_tasks, watch_thread_rollup


def _read_body_arg(raw: str) -> str:
    if raw == "-":
        try:
            return sys.stdin.read()
        except UnicodeDecodeError as exc:
            raise ValidationError("stdin is not valid UTF-8") from exc
    return raw


def _env_projects() -> list[str]:
    raw = os.environ.get(ENV_PROJECT, "")
    if not raw.strip(" "):
        return []
    return [part.strip(" ") for part in raw.split(",") if part.strip(" ")]


def _format_list_line(task: Task) -> str:
    parts = [task.id, task.state, task.title]
    if task.projects:
        parts.append(f"[{', '.join(task.projects)}]")
    if task.thread_key is not None:
        parts.append(f"thread:{task.thread_key}")
    if task.state == "blocked" and task.ask is not None:
        parts.append(f"ask: {task.ask}")
    elif task.status is not None:
        parts.append(f"status: {task.status}")
    return "  ".join(parts)


def _format_show(task: Task) -> str:
    lines = [
        f"id: {task.id}",
        f"title: {task.title}",
    ]
    if task.overview is not None:
        lines.append(f"overview: {task.overview}")
    lines.append(f"state: {task.state}")
    if task.projects:
        lines.append(f"projects: {', '.join(task.projects)}")
    if task.thread_key is not None:
        lines.append(f"thread_key: {task.thread_key}")
    if task.status is not None:
        lines.append(f"status: {task.status}")
    if task.ask is not None:
        lines.append(f"ask: {task.ask}")
    lines.append(f"created_at: {task.created_at}")
    lines.append(f"updated_at: {task.updated_at}")
    lines.append(f"revision: {task.revision}")
    header = "\n".join(lines)
    if not task.body:
        return header + "\n"
    if task.body.endswith("\n"):
        return f"{header}\n\n{task.body}"
    return f"{header}\n\n{task.body}\n"


def _add_root_arg(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    kwargs: dict[str, Any] = {"help": "Task store root directory."}
    if suppress:
        kwargs["default"] = argparse.SUPPRESS
    parser.add_argument("--root", **kwargs)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit task",
        description="Minimal flat-store Markdown task CLI.",
    )
    _add_root_arg(parser, suppress=False)
    sub = parser.add_subparsers(dest="cmd", required=True)

    list_p = sub.add_parser("list", help="List tasks (hides done by default).")
    _add_root_arg(list_p, suppress=True)
    list_p.add_argument("--all", action="store_true", help="Include done tasks.")
    list_p.add_argument("--state", choices=STATES, help="Filter by state.")
    list_p.add_argument("--project", help="Filter by project label.")
    list_p.add_argument("--thread", dest="thread_key", help="Filter by thread key.")
    list_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    show_p = sub.add_parser("show", help="Show one task.")
    _add_root_arg(show_p, suppress=True)
    show_p.add_argument("id", help="Task ID (e.g. t-1).")
    show_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    create_p = sub.add_parser("create", help="Create a new task.")
    _add_root_arg(create_p, suppress=True)
    create_p.add_argument("--title", required=True, help="One-line task goal.")
    create_p.add_argument(
        "--overview",
        required=True,
        help="Short qualitative summary for readers with no context.",
    )
    create_p.add_argument("--state", choices=STATES, default="todo")
    create_p.add_argument("--ask", help="One-line ask (required when blocked).")
    create_p.add_argument("--status", help="One-line live status.")
    create_p.add_argument("--thread", dest="thread_key", help="Loose thread link.")
    proj_group = create_p.add_mutually_exclusive_group()
    proj_group.add_argument(
        "--project",
        action="append",
        dest="projects",
        help="Optional display/filter project label (repeatable).",
    )
    proj_group.add_argument(
        "--no-project",
        action="store_true",
        help="Ignore AGENTKIT_TASK_PROJECT and leave projects empty.",
    )
    create_p.add_argument("--body", default="", help="Markdown body, or '-' for stdin.")
    create_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    update_p = sub.add_parser("update", help="Update an existing task.")
    _add_root_arg(update_p, suppress=True)
    update_p.add_argument("id", help="Task ID (e.g. t-1).")
    update_p.add_argument("--title", help="Replacement one-line goal.")
    update_p.add_argument("--overview", help="Replacement qualitative summary.")
    update_p.add_argument("--state", choices=STATES, help="New state.")
    update_p.add_argument(
        "--ask", help="One-line ask (required when entering blocked)."
    )
    status_group = update_p.add_mutually_exclusive_group()
    status_group.add_argument("--status", help="Replacement one-line status.")
    status_group.add_argument(
        "--clear-status", action="store_true", help="Clear status."
    )
    thread_group = update_p.add_mutually_exclusive_group()
    thread_group.add_argument(
        "--thread", dest="thread_key", help="Replacement thread key."
    )
    thread_group.add_argument(
        "--clear-thread", action="store_true", help="Clear thread key."
    )
    uproj_group = update_p.add_mutually_exclusive_group()
    uproj_group.add_argument(
        "--project",
        action="append",
        dest="projects",
        help="Replace project labels (repeatable).",
    )
    uproj_group.add_argument(
        "--clear-projects", action="store_true", help="Clear all project labels."
    )
    update_p.add_argument("--body", help="Replacement body, or '-' for stdin.")
    update_p.add_argument(
        "--expected-revision",
        type=int,
        help="Require the task's current revision to match before updating.",
    )
    update_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    delete_p = sub.add_parser("delete", help="Delete a task.")
    _add_root_arg(delete_p, suppress=True)
    delete_p.add_argument("id", help="Task ID (e.g. t-1).")
    delete_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    watch_p = sub.add_parser("watch", help="Stream task change events as JSON lines.")
    _add_root_arg(watch_p, suppress=True)
    watch_p.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="Polling interval in seconds (default: 0.5).",
    )
    watch_p.add_argument(
        "--emit-initial",
        action="store_true",
        help="Emit existing tasks on startup.",
    )
    watch_p.add_argument(
        "--rollup",
        choices=("thread",),
        help="Emit full-snapshot JSON rollup maps at scan boundaries.",
    )
    watch_p.add_argument(
        "--require-root",
        action="store_true",
        help="Fail if the root directory is missing or unreadable.",
    )

    mcp_p = sub.add_parser(
        "state-mcp",
        help="Run a stdio MCP server restricted to reads and state updates.",
    )
    _add_root_arg(mcp_p, suppress=True)

    skill_p = sub.add_parser(
        "render-skill", help="Fill the local-conventions block of SKILL.md."
    )
    local_group = skill_p.add_mutually_exclusive_group(required=True)
    local_group.add_argument("--local", help="Local conventions text.")
    local_group.add_argument(
        "--local-file", help="File with local conventions, or '-' for stdin."
    )
    skill_p.add_argument("--template", help="Template path (default: repo SKILL.md).")
    skill_p.add_argument("--output", help="Write here atomically instead of stdout.")
    return parser


def _resolve_root(raw: str | None) -> Path:
    if raw is None:
        return default_root()
    if not raw.strip():
        raise ValidationError("--root must be non-empty")
    return Path(raw).expanduser()


def _dump_json(
    payload: Any, *, sort_keys: bool = False, ensure_ascii: bool = False
) -> str:
    return json.dumps(payload, ensure_ascii=ensure_ascii, sort_keys=sort_keys)


_Events = list[TaskEvent]


def _cmd_list(args: argparse.Namespace, store: TaskStore, _events: _Events) -> None:
    tasks = store.list(
        include_done=args.all,
        state=args.state,
        project=args.project,
        thread_key=args.thread_key,
    )
    if args.json:
        print(_dump_json([t.to_dict() for t in tasks]))
    else:
        for task in tasks:
            print(_format_list_line(task))


def _cmd_show(args: argparse.Namespace, store: TaskStore, _events: _Events) -> None:
    task = store.get(args.id)
    if args.json:
        print(_dump_json(task.to_dict()))
    else:
        sys.stdout.write(_format_show(task))


def _cmd_create(args: argparse.Namespace, store: TaskStore, events: _Events) -> None:
    if args.no_project:
        projects: list[str] = []
    elif args.projects is not None:
        projects = args.projects
    else:
        projects = _env_projects()
    task = store.create(
        title=args.title,
        overview=args.overview,
        state=args.state,
        body=_read_body_arg(args.body),
        projects=projects,
        thread_key=args.thread_key,
        status=args.status,
        ask=args.ask,
    )
    print(_dump_json(events[-1].to_dict()) if args.json else task.id)


def _cmd_update(args: argparse.Namespace, store: TaskStore, events: _Events) -> None:
    kwargs: dict[str, Any] = {}
    for name in ("title", "overview", "state", "ask"):
        if getattr(args, name) is not None:
            kwargs[name] = getattr(args, name)
    if args.clear_status:
        kwargs["status"] = None
    elif args.status is not None:
        kwargs["status"] = args.status
    if args.clear_thread:
        kwargs["thread_key"] = None
    elif args.thread_key is not None:
        kwargs["thread_key"] = args.thread_key
    if args.clear_projects:
        kwargs["projects"] = ()
    elif args.projects is not None:
        kwargs["projects"] = args.projects
    if args.body is not None:
        kwargs["body"] = _read_body_arg(args.body)
    if not kwargs:
        raise ValidationError("update requires at least one field flag")
    task = store.update(
        args.id,
        expected_revision=args.expected_revision,
        **kwargs,
    )
    if args.json:
        print(_dump_json(events[-1].to_dict()))
    else:
        print(_format_list_line(task))


def _cmd_delete(args: argparse.Namespace, store: TaskStore, events: _Events) -> None:
    removed = store.delete(args.id)
    print(
        _dump_json(events[-1].to_dict())
        if args.json
        else (removed.id if removed is not None else args.id)
    )


_TASK_COMMANDS: dict[str, Callable[[argparse.Namespace, TaskStore, _Events], None]] = {
    "list": _cmd_list,
    "show": _cmd_show,
    "create": _cmd_create,
    "update": _cmd_update,
    "delete": _cmd_delete,
}


def _emit_line(event: TaskEvent) -> None:
    print(_dump_json(event.to_dict(), ensure_ascii=True), flush=True)


def _emit_rollup(rollup: dict[str, str]) -> None:
    print(_dump_json(rollup, sort_keys=True, ensure_ascii=True), flush=True)


def _report_error(path: Path, exc: Exception) -> None:
    print(f"agentkit task: {path.name}: {exc}", file=sys.stderr, flush=True)


def _cmd_watch(args: argparse.Namespace) -> None:
    root = _resolve_root(getattr(args, "root", None))
    try:
        if args.rollup == "thread":
            watch_thread_rollup(
                root,
                _emit_rollup,
                interval=args.interval,
                require_root=args.require_root,
                on_error=_report_error,
            )
        else:
            watch_tasks(
                root,
                _emit_line,
                interval=args.interval,
                emit_initial=args.emit_initial,
                require_root=args.require_root,
                on_error=_report_error,
            )
    except KeyboardInterrupt:
        pass


def _cmd_state_mcp(args: argparse.Namespace) -> None:
    root = _resolve_root(getattr(args, "root", None))
    try:
        serve_state_mcp(root)
    except KeyboardInterrupt:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.cmd == "render-skill":
            run_render_skill(
                local=args.local,
                local_file=args.local_file,
                template=args.template,
                output=args.output,
            )
        elif args.cmd == "watch":
            _cmd_watch(args)
        elif args.cmd == "state-mcp":
            _cmd_state_mcp(args)
        else:
            events: _Events = []
            root = _resolve_root(getattr(args, "root", None))
            store = TaskStore(root, on_event=events.append)
            _TASK_COMMANDS[args.cmd](args, store, events)
    except (AgentKitTaskError, OSError) as exc:
        print(f"agentkit task: {exc}", file=sys.stderr)
        return 1
    return 0


def entrypoint() -> int:
    return main()
