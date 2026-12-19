"""Discord-free taskboard domain, codec, sorting/paging, and command provider."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import unquote

from agentkit._markdown import render
from agentkit.chat._subprocess import clip_text, terminate_async_group
from agentkit.chat._validate import command as validate_command
from agentkit.chat._validate import positive_int, seconds

TaskState = Literal["blocked", "in_progress", "todo", "done"]
BoardFilter = Literal["active", "blocked", "in_progress", "todo", "done"]
BoardAction = Literal["t", "f", "p", "r", "n"]

CUSTOM_ID_PREFIX = "tb:"
CUSTOM_ID_MAX_LEN = 100
MAX_CONTENT_LEN = 3800
_TERM_GRACE = 1.0
_CMD_NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_ID_NUM_RE = re.compile(r"(\d+)$")
_TITLE_ESC_RE = re.compile(r"([\\*])")
_PROJECT_HASH_RE = re.compile(r"^[0-9a-f]{16}$")
_CONFIG_KEYS = frozenset({"command", "command_name", "timeout", "page_size"})

STATE_ORDER: dict[TaskState, int] = {
    "blocked": 0,
    "in_progress": 1,
    "todo": 2,
    "done": 3,
}
ICONS: dict[TaskState, str] = {
    "blocked": "🔔",
    "in_progress": "⏩",
    "todo": "📋",
    "done": "✅",
}
FILTERS: tuple[tuple[BoardFilter, str, str], ...] = (
    ("active", "a", "未完成"),
    ("blocked", "b", "卡住"),
    ("in_progress", "i", "进行中"),
    ("todo", "t", "待办"),
    ("done", "d", "已完成"),
)
FILTER_CODE = {name: code for name, code, _ in FILTERS}
CODE_FILTER = {code: name for name, code, _ in FILTERS}


class TaskboardError(RuntimeError):
    """Raised when loading tasks for the Discord taskboard fails."""


@dataclass(frozen=True, slots=True)
class TaskItem:
    id: str
    title: str
    state: TaskState
    projects: tuple[str, ...] = ()
    thread_key: str | None = None
    overview: str | None = None
    status: str | None = None
    ask: str | None = None
    body: str = ""
    updated_at: str = ""


@dataclass(frozen=True, slots=True)
class BoardState:
    filter: BoardFilter = "active"
    page: int = 0
    expanded: str | None = None
    project: str | None = None
    project_hash: str | None = None


@dataclass(frozen=True, slots=True)
class BoardCounts:
    blocked: int
    in_progress: int
    todo: int
    done: int


@dataclass(frozen=True, slots=True)
class BoardPage:
    state: BoardState
    counts: BoardCounts
    items: tuple[TaskItem, ...]
    total_items: int
    total_pages: int


def _check_timeout(timeout: object) -> float:
    try:
        return seconds(timeout, "timeout")
    except (TypeError, ValueError):
        raise ValueError("timeout must be a finite positive number") from None


@dataclass(frozen=True, slots=True)
class TaskboardConfig:
    command: tuple[str, ...]
    command_name: str = "taskboard"
    timeout: float = 10.0
    page_size: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.command, tuple):
            raise TypeError("command must be a tuple of non-empty strings")
        validate_command(self.command, "command")
        if not isinstance(self.command_name, str) or not _CMD_NAME_RE.fullmatch(
            self.command_name
        ):
            raise ValueError("command_name must match ^[a-z0-9_-]{1,32}$")
        _check_timeout(self.timeout)
        try:
            positive_int(self.page_size, "page_size", max_value=8)
        except (TypeError, ValueError):
            raise ValueError("page_size must be between 1 and 8") from None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> TaskboardConfig:
        """Build a validated `TaskboardConfig` from a parsed config mapping."""
        unknown = sorted(set(data) - _CONFIG_KEYS)
        if unknown:
            raise ValueError(f"config.taskboard has unknown keys: {', '.join(unknown)}")
        cmd = validate_command(data.get("command"), "config.taskboard.command")
        raw_timeout = data.get("timeout", 10.0)
        return cls(
            command=cmd,
            command_name=data.get("command_name", "taskboard"),
            timeout=_check_timeout(raw_timeout),
            page_size=data.get("page_size", 8),
        )


def _esc(val: str, *, escape_tilde: bool = False) -> str:
    out = val.replace("%", "%25").replace(":", "%3A")
    return "%7E" + out[1:] if escape_tilde and out.startswith("~") else out


def _project_hash(project: str) -> str:
    return hashlib.sha256(project.encode("utf-8")).hexdigest()[:16]


def _unq(val: str) -> str | None:
    if not val:
        return None
    try:
        return unquote(val, errors="strict") or None
    except UnicodeDecodeError:
        return None


def encode_action(
    action: BoardAction, state: BoardState, *, task_id: str | None = None
) -> str:
    """Encode action + next `BoardState` into a `<= 100`-char `tb:` custom_id."""
    if (
        state.filter not in FILTER_CODE
        or isinstance(state.page, bool)
        or state.page < 0
    ):
        raise ValueError("invalid board state")
    fc, pg = FILTER_CODE[state.filter], str(state.page)
    if state.project:
        proj_parts: tuple[str, ...] = (
            _esc(state.project, escape_tilde=True),
            f"~{_project_hash(state.project)}",
        )
    elif state.project_hash is not None:
        if not _PROJECT_HASH_RE.fullmatch(state.project_hash):
            raise ValueError("invalid project_hash")
        proj_parts = (f"~{state.project_hash}",)
    else:
        proj_parts = ("",)
    if action == "t":
        if not task_id or state.expanded not in (None, task_id):
            raise ValueError("row toggle requires task_id and matching expanded state")
        fl, qr = ("1" if state.expanded == task_id else "0"), _esc(task_id)
        for pp in proj_parts:
            if len(cid := f"tb:t:{qr}:{fc}:{pg}:{fl}:{pp}") <= CUSTOM_ID_MAX_LEN:
                return cid
        tid_hash = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:16]
        for pp in proj_parts:
            if len(cid := f"tb:t:{tid_hash}:{fc}:{pg}:0:{pp}") <= CUSTOM_ID_MAX_LEN:
                return cid
        raise ValueError("custom_id exceeds 100 characters")
    qe = _esc(state.expanded) if state.expanded else ""
    cands = [(qe, pp) for pp in proj_parts] + (
        [("", pp) for pp in proj_parts] if qe else []
    )
    for ep, pp in cands:
        if len(cid := f"tb:{action}:{fc}:{pg}:{ep}:{pp}") <= CUSTOM_ID_MAX_LEN:
            return cid
    raise ValueError("custom_id exceeds 100 characters")


def decode_action(custom_id: str) -> BoardState | None:
    """Decode a `tb:` custom_id into `BoardState`, or None."""
    if (
        not isinstance(custom_id, str)
        or not custom_id.startswith(CUSTOM_ID_PREFIX)
        or len(custom_id) > CUSTOM_ID_MAX_LEN
    ):
        return None
    parts = custom_id[3:].split(":")
    act = parts[0] if parts else ""
    if act == "t" and len(parts) == 6:
        _, qr, fc, pg, fl, qp = parts
        rid = _unq(qr)
        if rid is None or fl not in ("0", "1"):
            return None
        exp: str | None = rid if fl == "1" else None
    elif act in ("f", "p", "r", "n") and len(parts) == 5:
        _, fc, pg, qe, qp = parts
        exp = _unq(qe)
        if qe and exp is None:
            return None
    else:
        return None
    bf = CODE_FILTER.get(fc)
    if bf is None or not (pg.isascii() and pg.isdigit()):
        return None
    proj: str | None = None
    proj_hash: str | None = None
    if qp.startswith("~"):
        if not _PROJECT_HASH_RE.fullmatch(qp[1:]):
            return None
        proj_hash = qp[1:]
    elif qp:
        proj = _unq(qp)
        if proj is None:
            return None
    return BoardState(bf, int(pg), exp, proj, proj_hash)


def opt_str(val: object) -> str | None:
    return val.strip() or None if isinstance(val, str) else None


def _parse_projects(val: object) -> tuple[str, ...]:
    if isinstance(val, str):
        return (s,) if (s := val.strip()) else ()
    if not isinstance(val, list):
        return ()
    return tuple(
        dict.fromkeys(s for x in val if isinstance(x, str) and (s := x.strip()))
    )


def parse_tasks(raw: object) -> list[TaskItem]:
    """Defensively parse a JSON list of task dicts into `TaskItem` instances."""
    if not isinstance(raw, list):
        raise TaskboardError("taskboard command output must be a JSON list")
    items: list[TaskItem] = []
    seen: set[str] = set()
    for row in raw:
        if not isinstance(row, dict):
            continue
        tid, title, st = (
            opt_str(row.get("id")),
            opt_str(row.get("title")),
            row.get("state"),
        )
        if tid is None or title is None or st not in STATE_ORDER or tid in seen:
            continue
        seen.add(tid)
        items.append(
            TaskItem(
                id=tid,
                title=title,
                state=st,
                projects=_parse_projects(row.get("projects")),
                thread_key=opt_str(row.get("thread_key")),
                overview=opt_str(row.get("overview")),
                status=opt_str(row.get("status")),
                ask=opt_str(row.get("ask")),
                body=opt_str(row.get("body")) or "",
                updated_at=opt_str(row.get("updated_at")) or "",
            )
        )
    return items


class CommandTaskProvider:
    """Run a local command returning a JSON list of task dicts."""

    def __init__(self, command: Sequence[str], *, timeout: float = 10.0) -> None:
        self._command = validate_command(command, "command")
        self._timeout = _check_timeout(timeout)

    async def fetch_tasks(self) -> list[TaskItem]:
        try:
            proc = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise TaskboardError(f"failed to run taskboard command: {exc}") from exc
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=self._timeout)
        except TimeoutError:
            await terminate_async_group(proc, grace=_TERM_GRACE)
            raise TaskboardError(
                f"command timed out after {self._timeout:g}s"
            ) from None
        except asyncio.CancelledError:
            await terminate_async_group(proc, grace=_TERM_GRACE)
            raise
        if proc.returncode != 0:
            msg = " ".join(err.decode("utf-8", errors="replace").split())
            tail = f": {clip_text(msg, 200)}" if msg else ""
            raise TaskboardError(f"command exited with code {proc.returncode}{tail}")
        try:
            raw = json.loads(out.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise TaskboardError(f"command returned invalid JSON: {exc.msg}") from None
        return parse_tasks(raw)


def _parse_ts(val: str) -> datetime | None:
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(val[:-1] + "+00:00" if val.endswith("Z") else val)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def rel_age(updated_at: str, now: datetime | None = None) -> str | None:
    dt = _parse_ts(updated_at)
    if dt is None:
        return None
    ref = datetime.now(UTC) if now is None else now.astimezone(UTC)
    sec = int((ref - dt).total_seconds())
    if sec < 60:
        return "just now"
    if sec < 3600:
        return f"{sec // 60}m"
    return f"{sec // 3600}h" if sec < 86400 else f"{sec // 86400}d"


@dataclass(frozen=True, slots=True)
class _Desc:
    value: Any

    def __lt__(self, other: _Desc) -> bool:
        return bool(self.value > other.value)


def _sort_key(task: TaskItem) -> tuple[int, _Desc, _Desc]:
    dt = _parse_ts(task.updated_at)
    ts = (
        (1, dt.timestamp(), task.updated_at)
        if dt
        else (0 if task.updated_at else -1, 0.0, task.updated_at)
    )
    m = _ID_NUM_RE.search(task.id)
    idk = (1, int(m.group(1)), task.id) if m else (0, 0, task.id)
    return (STATE_ORDER[task.state], _Desc(ts), _Desc(idk))


def prepare_board(
    tasks: Sequence[TaskItem], state: BoardState, *, page_size: int = 8
) -> BoardPage:
    """Filter, count, sort, and slice tasks for `state`."""
    size = max(1, min(page_size, 8))
    dedup: dict[str, TaskItem] = {}
    for task in tasks:
        dedup.setdefault(task.id, task)
    eff_project = state.project
    eff_hash = None if eff_project else state.project_hash
    if eff_project:
        scoped = [t for t in dedup.values() if eff_project in t.projects]
    elif eff_hash:
        matched = sorted(
            {
                p
                for t in dedup.values()
                for p in t.projects
                if _project_hash(p) == eff_hash
            }
        )
        if len(matched) == 1:
            eff_project, eff_hash = matched[0], None
            scoped = [t for t in dedup.values() if eff_project in t.projects]
        elif matched:
            mset = set(matched)
            scoped = [t for t in dedup.values() if any(p in mset for p in t.projects)]
        else:
            scoped = []
    else:
        scoped = list(dedup.values())
    counts = BoardCounts(
        sum(t.state == "blocked" for t in scoped),
        sum(t.state == "in_progress" for t in scoped),
        sum(t.state == "todo" for t in scoped),
        sum(t.state == "done" for t in scoped),
    )
    filtered = sorted(
        (
            t
            for t in scoped
            if (
                t.state != "done"
                if state.filter == "active"
                else t.state == state.filter
            )
        ),
        key=_sort_key,
    )
    pages = math.ceil(len(filtered) / size) if filtered else 0
    pg = max(0, min(state.page, max(pages - 1, 0)))
    items = tuple(filtered[pg * size : (pg + 1) * size])
    exp = state.expanded if any(t.id == state.expanded for t in items) else None
    return BoardPage(
        BoardState(state.filter, pg, exp, eff_project, eff_hash),
        counts,
        items,
        len(filtered),
        pages,
    )


def filter_projects(names: Sequence[str], current: str = "") -> list[str]:
    """Return up to 25 distinct project labels matching `current`."""
    needle = current.strip().casefold()
    distinct = sorted({p for p in names if p})
    if not needle:
        return distinct[:25]
    matched = [n for n in distinct if needle in n.casefold()]
    matched.sort(key=lambda n: (not n.casefold().startswith(needle), n))
    return matched[:25]


def collect_projects(tasks: Sequence[TaskItem], current: str = "") -> list[str]:
    """Return up to 25 distinct project labels from `tasks` matching `current`."""
    return filter_projects([p for t in tasks for p in t.projects if p], current)


def safe_title(title: str, limit: int = 120) -> str:
    return clip_text(_TITLE_ESC_RE.sub(r"\\\1", " ".join(title.split())), limit)


def format_header(page: BoardPage) -> str:
    head = render("chat/board#title")
    if page.state.project:
        head += f" · [{clip_text(page.state.project, 60)}]"
    elif page.state.project_hash:
        head += " · [项目筛选]"
    c = page.counts
    meta = f"🔔 {c.blocked}  ⏩ {c.in_progress}  📋 {c.todo}"
    if c.done > 0:
        meta += f"  ✅ {c.done}"
    if page.total_pages > 1:
        meta += f" · 第 {page.state.page + 1}/{page.total_pages} 页"
    return f"{head}\n{meta}"


def format_details(
    task: TaskItem,
    resolve: Callable[[str | None], str | None] | None,
    now: datetime | None,
) -> str:
    meta = [render("chat/board#id", value=clip_text(task.id, 60))]
    if task.projects:
        meta.append(f"[{clip_text(', '.join(task.projects), 80)}]")
    if age := rel_age(task.updated_at, now):
        meta.append(age)
    if resolve and (mention := resolve(task.thread_key)):
        meta.append(mention)

    def _quote(text: str, prefix: str = "") -> str:
        ls = text.splitlines() or [text]
        return "\n".join(
            render("chat/board#quote", text=line) for line in [prefix + ls[0], *ls[1:]]
        )

    lines = [" · ".join(meta)]
    if task.state == "blocked" and task.ask:
        lines.append(_quote(clip_text(task.ask, 500), "🔔 "))
    if task.overview:
        lines.append(clip_text(task.overview, 800))
    if task.status:
        lines.append(_quote(clip_text(task.status, 500)))
    if len(lines) == 1:
        lines.append(clip_text(task.body, 300) if task.body else "暂无补充说明")
    return clip_text("\n".join(lines), 1800)
