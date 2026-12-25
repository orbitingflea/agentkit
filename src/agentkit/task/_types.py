from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

TaskState = Literal["todo", "in_progress", "blocked", "done"]
STATES: tuple[TaskState, ...] = ("todo", "in_progress", "blocked", "done")
_STATE_SET: frozenset[str] = frozenset(STATES)

ENV_ROOT = "AGENTKIT_TASK_ROOT"
ENV_PROJECT = "AGENTKIT_TASK_PROJECT"

# Reported limits shown in errors; enforcement allows 20% headroom for rounding.
MAX_TITLE_CHARS = 60
MAX_OVERVIEW_CHARS = 400
MAX_STATUS_CHARS = 150
MAX_ASK_CHARS = 150
MAX_BODY_CHARS = 5_000

_LENGTH_LIMITS: tuple[tuple[str, int, int], ...] = tuple(
    (field, limit, (limit * 6) // 5)
    for field, limit in (
        ("title", MAX_TITLE_CHARS),
        ("overview", MAX_OVERVIEW_CHARS),
        ("status", MAX_STATUS_CHARS),
        ("ask", MAX_ASK_CHARS),
        ("body", MAX_BODY_CHARS),
    )
)

TASK_ID_RE: re.Pattern[str] = re.compile(r"^t-([1-9][0-9]*)$")
_TIMESTAMP_RE: re.Pattern[str] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$"
)
_UTC_EPOCH: datetime = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC: datetime = datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
_MAX_UTC_STR = "9999-12-31T23:59:59.999999Z"


_SURROGATE_RE: re.Pattern[str] = re.compile(r"[\ud800-\udfff]")
_DISALLOWED_INLINE_RE: re.Pattern[str] = re.compile(
    r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u2028\u2029]"
)


def _has_surrogate(text: str) -> bool:
    return not text.isascii() and _SURROGATE_RE.search(text) is not None


class AgentKitTaskError(Exception):
    """Base error for agentkit-task operations."""


class ValidationError(AgentKitTaskError):
    """Raised when task data or arguments violate contract invariants."""


class TaskNotFoundError(AgentKitTaskError):
    """Raised when a requested task ID does not exist."""


class ConflictError(AgentKitTaskError):
    """Raised when a compare-and-swap precondition fails."""


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    title: str
    state: TaskState
    created_at: str
    updated_at: str
    body: str = ""
    projects: tuple[str, ...] = ()
    thread_key: str | None = None
    status: str | None = None
    ask: str | None = None
    overview: str | None = None
    revision: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "overview": self.overview,
            "state": self.state,
            "projects": list(self.projects),
            "thread_key": self.thread_key,
            "status": self.status,
            "ask": self.ask,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "revision": self.revision,
            "body": self.body,
        }


@dataclass(frozen=True, slots=True)
class TaskEvent:
    task_id: str
    old: Task | None
    new: Task | None
    notify: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "old": None if self.old is None else self.old.to_dict(),
            "new": None if self.new is None else self.new.to_dict(),
            "notify": self.notify,
        }


def should_notify(old: Task | None, new: Task | None) -> bool:
    if new is None or new.state != "blocked":
        return False
    return old is None or old.state != "blocked" or old.ask != new.ask


def task_number(task_id: str) -> int:
    if not isinstance(task_id, str):
        raise ValidationError(f"invalid task id: {task_id!r}")
    match = TASK_ID_RE.fullmatch(task_id)
    if match is None:
        raise ValidationError(f"invalid task id: {task_id!r}")
    try:
        return int(match.group(1))
    except ValueError as exc:
        raise ValidationError(f"invalid task id: {task_id!r}") from exc


def validate_task_id(task_id: str) -> str:
    task_number(task_id)
    return task_id


def validate_state(state: str) -> TaskState:
    if not isinstance(state, str) or state not in _STATE_SET:
        raise ValidationError(f"invalid state {state!r}; expected one of {STATES}")
    return cast(TaskState, state)


_TOO_LONG_HINTS: dict[str, str] = {
    "title": (
        "Raise the abstraction level instead of compressing wording: drop "
        "details, steps, dates, paths, numbers, and codenames so it only names "
        "the core topic (or split the task)."
    ),
    "overview": (
        "Raise the abstraction level instead of compressing wording: drop "
        "technical details, branches, numbers, and codenames, move them to "
        "body, and keep only a qualitative summary."
    ),
    "status": "Keep wording natural and move extra detail to body.",
    "ask": "Keep wording natural and move extra detail to body.",
}


def _check_max_length(
    value: str, field: str, *, reported_limit: int, hard_limit: int
) -> None:
    if len(value) <= hard_limit:
        return
    hint = _TOO_LONG_HINTS.get(field)
    if hint is None:
        raise ValidationError(
            f"{field} exceeds maximum length of {reported_limit} characters "
            f"(got {len(value)})"
        )
    raise ValidationError(
        f"{field} exceeds {reported_limit} characters (got {len(value)}). {hint}"
    )


def validate_field_lengths(
    *,
    title: str | None = None,
    overview: str | None = None,
    status: str | None = None,
    ask: str | None = None,
    body: str | None = None,
) -> None:
    values = (title, overview, status, ask, body)
    for (field, reported, hard), value in zip(_LENGTH_LIMITS, values, strict=True):
        if value is not None:
            _check_max_length(value, field, reported_limit=reported, hard_limit=hard)


def validate_inline(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be a string")
    if (
        not value.isprintable()
        if value.isascii()
        else _DISALLOWED_INLINE_RE.search(value) is not None
    ):
        raise ValidationError(
            f"{field} must be a single line without control characters or surrogates"
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValidationError(f"{field} must be non-empty")
    return cleaned


def validate_optional_inline(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    return validate_inline(value, field)


def validate_projects(projects: Sequence[str] | None) -> tuple[str, ...]:
    if projects is None:
        return ()
    if isinstance(projects, (str, bytes, bytearray, memoryview, Mapping)):
        raise ValidationError("projects must be a sequence of strings")
    try:
        items = iter(projects)
    except TypeError as exc:
        raise ValidationError("projects must be a sequence of strings") from exc
    result: list[str] = []
    seen: set[str] = set()
    for raw in items:
        label = validate_inline(raw, "project")
        if label not in seen:
            seen.add(label)
            result.append(label)
    return tuple(result)


def validate_body(body: str) -> str:
    if not isinstance(body, str):
        raise ValidationError("body must be a string")
    if "\x00" in body:
        raise ValidationError("body must not contain NUL bytes")
    if _has_surrogate(body):
        raise ValidationError("body must not contain lone UTF-16 surrogates")
    return body


def parse_timestamp(value: str, field: str = "timestamp") -> datetime:
    if not isinstance(value, str) or _TIMESTAMP_RE.fullmatch(value) is None:
        raise ValidationError(f"invalid {field}: {value!r}")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(f"invalid {field}: {value!r}") from exc


def timestamp_sort_key(value: str, field: str = "timestamp") -> int:
    dt = parse_timestamp(value, field)
    delta = dt - _UTC_EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def next_updated_at(previous: str) -> str:
    now = now_utc()
    prev_dt = parse_timestamp(previous, "updated_at")
    now_dt = parse_timestamp(now, "updated_at")
    if now_dt <= prev_dt:
        if prev_dt >= _MAX_UTC:
            return _MAX_UTC_STR
        return (prev_dt + timedelta(microseconds=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return now


def validate_revision(value: int, field: str = "revision") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{field} must be a non-negative integer: {value!r}")
    return value


def validate_ask_invariant(state: TaskState, ask: str | None) -> str | None:
    checked = validate_optional_inline(ask, "ask")
    if state == "blocked":
        if checked is None:
            raise ValidationError("state 'blocked' requires a non-empty ask")
        return checked
    if checked is not None:
        raise ValidationError(f"state {state!r} must not carry an ask")
    return None


def make_task(
    *,
    task_id: str,
    title: str,
    state: str,
    created_at: str,
    updated_at: str,
    body: str = "",
    overview: str | None = None,
    projects: Sequence[str] | None = None,
    thread_key: str | None = None,
    status: str | None = None,
    ask: str | None = None,
    revision: int = 1,
) -> Task:
    checked_id = validate_task_id(task_id)
    checked_title = validate_inline(title, "title")
    checked_overview = validate_optional_inline(overview, "overview")
    checked_state = validate_state(state)
    parse_timestamp(created_at, "created_at")
    parse_timestamp(updated_at, "updated_at")
    checked_body = validate_body(body)
    checked_projects = validate_projects(projects)
    checked_thread = validate_optional_inline(thread_key, "thread_key")
    checked_status = validate_optional_inline(status, "status")
    checked_ask = validate_ask_invariant(checked_state, ask)
    checked_revision = validate_revision(revision)
    return Task(
        id=checked_id,
        title=checked_title,
        state=checked_state,
        created_at=created_at,
        updated_at=updated_at,
        body=checked_body,
        overview=checked_overview,
        projects=checked_projects,
        thread_key=checked_thread,
        status=checked_status,
        ask=checked_ask,
        revision=checked_revision,
    )
