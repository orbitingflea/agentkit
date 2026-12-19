from __future__ import annotations

import json
import re

from agentkit._markdown import render
from agentkit.task._types import Task, ValidationError, make_task

_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "overview",
        "state",
        "projects",
        "thread_key",
        "status",
        "ask",
        "created_at",
        "updated_at",
        "revision",
    }
)
_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"id", "title", "state", "created_at", "updated_at"}
)
_KEY_RE: re.Pattern[str] = re.compile(r"^([a-z][a-z0-9_]*):(.*)$")
_LIST_ITEM_RE: re.Pattern[str] = re.compile(r"^ +- +(.+)$")
_SAFE_BARE_RE: re.Pattern[str] = re.compile(r"^[A-Za-z][A-Za-z0-9._/-]*$")
_REVISION_RE: re.Pattern[str] = re.compile(r"^(?:0|[1-9][0-9]*)\Z")
_YAML_NULLS: frozenset[str] = frozenset({"null", "Null", "NULL", "~"})
_YAML_RESERVED: frozenset[str] = _YAML_NULLS | frozenset(
    {"true", "True", "TRUE", "false", "False", "FALSE"}
)


def _dump_scalar(value: str) -> str:
    if _SAFE_BARE_RE.fullmatch(value) is not None and value not in _YAML_RESERVED:
        return value
    return json.dumps(value, ensure_ascii=False)


def _parse_scalar(raw: str, field: str) -> str:
    trimmed = raw.strip(" ")
    if not trimmed:
        raise ValidationError(f"empty value for {field!r}")
    if trimmed[0].isspace() or trimmed[-1].isspace():
        raise ValidationError(
            f"disallowed non-ASCII or control whitespace in {field!r}"
        )
    if trimmed.startswith('"'):
        if len(trimmed) < 2 or not trimmed.endswith('"'):
            raise ValidationError(f"invalid quoted string for {field!r}")
        try:
            decoded = json.loads(trimmed)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"invalid quoted string for {field!r}") from exc
        if not isinstance(decoded, str):
            raise ValidationError(f"{field!r} must decode to a string")
        return decoded
    if trimmed.startswith("'"):
        if len(trimmed) < 2 or not trimmed.endswith("'"):
            raise ValidationError(f"unterminated single-quoted string for {field!r}")
        inner = trimmed[1:-1]
        if "'" in inner.replace("''", ""):
            raise ValidationError(f"invalid single-quoted string for {field!r}")
        return inner.replace("''", "'")
    if trimmed in _YAML_NULLS:
        raise ValidationError(
            f"unquoted null value for {field!r}; quote literal text or omit field"
        )
    return trimmed


_MAX_SAFE_REVISION = (1 << 63) - 1


def _parse_revision(raw: str) -> int:
    trimmed = raw.strip(" ")
    if _REVISION_RE.fullmatch(trimmed) is None:
        raise ValidationError(f"invalid revision: {raw!r}")
    try:
        value = int(trimmed)
    except ValueError as exc:
        raise ValidationError(f"invalid revision: {raw!r}") from exc
    if value > _MAX_SAFE_REVISION:
        raise ValidationError(f"invalid revision: {raw!r}")
    return value


def format_task(task: Task) -> str:
    lines = [
        f"id: {_dump_scalar(task.id)}",
        f"title: {_dump_scalar(task.title)}",
    ]
    if task.overview is not None:
        lines.append(f"overview: {_dump_scalar(task.overview)}")
    lines.append(f"state: {_dump_scalar(task.state)}")
    if task.projects:
        lines.append("projects:")
        for project in task.projects:
            lines.append(f"  - {_dump_scalar(project)}")
    if task.thread_key is not None:
        lines.append(f"thread_key: {_dump_scalar(task.thread_key)}")
    if task.status is not None:
        lines.append(f"status: {_dump_scalar(task.status)}")
    if task.ask is not None:
        lines.append(f"ask: {_dump_scalar(task.ask)}")
    lines.append(f"created_at: {_dump_scalar(task.created_at)}")
    lines.append(f"updated_at: {_dump_scalar(task.updated_at)}")
    lines.append(f"revision: {task.revision}")
    return render("task/document", metadata="\n".join(lines), body=task.body)


def _split_frontmatter(text: str) -> tuple[list[str], str]:
    if text.startswith("---\n"):
        pos = 4
    elif text.startswith("---\r\n"):
        pos = 5
    else:
        raise ValidationError("task file must start with YAML frontmatter '---'")

    header_lines: list[str] = []
    length = len(text)
    while pos <= length:
        nl = text.find("\n", pos)
        if nl == -1:
            line = text[pos:]
            next_pos = length + 1
        else:
            line = text[pos:nl]
            next_pos = nl + 1
        stripped_cr = line.removesuffix("\r") if nl != -1 else line
        if "\r" in stripped_cr:
            raise ValidationError("bare carriage return inside frontmatter")
        if stripped_cr == "---":
            body = "" if nl == -1 else text[nl + 1 :]
            return header_lines, body
        header_lines.append(stripped_cr)
        pos = next_pos

    raise ValidationError("unterminated YAML frontmatter")


def parse_task(text: str, *, expected_id: str | None = None) -> Task:
    header_lines, body = _split_frontmatter(text)
    scalars: dict[str, str] = {}
    projects: list[str] | None = None
    revision: int | None = None
    in_projects = False

    for line in header_lines:
        if not line:
            raise ValidationError("blank line inside frontmatter")
        if in_projects:
            item_match = _LIST_ITEM_RE.fullmatch(line)
            if item_match is not None:
                assert projects is not None
                projects.append(_parse_scalar(item_match.group(1), "project"))
                continue
            if line[0] in (" ", "\t"):
                raise ValidationError(f"malformed projects entry: {line!r}")
            if not projects:
                raise ValidationError("projects block must list at least one item")
            in_projects = False

        key_match = _KEY_RE.fullmatch(line)
        if key_match is None:
            raise ValidationError(f"malformed frontmatter line: {line!r}")
        key, raw_value = key_match.group(1), key_match.group(2)
        if key not in _ALLOWED_KEYS:
            raise ValidationError(f"unknown frontmatter key: {key!r}")
        if (
            key in scalars
            or (key == "projects" and projects is not None)
            or (key == "revision" and revision is not None)
        ):
            raise ValidationError(f"duplicate frontmatter key: {key!r}")

        if raw_value and raw_value[0] != " ":
            raise ValidationError(f"missing space after colon for {key!r}")

        if key == "projects":
            trimmed = raw_value.strip(" ")
            if trimmed == "[]":
                projects = []
            elif trimmed == "":
                projects = []
                in_projects = True
            else:
                raise ValidationError(
                    "projects must be '[]' or an indented YAML block list"
                )
        elif key == "revision":
            revision = _parse_revision(raw_value)
        else:
            scalars[key] = _parse_scalar(raw_value, key)

    if in_projects and not projects:
        raise ValidationError("projects block must list at least one item")

    missing = _REQUIRED_KEYS - scalars.keys()
    if missing:
        raise ValidationError(f"missing required keys: {sorted(missing)}")

    task = make_task(
        task_id=scalars["id"],
        title=scalars["title"],
        state=scalars["state"],
        created_at=scalars["created_at"],
        updated_at=scalars["updated_at"],
        body=body,
        overview=scalars.get("overview"),
        projects=projects,
        thread_key=scalars.get("thread_key"),
        status=scalars.get("status"),
        ask=scalars.get("ask"),
        revision=0 if revision is None else revision,
    )
    if expected_id is not None and task.id != expected_id:
        raise ValidationError(
            f"task id {task.id!r} does not match filename stem {expected_id!r}"
        )
    return task
