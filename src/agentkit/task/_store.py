from __future__ import annotations

import builtins
import os
import re
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from agentkit.task._format import format_task, parse_task
from agentkit.task._fs import PinnedDir, _import_fcntl, open_root_dir
from agentkit.task._types import (
    ENV_ROOT,
    TASK_ID_RE,
    AgentKitTaskError,
    ConflictError,
    Task,
    TaskEvent,
    TaskNotFoundError,
    ValidationError,
    make_task,
    next_updated_at,
    now_utc,
    should_notify,
    task_number,
    timestamp_sort_key,
    validate_field_lengths,
    validate_inline,
    validate_revision,
    validate_state,
    validate_task_id,
)

EventCallback = Callable[[TaskEvent], None]


class _UnsetType:
    pass


_UNSET = _UnsetType()
_NEXT_ID_NAME = ".next-id"
_NEXT_ID_RE: re.Pattern[str] = re.compile(r"^[1-9][0-9]*\Z")


def _highest_seen_id(pinned: PinnedDir) -> int:
    highest = 0
    for name in pinned.list_entries():
        if name.endswith(".md") and TASK_ID_RE.fullmatch(name[:-3]) is not None:
            highest = max(highest, task_number(name[:-3]))
        elif (
            name.startswith(".")
            and name.endswith(".lock")
            and TASK_ID_RE.fullmatch(name[1:-5]) is not None
        ):
            highest = max(highest, task_number(name[1:-5]))
    return highest


_MAX_SAFE_NEXT_ID = (1 << 63) - 1


def _read_next_id(pinned: PinnedDir) -> int | None:
    try:
        raw = pinned.read_regular_text(_NEXT_ID_NAME)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise AgentKitTaskError(f"cannot read {_NEXT_ID_NAME}: {exc}") from exc
    if not raw.endswith("\n"):
        raise ValidationError(f"invalid {_NEXT_ID_NAME} counter: {raw!r}")
    stripped = raw[:-1]
    if _NEXT_ID_RE.fullmatch(stripped) is None:
        raise ValidationError(f"invalid {_NEXT_ID_NAME} counter: {raw!r}")
    try:
        value = int(stripped)
    except ValueError as exc:
        raise ValidationError(f"invalid {_NEXT_ID_NAME} counter: {raw!r}") from exc
    if value > _MAX_SAFE_NEXT_ID:
        raise ValidationError(f"invalid {_NEXT_ID_NAME} counter: {raw!r}")
    return value


def _write_next_id(pinned: PinnedDir, next_id: int) -> None:
    tmp_name = pinned.write_temp(f"{next_id}\n".encode("ascii"))
    try:
        pinned.replace(tmp_name, _NEXT_ID_NAME)
    except BaseException:
        pinned.unlink_quiet(tmp_name)
        raise
    pinned.fsync(strict=True)


def _not_found(task_id: str) -> TaskNotFoundError:
    return TaskNotFoundError(f"task not found: {task_id}")


def default_root() -> Path:
    configured = os.environ.get(ENV_ROOT, "")
    if configured:
        if not configured.strip():
            raise ValidationError(f"{ENV_ROOT} must be non-empty")
        return Path(configured).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME", "")
    if xdg and os.path.isabs(xdg):
        return Path(xdg) / "agentkit-task"
    return Path.home() / ".local" / "share" / "agentkit-task"


class TaskStore:
    def __init__(
        self,
        root: str | Path,
        *,
        on_event: EventCallback | None = None,
    ) -> None:
        self._root = Path(root).expanduser()
        self._on_event = on_event

    @property
    def root(self) -> Path:
        return self._root

    def _emit(self, task_id: str, old: Task | None, new: Task | None) -> TaskEvent:
        event = TaskEvent(
            task_id=task_id,
            old=old,
            new=new,
            notify=should_notify(old, new),
        )
        if self._on_event is not None:
            self._on_event(event)
        return event

    @contextmanager
    def _open_task(self, task_id: str) -> Generator[tuple[PinnedDir, Task], None, None]:
        checked_id = validate_task_id(task_id)
        with open_root_dir(self._root, create=False) as pinned:
            if pinned is None:
                raise _not_found(checked_id)
            try:
                text = pinned.read_regular_text(f"{checked_id}.md")
            except FileNotFoundError as exc:
                raise _not_found(checked_id) from exc
            yield pinned, parse_task(text, expected_id=checked_id)

    @contextmanager
    def _open_task_locked(
        self, task_id: str
    ) -> Generator[tuple[PinnedDir, Task], None, None]:
        checked_id = validate_task_id(task_id)
        target_name = f"{checked_id}.md"
        with open_root_dir(self._root, create=False) as pinned:
            if pinned is None:
                raise _not_found(checked_id)
            with pinned.lock_root():
                try:
                    text = pinned.read_regular_text(target_name)
                except FileNotFoundError as exc:
                    raise _not_found(checked_id) from exc
                yield pinned, parse_task(text, expected_id=checked_id)

    def get(self, task_id: str) -> Task:
        with self._open_task(task_id) as (_, task):
            return task

    def list(
        self,
        *,
        include_done: bool = False,
        state: str | None = None,
        project: str | None = None,
        thread_key: str | None = None,
    ) -> builtins.list[Task]:
        checked_state = None if state is None else validate_state(state)
        checked_project = (
            None if project is None else validate_inline(project, "project")
        )
        checked_thread = (
            None if thread_key is None else validate_inline(thread_key, "thread_key")
        )
        tasks: list[Task] = []
        with open_root_dir(self._root, create=False) as pinned:
            if pinned is None:
                return []
            for name in pinned.scan_task_names():
                stem = name[:-3]
                try:
                    text = pinned.read_regular_text(name)
                except FileNotFoundError:
                    continue
                task = parse_task(text, expected_id=stem)
                if checked_state is not None:
                    if task.state != checked_state:
                        continue
                elif not include_done and task.state == "done":
                    continue
                if checked_project is not None and checked_project not in task.projects:
                    continue
                if checked_thread is not None and task.thread_key != checked_thread:
                    continue
                tasks.append(task)

        tasks.sort(
            key=lambda t: (
                -timestamp_sort_key(t.updated_at, "updated_at"),
                task_number(t.id),
            )
        )
        return tasks

    def create(
        self,
        *,
        title: str,
        overview: str,
        state: str = "todo",
        body: str = "",
        projects: Sequence[str] | None = None,
        thread_key: str | None = None,
        status: str | None = None,
        ask: str | None = None,
    ) -> Task:
        now = now_utc()
        template = make_task(
            task_id="t-1",
            title=title,
            state=state,
            created_at=now,
            updated_at=now,
            body=body,
            overview=validate_inline(overview, "overview"),
            projects=projects,
            thread_key=thread_key,
            status=status,
            ask=ask,
            revision=1,
        )
        validate_field_lengths(
            title=template.title,
            overview=template.overview,
            status=template.status,
            ask=template.ask,
            body=template.body,
        )
        _import_fcntl()
        with open_root_dir(self._root, create=True) as pinned:
            assert pinned is not None
            with pinned.lock_root():
                counter_val = _read_next_id(pinned)
                max_seen = _highest_seen_id(pinned)
                next_num = max(counter_val or 1, max_seen + 1)
                _write_next_id(pinned, next_num + 1)

                candidate_id = f"t-{next_num}"
                task = replace(template, id=candidate_id)
                target_name = f"{candidate_id}.md"
                tmp_name = pinned.write_temp(format_task(task).encode("utf-8"))
                try:
                    pinned.link(tmp_name, target_name)
                except BaseException:
                    pinned.unlink_quiet(tmp_name)
                    raise
                pinned.unlink_quiet(tmp_name)
                pinned.fsync()
                created = task

        self._emit(created.id, None, created)
        return created

    def update(
        self,
        task_id: str,
        *,
        title: str | _UnsetType = _UNSET,
        overview: str | _UnsetType = _UNSET,
        state: str | _UnsetType = _UNSET,
        body: str | _UnsetType = _UNSET,
        projects: Sequence[str] | _UnsetType = _UNSET,
        thread_key: str | None | _UnsetType = _UNSET,
        status: str | None | _UnsetType = _UNSET,
        ask: str | None | _UnsetType = _UNSET,
        expected_revision: int | None = None,
    ) -> Task:
        if expected_revision is not None:
            validate_revision(expected_revision, "expected_revision")
        with self._open_task_locked(task_id) as (pinned, old):
            if expected_revision is not None and old.revision != expected_revision:
                raise ConflictError(
                    f"task {old.id} was modified concurrently: "
                    f"expected revision {expected_revision}, "
                    f"actual {old.revision}"
                )
            target_name = f"{old.id}.md"
            new_overview = (
                old.overview
                if isinstance(overview, _UnsetType)
                else validate_inline(overview, "overview")
            )
            new_state = (
                old.state if isinstance(state, _UnsetType) else validate_state(state)
            )
            if isinstance(ask, _UnsetType):
                new_ask = old.ask if new_state == "blocked" else None
            else:
                new_ask = ask
            updated = make_task(
                task_id=old.id,
                title=old.title if isinstance(title, _UnsetType) else title,
                state=new_state,
                created_at=old.created_at,
                updated_at=next_updated_at(old.updated_at),
                body=old.body if isinstance(body, _UnsetType) else body,
                overview=new_overview,
                projects=old.projects if isinstance(projects, _UnsetType) else projects,
                thread_key=(
                    old.thread_key if isinstance(thread_key, _UnsetType) else thread_key
                ),
                status=old.status if isinstance(status, _UnsetType) else status,
                ask=new_ask,
                revision=old.revision + 1,
            )
            validate_field_lengths(
                title=None if isinstance(title, _UnsetType) else updated.title,
                overview=(
                    None if isinstance(overview, _UnsetType) else updated.overview
                ),
                status=None if isinstance(status, _UnsetType) else updated.status,
                ask=None if isinstance(ask, _UnsetType) else updated.ask,
                body=None if isinstance(body, _UnsetType) else updated.body,
            )
            tmp_name = pinned.write_temp(format_task(updated).encode("utf-8"))
            try:
                try:
                    pinned.ensure_regular_entry(target_name)
                except FileNotFoundError as exc:
                    raise _not_found(old.id) from exc
                pinned.replace(tmp_name, target_name)
            except BaseException:
                pinned.unlink_quiet(tmp_name)
                raise
            pinned.fsync()

        self._emit(updated.id, old, updated)
        return updated

    def delete(self, task_id: str) -> Task:
        with self._open_task_locked(task_id) as (pinned, old):
            target_name = f"{old.id}.md"
            counter_val = _read_next_id(pinned)
            max_seen = _highest_seen_id(pinned)
            next_id = max(counter_val or 1, max_seen + 1, task_number(old.id) + 1)
            _write_next_id(pinned, next_id)
            try:
                pinned.ensure_regular_entry(target_name)
                pinned.unlink(target_name)
            except FileNotFoundError as exc:
                raise _not_found(old.id) from exc
            pinned.fsync()

        self._emit(old.id, old, None)
        return old
