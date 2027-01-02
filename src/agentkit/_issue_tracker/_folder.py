"""The folder of issue documents on the machine that owns them."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Generator, Sequence
from dataclasses import replace
from pathlib import Path

from agentkit._issue_tracker._types import (
    ISSUE_ID_RE,
    Issue,
    IssueError,
    IssueNotFoundError,
    IssueState,
    ValidationError,
)
from agentkit._markdown import literal_prefix, render

_LOCK_WAIT_SECONDS = 20.0


def format_issue(issue: Issue) -> str:
    fields = issue.fields()
    body = fields.pop("body")
    header = "\n".join(
        f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in fields.items()
    )
    return render("issue/document", header=header, body=f"{body}\n" if body else "")


def parse_issue(text: str) -> Issue:
    fence = literal_prefix("issue/document")
    opening, sep, rest = text.partition(fence)
    header, end, body = rest.partition(f"\n{fence}")
    if opening or not sep or not end:
        raise ValidationError("expected a header between two `---` lines")
    fields: dict[str, object] = {}
    for line in header.split("\n"):
        name, colon, value = line.partition(": ")
        if not colon:
            raise ValidationError(f"expected `field: value`, got {line!r}")
        if name in fields or name == "body":
            raise ValidationError(f"duplicate header field: {name!r}")
        try:
            fields[name] = json.loads(value)
        except ValueError as exc:
            raise ValidationError(f"{name}: expected a JSON value") from exc
    return Issue.from_fields({**fields, "body": body})


def _check_id(issue_id: str) -> None:
    if not ISSUE_ID_RE.fullmatch(issue_id):
        raise ValidationError(f"invalid issue ID: {issue_id!r}")


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class IssueFolder:
    """Issues as `i-<N>.md` files in one folder."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    @contextlib.contextmanager
    def _locked(self) -> Generator[None]:
        import time

        from agentkit.agent._file_lock import ensure_private_dir, try_lock_file

        self._root.parent.mkdir(parents=True, exist_ok=True)
        if not ensure_private_dir(self._root):
            raise IssueError(f"cannot use the issue folder {self._root}")
        lock_path = self._root / ".lock"
        deadline = time.monotonic() + _LOCK_WAIT_SECONDS
        while (fd := try_lock_file(lock_path)) is None:
            if time.monotonic() > deadline:
                raise IssueError(f"cannot lock {lock_path}")
            time.sleep(0.02)
        try:
            yield
        finally:
            os.close(fd)

    def _numbers(self) -> list[int]:
        try:
            names = os.listdir(self._root)
        except FileNotFoundError:
            return []
        stems = (name[:-3] for name in names if name.endswith(".md"))
        return sorted(int(m[1]) for m in map(ISSUE_ID_RE.fullmatch, stems) if m)

    def _write(self, issue: Issue) -> Issue:
        fd, tmp = tempfile.mkstemp(prefix=".new-", dir=self._root)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(format_issue(issue).encode())
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp, self._root / f"{issue.id}.md")
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return issue

    def create(
        self, *, repo: str, title: str, body: str = "", labels: Sequence[str] = ()
    ) -> Issue:
        now = _now()
        template = Issue(
            id="i-1",
            repo=repo,
            title=title,
            state="open",
            labels=labels,
            created_at=now,
            updated_at=now,
            body=body,
        )
        with self._locked():
            numbers = self._numbers()
            for known in (self.get(f"i-{n}") for n in numbers):
                if (known.repo, known.title, known.body) == (
                    template.repo,
                    template.title,
                    template.body,
                ):
                    return known
            return self._write(replace(template, id=f"i-{max(numbers, default=0) + 1}"))

    def get(self, issue_id: str) -> Issue:
        _check_id(issue_id)
        path = self._root / f"{issue_id}.md"
        try:
            issue = parse_issue(path.read_text(encoding="utf-8"))
            if issue.id != issue_id:
                raise ValidationError(f"holds {issue.id}")
        except FileNotFoundError:
            raise IssueNotFoundError(f"no issue {issue_id}") from None
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            raise IssueError(f"{path}: {exc}") from exc
        return issue

    def find(
        self,
        *,
        repo: str | None = None,
        label: str | None = None,
        state: IssueState | None = "open",
    ) -> list[Issue]:
        return [
            issue
            for issue in (self.get(f"i-{n}") for n in self._numbers())
            if (repo is None or issue.repo == repo.lower())
            and (label is None or label in issue.labels)
            and (state is None or issue.state == state)
        ]

    def update(
        self,
        issue_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        labels: Sequence[str] | None = None,
        state: IssueState | None = None,
    ) -> Issue:
        _check_id(issue_id)
        try:
            os.lstat(self._root)
        except FileNotFoundError:
            raise IssueNotFoundError(f"no issue {issue_id}") from None
        except OSError as exc:
            raise IssueError(f"cannot use the issue folder {self._root}") from exc
        with self._locked():
            issue = self.get(issue_id)
            return self._write(
                replace(
                    issue,
                    title=issue.title if title is None else title,
                    body=issue.body if body is None else body,
                    labels=issue.labels if labels is None else labels,
                    state=issue.state if state is None else state,
                    updated_at=_now(),
                )
            )
