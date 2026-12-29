"""Issues, their rules, and the interface of the tracker that holds them."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol, get_args

IssueState = Literal["open", "closed"]
ISSUE_ID_RE = re.compile(r"i-([1-9][0-9]{0,8})", re.ASCII)
_REPO_RE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")


class IssueError(Exception):
    """The tracker cannot do what was asked."""


class ValidationError(IssueError):
    """An issue or one of its fields is malformed."""


class IssueNotFoundError(IssueError):
    """No issue has this ID."""


def _text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be text")
    try:
        value.encode()
    except UnicodeEncodeError as exc:
        raise ValidationError(f"{field} is not valid Unicode") from exc
    return value


def _one_line(value: object, field: str) -> str:
    line = " ".join(_text(value, field).split())
    if not line:
        raise ValidationError(f"{field} must not be empty")
    return line


def normalize_body(value: object) -> str:
    return _text(value, "body").replace("\r\n", "\n").replace("\r", "\n").strip("\n")


@dataclass(frozen=True, slots=True, kw_only=True)
class Issue:
    """One tracked problem. Construction validates and normalizes every field."""

    id: str
    repo: str
    title: str
    state: IssueState
    labels: Sequence[str]
    created_at: str
    updated_at: str
    body: str

    def __post_init__(self) -> None:
        if not ISSUE_ID_RE.fullmatch(_text(self.id, "id")):
            raise ValidationError(f"invalid issue ID: {self.id!r}")
        if not _REPO_RE.fullmatch(_text(self.repo, "repo")):
            raise ValidationError(f"expected a repo as 'owner/name': {self.repo!r}")
        if self.state not in get_args(IssueState):
            raise ValidationError(f"invalid state: {self.state!r}")
        if not isinstance(self.labels, (list, tuple)):
            raise ValidationError("labels must be a list")
        normalized = {
            "repo": self.repo.lower(),
            "title": _one_line(self.title, "title"),
            "labels": tuple(sorted({_one_line(x, "label") for x in self.labels})),
            "created_at": _one_line(self.created_at, "created_at"),
            "updated_at": _one_line(self.updated_at, "updated_at"),
            "body": normalize_body(self.body),
        }
        for name, value in normalized.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_fields(cls, fields: Mapping[str, Any]) -> Issue:
        try:
            return cls(**fields)
        except TypeError as exc:
            raise ValidationError(f"malformed issue: {exc}") from exc

    def fields(self) -> dict[str, object]:
        return {**asdict(self)}


class IssueTracker(Protocol):
    """The one set of issues that every machine reads and writes."""

    def create(
        self, *, repo: str, title: str, body: str = "", labels: Sequence[str] = ()
    ) -> Issue:
        """Add an open issue, or return the one with the same repo, title and body."""
        ...

    def get(self, issue_id: str) -> Issue: ...

    def find(
        self,
        *,
        repo: str | None = None,
        label: str | None = None,
        state: IssueState | None = "open",
    ) -> list[Issue]:
        """Return matching issues, oldest first."""
        ...

    def update(
        self,
        issue_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        labels: Sequence[str] | None = None,
        state: IssueState | None = None,
    ) -> Issue:
        """Replace the given fields."""
        ...
