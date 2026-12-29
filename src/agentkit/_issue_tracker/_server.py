"""HTTP service of the machine that owns the issues."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from agentkit._issue_tracker._folder import IssueFolder
from agentkit._issue_tracker._types import (
    IssueError,
    IssueNotFoundError,
    ValidationError,
)
from agentkit._store_access import StoreHttpError, TokenHTTPServer, TokenRequestHandler

_MAX_BODY_BYTES = 4 * 1024 * 1024
_PREFIX = "/v1/issues"


class IssueServer(TokenHTTPServer):
    """Give every client with a token access to the issue folder."""

    def __init__(
        self, server_address: tuple[str, int], *, root: Path, tokens_path: Path
    ) -> None:
        self.folder = IssueFolder(root)
        super().__init__(server_address, _IssueRequestHandler, tokens_path=tokens_path)


def _only(fields: dict[str, Any], *names: str) -> dict[str, Any]:
    if unknown := fields.keys() - set(names):
        raise ValidationError(f"unknown fields: {', '.join(sorted(unknown))}")
    return fields


class _IssueRequestHandler(TokenRequestHandler):
    error_status = (
        (IssueNotFoundError, 404),
        (ValidationError, 422),
        (IssueError, 503),
    )

    @property
    def _folder(self) -> IssueFolder:
        assert isinstance(self.server, IssueServer)
        return self.server.folder

    def do_GET(self) -> None:
        self.dispatch(self._handle_get)

    def do_POST(self) -> None:
        self.dispatch(self._handle_post)

    def _issue_id(self) -> str | None:
        """Check the token and return the issue ID in the path, or None for the list."""
        self.authenticate()
        path = urlsplit(self.path).path
        if path == _PREFIX:
            return None
        if not path.startswith(f"{_PREFIX}/"):
            raise StoreHttpError(404, "not found")
        return unquote(path.removeprefix(f"{_PREFIX}/"))

    def _handle_get(self) -> None:
        issue_id = self._issue_id()
        if issue_id is not None:
            self.send_json(200, self._folder.get(issue_id).fields())
            return
        query = _only(
            dict(parse_qsl(urlsplit(self.path).query, keep_blank_values=True)),
            "repo",
            "label",
            "state",
        )
        issues = self._folder.find(**{"state": None, **query})
        self.send_json(200, {"issues": [issue.fields() for issue in issues]})

    def _handle_post(self) -> None:
        issue_id = self._issue_id()
        fields = self.read_json(_MAX_BODY_BYTES)
        if issue_id is None:
            fields = _only(fields, "repo", "title", "body", "labels")
            issue = self._folder.create(**{"repo": "", "title": "", **fields})
        else:
            fields = _only(fields, "title", "body", "labels", "state")
            issue = self._folder.update(issue_id, **fields)
        self.send_json(200, issue.fields())
