"""Issues on another machine, read and written over HTTP."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import quote, urlencode

from agentkit._issue_tracker._types import (
    Issue,
    IssueError,
    IssueNotFoundError,
    IssueState,
    ValidationError,
)


def _given(**fields: object) -> dict[str, object]:
    return {name: value for name, value in fields.items() if value is not None}


def _labels(labels: Sequence[str]) -> list[str]:
    if not isinstance(labels, (list, tuple)):
        raise ValidationError("labels must be a list")
    return list(labels)


def is_valid_owner_url(url: object) -> bool:
    """Return whether url is a plain http(s) owner address without credentials."""
    if not isinstance(url, str):
        return False
    from agentkit._store_access._tokens import validate_client_url
    from agentkit._store_access._types import StoreValidationError

    try:
        validate_client_url(url)
    except StoreValidationError:
        return False
    return True


class RemoteTracker:
    """The owner's issues. This machine keeps no copy."""

    def __init__(self, url: str) -> None:
        if not is_valid_owner_url(url):
            raise IssueError("invalid issue owner URL")
        self._url = url

    @property
    def url(self) -> str:
        return self._url

    def _request(
        self, method: str, path: str, payload: dict[str, object] | None = None
    ) -> dict[str, Any]:
        from agentkit._store_access._client import StoreClient, resolve_client_config
        from agentkit._store_access._types import StoreError, StoreHttpError

        try:
            client = StoreClient(self._url, resolve_client_config().token)
            return client.request_json(method, path, payload)
        except StoreHttpError as exc:
            kinds = {404: IssueNotFoundError, 422: ValidationError}
            raise kinds.get(exc.status, IssueError)(str(exc)) from exc
        except StoreError as exc:
            raise IssueError(f"issue owner {self._url}: {exc}") from exc

    def create(
        self, *, repo: str, title: str, body: str = "", labels: Sequence[str] = ()
    ) -> Issue:
        payload = _given(repo=repo, title=title, body=body, labels=_labels(labels))
        return Issue.from_fields(self._request("POST", "/v1/issues", payload))

    def get(self, issue_id: str) -> Issue:
        path = f"/v1/issues/{quote(issue_id, safe='')}"
        return Issue.from_fields(self._request("GET", path))

    def find(
        self,
        *,
        repo: str | None = None,
        label: str | None = None,
        state: IssueState | None = "open",
    ) -> list[Issue]:
        query = urlencode(_given(repo=repo, label=label, state=state))
        answer = self._request("GET", f"/v1/issues?{query}")
        return [Issue.from_fields(fields) for fields in answer["issues"]]

    def update(
        self,
        issue_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        labels: Sequence[str] | None = None,
        state: IssueState | None = None,
    ) -> Issue:
        payload = _given(
            title=title,
            body=body,
            labels=None if labels is None else _labels(labels),
            state=state,
        )
        path = f"/v1/issues/{quote(issue_id, safe='')}"
        return Issue.from_fields(self._request("POST", path, payload))
