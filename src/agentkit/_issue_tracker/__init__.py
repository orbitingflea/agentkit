"""Minimal issue tracker, shared by modules: one document per issue, on one machine."""

import typing as _typing
from importlib import import_module as _import_module

if _typing.TYPE_CHECKING:
    from agentkit._issue_tracker import _client as _client
    from agentkit._issue_tracker import _folder as _folder
    from agentkit._issue_tracker import _open as _open
    from agentkit._issue_tracker import _server as _server
    from agentkit._issue_tracker import _types as _types
    from agentkit._issue_tracker._folder import IssueFolder, format_issue
    from agentkit._issue_tracker._open import (
        default_root,
        open_tracker,
        owner_url,
        tracker_key,
    )
    from agentkit._issue_tracker._server import IssueServer
    from agentkit._issue_tracker._types import (
        Issue,
        IssueError,
        IssueNotFoundError,
        IssueState,
        IssueTracker,
        ValidationError,
    )

_SUBMODULES: frozenset[str] = frozenset(
    {"_client", "_folder", "_open", "_server", "_types"}
)

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        ("._folder", ("IssueFolder", "format_issue")),
        ("._open", ("default_root", "open_tracker", "owner_url", "tracker_key")),
        ("._server", ("IssueServer",)),
        (
            "._types",
            (
                "Issue",
                "IssueError",
                "IssueNotFoundError",
                "IssueState",
                "IssueTracker",
                "ValidationError",
            ),
        ),
    )
    for name in names
}

__all__ = [
    "Issue",
    "IssueError",
    "IssueFolder",
    "IssueNotFoundError",
    "IssueServer",
    "IssueState",
    "IssueTracker",
    "ValidationError",
    "default_root",
    "format_issue",
    "open_tracker",
    "owner_url",
    "tracker_key",
]


if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> _typing.Any:
        if name in _SUBMODULES:
            value = _import_module(f".{name}", __name__)
            globals()[name] = value
            return value
        module_name = _EXPORTS.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(_import_module(module_name, __name__), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__, *_SUBMODULES})
