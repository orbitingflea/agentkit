"""Minimal flat-store Markdown task tracker."""

import typing as _typing
from importlib import import_module as _import_module

if _typing.TYPE_CHECKING:
    from agentkit.task import _cli as _cli
    from agentkit.task import _format as _format
    from agentkit.task import _fs as _fs
    from agentkit.task import _mcp as _mcp
    from agentkit.task import _skill as _skill
    from agentkit.task import _store as _store
    from agentkit.task import _types as _types
    from agentkit.task import _watch as _watch
    from agentkit.task import helper_plugin as helper_plugin
    from agentkit.task._store import TaskStore, default_root
    from agentkit.task._types import (
        MAX_ASK_CHARS,
        MAX_BODY_CHARS,
        MAX_OVERVIEW_CHARS,
        MAX_STATUS_CHARS,
        MAX_TITLE_CHARS,
        AgentKitTaskError,
        ConflictError,
        Task,
        TaskEvent,
        TaskNotFoundError,
        ValidationError,
        should_notify,
    )
    from agentkit.task._watch import (
        STATUS_PRIORITY,
        TaskWatcher,
        rollup_thread_statuses,
        watch_tasks,
        watch_thread_rollup,
    )

_SUBMODULES: frozenset[str] = frozenset(
    {
        "_cli",
        "_format",
        "_fs",
        "_mcp",
        "_skill",
        "_store",
        "_types",
        "_watch",
        "helper_plugin",
    }
)

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        ("._store", ("TaskStore", "default_root")),
        (
            "._types",
            (
                "MAX_ASK_CHARS",
                "MAX_BODY_CHARS",
                "MAX_OVERVIEW_CHARS",
                "MAX_STATUS_CHARS",
                "MAX_TITLE_CHARS",
                "AgentKitTaskError",
                "ConflictError",
                "Task",
                "TaskEvent",
                "TaskNotFoundError",
                "ValidationError",
                "should_notify",
            ),
        ),
        (
            "._watch",
            (
                "STATUS_PRIORITY",
                "TaskWatcher",
                "rollup_thread_statuses",
                "watch_tasks",
                "watch_thread_rollup",
            ),
        ),
    )
    for name in names
}

__all__ = [
    "MAX_ASK_CHARS",
    "MAX_BODY_CHARS",
    "MAX_OVERVIEW_CHARS",
    "MAX_STATUS_CHARS",
    "MAX_TITLE_CHARS",
    "STATUS_PRIORITY",
    "AgentKitTaskError",
    "ConflictError",
    "Task",
    "TaskEvent",
    "TaskNotFoundError",
    "TaskStore",
    "TaskWatcher",
    "ValidationError",
    "default_root",
    "rollup_thread_statuses",
    "should_notify",
    "watch_tasks",
    "watch_thread_rollup",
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
