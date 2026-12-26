"""Minimal headless logical chat core for AI coding agents."""

import typing as _typing
from importlib import import_module as _import_module

if _typing.TYPE_CHECKING:
    from agentkit.chat import testing as testing
    from agentkit.chat._core import Core
    from agentkit.chat._external import ExternalBackend, ExternalNotFoundError
    from agentkit.chat._leak_guard import OutboundLeakError
    from agentkit.chat._repost_guard import DuplicateRepostError
    from agentkit.chat._router import Router, SessionActions
    from agentkit.chat._types import (
        Adapter,
        Channel,
        DeliveryUnknown,
        Message,
        MessageRole,
        PartialDelivery,
        PostConflict,
        Runtime,
        SessionInvalidError,
        Subscription,
        Thread,
        ThreadStatus,
        ThreadSummary,
    )
    from agentkit.chat.testing import MockAdapter, MockRuntime

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        ("._core", ("Core",)),
        ("._external", ("ExternalBackend", "ExternalNotFoundError")),
        ("._leak_guard", ("OutboundLeakError",)),
        ("._repost_guard", ("DuplicateRepostError",)),
        ("._router", ("Router", "SessionActions")),
        (
            "._types",
            (
                "Adapter",
                "Channel",
                "DeliveryUnknown",
                "Message",
                "MessageRole",
                "PartialDelivery",
                "PostConflict",
                "Runtime",
                "SessionInvalidError",
                "Subscription",
                "Thread",
                "ThreadStatus",
                "ThreadSummary",
            ),
        ),
        (".testing", ("MockAdapter", "MockRuntime")),
    )
    for name in names
}

__all__ = [
    "Adapter",
    "Channel",
    "Core",
    "DeliveryUnknown",
    "DuplicateRepostError",
    "ExternalBackend",
    "ExternalNotFoundError",
    "Message",
    "MessageRole",
    "MockAdapter",
    "MockRuntime",
    "OutboundLeakError",
    "PartialDelivery",
    "PostConflict",
    "Router",
    "Runtime",
    "SessionActions",
    "SessionInvalidError",
    "Subscription",
    "Thread",
    "ThreadStatus",
    "ThreadSummary",
]


if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> _typing.Any:
        if name == "testing":
            value = _import_module(".testing", __name__)
            globals()[name] = value
            return value
        module_name = _EXPORTS.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(_import_module(module_name, __name__), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__, "testing"})
