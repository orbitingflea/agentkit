"""Typed session-view models shared by local transcript decoding and T3 forwarding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, TypeAlias, get_args

from agentkit.agent._errors import ConfigError

SessionViewKind: TypeAlias = Literal["messages", "trace", "activity"]
SESSION_VIEWS: Final[frozenset[SessionViewKind]] = frozenset(get_args(SessionViewKind))

SessionEventKind: TypeAlias = Literal[
    "user",
    "agent_message",
    "notice",
    "control",
    "assistant",
    "tool_call",
    "tool_result",
    "thinking",
]
SESSION_EVENT_KINDS: Final[frozenset[SessionEventKind]] = frozenset(
    get_args(SessionEventKind)
)

SessionSourceKind: TypeAlias = Literal["local", "t3", "archive"]


def check_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{label} must be a positive int: {value!r}")
    return value


def validate_line_range(start_line: int, end_line: int | None) -> None:
    check_positive_int(start_line, "start_line")
    if end_line is not None:
        check_positive_int(end_line, "end_line")
        if end_line < start_line:
            raise ConfigError("end_line must be >= start_line")


def validate_session_view_kind(view: object) -> SessionViewKind:
    if view == "messages":
        return "messages"
    if view == "trace":
        return "trace"
    if view == "activity":
        return "activity"
    raise ConfigError(f"view must be one of {sorted(SESSION_VIEWS)}: {view!r}")


def parse_session_event_kind(kind: object) -> SessionEventKind | None:
    if kind == "user":
        return "user"
    if kind == "agent_message":
        return "agent_message"
    if kind == "notice":
        return "notice"
    if kind == "control":
        return "control"
    if kind == "assistant":
        return "assistant"
    if kind == "tool_call":
        return "tool_call"
    if kind == "tool_result":
        return "tool_result"
    if kind == "thinking":
        return "thinking"
    return None


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain_json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain_json(v) for v in value]
    if isinstance(value, list):
        return [_plain_json(v) for v in value]
    return value


class _Estimated:
    """Slot for the work that the reader estimated for an event."""

    __slots__ = ("work_tokens",)
    work_tokens: int


@dataclass(frozen=True, slots=True)
class SessionEvent(_Estimated):
    """One normalized event decoded from a local transcript or T3 thread view."""

    kind: SessionEventKind
    text: str = ""
    line: int | None = None
    ts: str | None = None
    tool_name: str | None = None
    proxy_name: str | None = None
    args: Mapping[str, Any] | str | None = None
    call_id: str | None = None
    is_error: bool | None = None
    status: str | None = None
    exit_code: int | None = None
    output: str | None = None
    item_id: str | None = None
    run_id: str | None = None
    from_voice: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "line": self.line,
            "ts": self.ts,
            "tool_name": self.tool_name,
            "proxy_name": self.proxy_name,
            "args": _plain_json(self.args),
            "call_id": self.call_id,
            "is_error": self.is_error,
            "status": self.status,
            "exit_code": self.exit_code,
            "output": self.output,
            "item_id": self.item_id,
            "run_id": self.run_id,
            "from_voice": self.from_voice,
        }


@dataclass(frozen=True, slots=True)
class SessionView:
    """Projected session view from either a local transcript file or a T3 thread."""

    source: SessionSourceKind
    view: SessionViewKind
    events: tuple[SessionEvent, ...]
    provider: str | None = None
    thread: Mapping[str, Any] | None = None
    error: str | None = None
    total_lines: int | None = None

    @property
    def design_tree_markdown(self) -> str | None:
        tree = self.thread.get("design_tree_markdown") if self.thread else None
        return tree if isinstance(tree, str) else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "view": self.view,
            "provider": self.provider,
            "total_lines": self.total_lines,
            "thread": _plain_json(self.thread),
            "error": self.error,
            "events": [event.to_dict() for event in self.events],
        }
