"""Background helpers for coding-agent sessions with a small plugin contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, NotRequired, TypedDict

if TYPE_CHECKING:
    from agentkit.agent import SessionCursor, SessionTarget

HookEvent = Config = Mapping[str, Any]


class Mark(TypedDict, total=False):
    ran_at: float
    size_bytes: int
    size_session: str
    line: int
    committed_line: int
    target: SessionTarget
    cursor: SessionCursor


class Talk(TypedDict):
    fingerprint: str
    resume_id: str
    turns: int
    at: float
    context_tokens: NotRequired[int]
    launch: NotRequired[dict[str, Any]]


class Checkpoint(TypedDict):
    target: SessionTarget
    cursor: SessionCursor
    committed_line: int


class PartialTurn(TypedDict):
    ran_at: float
    talk: Talk | None
    seen: Checkpoint | None


class State(TypedDict):
    talk: Talk | None
    mark: Mark
    posted: dict[str, float]
    delivered: list[str]
    delivered_for: NotRequired[list[str]]
    handled_plugins: NotRequired[list[str]]
    partial_tries: NotRequired[int]
    handled_for: NotRequired[list[str]]
    handled_tx: NotRequired[Checkpoint]
    partial_turn: NotRequired[PartialTurn]
    crashes: dict[str, int]
    first_fail: dict[str, float]
    retry_at: float


class Cursor(NamedTuple):
    path: Path | None
    total_lines: int
    size_bytes: int
    last_seen_line: int
    committed_line: int = 0
    delta: str = ""
    requests: tuple[str, ...] = ()
    request_timestamps: tuple[float | None, ...] = ()


class LaunchBudget(NamedTuple):
    with_system_prompt: int | None
    without_system_prompt: int | None


class Ctx(NamedTuple):
    events: tuple[HookEvent, ...]
    cursor: Cursor | None
    options: Mapping[str, Any]
    max_input_tokens: int | None = None
    delivered_receipts: tuple[str, ...] = ()
    final_round: bool = False
    request_prompt_budgets: Mapping[str, LaunchBudget] = MappingProxyType({})
    event_timestamps: tuple[float | None, ...] = ()


class Post(NamedTuple):
    text: str
    key: str = ""
    cooldown_s: float = 0.0
    wake_after_s: float | None = None
    on_delivered: Callable[[], None] | None = None


class BatchRequest(NamedTuple):
    key: str
    system_prompt: str | None
    prompt: str
    launch: str = ""


class BatchResult(NamedTuple):
    key: str
    record: Any


class Plugin(NamedTuple):
    preamble: Callable[[Ctx], str]
    prompt: Callable[[Ctx], str | None]
    handle: Callable[[Ctx, Any], Any]
    mcp_tools: tuple[str, ...] = ()
    requests: Callable[[Ctx], Sequence[Any]] | None = None
