"""Background helpers for coding-agent sessions with a small plugin contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, NotRequired, TypedDict

from agentkit import __version__ as __version__

if TYPE_CHECKING:
    from agentkit.agent import SessionTarget

HookEvent = Config = Mapping[str, Any]


class Mark(TypedDict, total=False):
    ran_at: float
    line: int
    target: dict[str, Any]
    cursor: dict[str, Any]


class Talk(TypedDict):
    fingerprint: str
    resume_id: str
    turns: int
    at: float
    context_tokens: NotRequired[int]
    launch: NotRequired[dict[str, Any]]


class HandledTx(TypedDict):
    stream_key: str
    cursor: dict[str, Any]
    seq: int


class PartialTurn(TypedDict):
    ran_at: float
    talk: Talk | None
    line: int
    stream_key: NotRequired[str]


class State(TypedDict):
    talk: Talk | None
    mark: Mark
    posted: dict[str, float]
    delivered: list[str]
    delivered_for: NotRequired[list[str]]
    handled_plugins: NotRequired[list[str]]
    partial_tries: NotRequired[int]
    handled_for: NotRequired[list[str]]
    handled_tx: NotRequired[HandledTx]
    partial_turn: NotRequired[PartialTurn]
    crashes: dict[str, int]
    first_fail: dict[str, float]
    retry_at: float


class Cursor(NamedTuple):
    target: SessionTarget
    total_lines: int
    last_seen_line: int
    committed_line: int = 0
    delta: str = ""


class Ctx(NamedTuple):
    events: tuple[HookEvent, ...]
    cursor: Cursor | None
    options: Mapping[str, Any]
    max_input_tokens: int | None = None
    delivered_receipts: tuple[str, ...] = ()
    final_round: bool = False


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


class BatchResult(NamedTuple):
    key: str
    record: Any


class Plugin(NamedTuple):
    preamble: Callable[[Ctx], str]
    prompt: Callable[[Ctx], str | None]
    handle: Callable[[Ctx, Any], Any]
    mcp_tools: tuple[str, ...] = ()
    requests: Callable[[Ctx], Sequence[Any]] | None = None
