"""Background helpers for coding-agent sessions with a small plugin contract."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, NotRequired, TypedDict

from agentkit import __version__ as __version__

HookEvent = Config = Mapping[str, Any]


class Mark(TypedDict, total=False):
    ran_at: float
    size_bytes: int
    line: int
    committed_line: int
    path: str
    ino: int


class Talk(TypedDict):
    fingerprint: str
    resume_id: str
    turns: int
    at: float
    context_tokens: NotRequired[int]
    launch: NotRequired[dict[str, Any]]


class TranscriptIdentity(TypedDict):
    path: str
    ino: int


class HandledTx(TranscriptIdentity):
    lines: int
    size_bytes: int


class PartialTurn(TypedDict):
    ran_at: float
    talk: Talk | None
    line: int
    path: NotRequired[str]
    ino: NotRequired[int]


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
    path: Path
    total_lines: int
    size_bytes: int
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
