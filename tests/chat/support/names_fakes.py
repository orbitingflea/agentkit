"""Shared fakes for `NameSync` and `AutoTitleWatcher` tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit.chat import Core, Message, MockAdapter, Thread
from agentkit.chat._discord_names import DiscordCodec
from agentkit.chat._names import Limits, NameSync
from agentkit.chat._names_model import (
    Archived,
    Live,
    TitleSnapshot,
    WriteAborted,
    WriteLimited,
    WriteOk,
    WriteRefused,
    WriteUnclear,
)
from agentkit.chat._store import ThreadStore
from agentkit.chat.autotitle import (
    AutoTitleWatcher,
    KeepTitle,
    SetTitle,
    count_agent_blocks,
)


class FakeClock:
    """Manual deterministic clock for reconciler tests."""

    def __init__(self, now: float = 10_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@dataclass
class FakeSource:
    """In-memory `TitleSource` for platform-neutral `NameSync` tests."""

    titles: dict[str, str] = field(default_factory=dict)
    autos: dict[str, int | None] = field(default_factory=dict)
    shown: dict[str, tuple[str, ...]] = field(default_factory=dict)
    created_at: dict[str, float | None] = field(default_factory=dict)
    adopted: list[tuple[str, str]] = field(default_factory=list)

    def _shown_of(self, key: str) -> tuple[str, ...]:
        cur = self.shown.get(key)
        if cur:
            return cur
        title = self.titles.get(key)
        return () if title is None else (title,)

    def set_desired(self, key: str, title: str, *, auto: int | None = None) -> None:
        if key not in self.shown and key in self.titles:
            self.shown[key] = (self.titles[key],)
        self.titles[key] = title
        if auto is not None:
            self.autos[key] = auto

    def snapshot(self, key: str) -> TitleSnapshot | None:
        title = self.titles.get(key)
        if title is None:
            return None
        return TitleSnapshot(
            title=title,
            title_auto=self.autos.get(key),
            title_shown=self._shown_of(key),
            created_at=self.created_at.get(key),
        )

    def record_title_shown(self, key: str, title: str) -> bool:
        if key not in self.titles:
            return False
        cur = self._shown_of(key)
        was_present = title in cur
        self.shown[key] = tuple(item for item in cur if item != title) + (title,)
        return not was_present

    def unrecord_title_shown(self, key: str, title: str) -> None:
        cur = self._shown_of(key)
        if len(cur) > 1 and cur[0] != title and title in cur:
            self.shown[key] = tuple(item for item in cur if item != title)

    def confirm_title_shown(self, key: str, title: str) -> None:
        cur = self._shown_of(key)
        if title in cur:
            self.shown[key] = (title,)

    async def adopt(
        self, key: str, base: str, *, keep_shown: Sequence[str] = ()
    ) -> None:
        self.titles[key] = base
        self.autos[key] = None
        self.shown[key] = tuple(dict.fromkeys((*keep_shown, base)))
        self.adopted.append((key, base))


class FakePlatformPort:
    """In-memory `NamePort` enforcing `cap` per `window` with fault injection."""

    def __init__(
        self,
        clock: FakeClock,
        *,
        cap: int = 2,
        window: float = 600.0,
    ) -> None:
        self.clock = clock
        self.cap = cap
        self.window = window
        self.wire: dict[str, str] = {}
        self.archived: set[str] = set()
        self.history: dict[str, list[tuple[float, str]]] = {}
        self.reads: list[tuple[float, str]] = []
        self.writes: list[tuple[float, str, str]] = []
        self.budget_429s = 0
        self.rtt = 0.0
        self.next_write_result: list[Any] = []
        self.on_write_hook: Any = None

    async def read(self, key: str) -> Any:
        self.reads.append((self.clock.now, key))
        if key in self.archived:
            return Archived(self.wire[key])
        return Live(self.wire[key])

    async def write(
        self,
        key: str,
        name: str,
        *,
        is_stale: Callable[[], bool] | None = None,
    ) -> Any:
        if is_stale is not None and is_stale():
            return WriteAborted(detail="stale")
        self.writes.append((self.clock.now, key, name))
        if self.on_write_hook is not None:
            hook = self.on_write_hook
            self.on_write_hook = None
            await hook(key, name)
        if self.rtt > 0:
            self.clock.now += self.rtt
        if self.next_write_result:
            spec = self.next_write_result.pop(0)
            if spec == "unclear_landed":
                self.wire[key] = name
                self.history.setdefault(key, []).append((self.clock.now, name))
                return WriteUnclear(detail="timeout after apply")
            if spec == "unclear_lost":
                return WriteUnclear(detail="timeout before apply")
            if isinstance(spec, (WriteLimited, WriteRefused, WriteAborted)):
                return spec
        hist = self.history.setdefault(key, [])
        live = [t for t, _ in hist if t > self.clock.now - self.window]
        if len(live) >= self.cap:
            self.budget_429s += 1
            return WriteLimited(retry_after=live[0] + self.window - self.clock.now)
        self.wire[key] = name
        hist.append((self.clock.now, name))
        return WriteOk()


async def settle_names(sync: NameSync | None = None, turns: int = 30) -> None:
    """Drive the asyncio loop until `sync` finishes any pending background I/O."""

    def _busy() -> bool:
        if sync is None:
            return False
        return sync.is_busy("") or any(sync.is_busy(k) for k in list(sync.entry_keys()))

    for _ in range(turns):
        await asyncio.sleep(0)
        if _busy():
            await asyncio.sleep(0.002)
    if sync is not None:
        for _ in range(300):
            if not _busy():
                break
            await asyncio.sleep(0.005)
        for _ in range(10):
            await asyncio.sleep(0)


class TitleGen:
    """Scripted title generator recording `(title, agent_blocks, initial)` calls."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, int, bool]] = []
        self.hook: Callable[[], object] | None = None

    def __call__(self, title: str, msgs: Sequence[Message], initial: bool) -> Any:
        self.calls.append((title, count_agent_blocks(msgs), initial))
        if self.hook is not None:
            self.hook()
        reply = self.replies.pop(0) if self.replies else KeepTitle()
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return SetTitle(reply)
        return reply


class AutoTitleEnv:
    """Test environment bundling Core, ThreadStore, and manual clock for autotitle."""

    def __init__(self, root: Path, *, project: str = "proj") -> None:
        self.root = root
        self.project = project
        self.store = ThreadStore(root)
        self.now = 0.0
        self.errors: list[str] = []
        self.core = Core(data_dir=root, adapter=MockAdapter())

    def add(
        self,
        tid: str,
        roles: str = "",
        title: str = "",
        status: Any = "open",
        auto: int | None = 0,
    ) -> None:
        if self.store.load(self.project, tid) is None:
            thread = Thread(tid, f"k-{tid}", title or tid, "", status, auto)
            self.store.save(self.project, thread)
        for role in roles:
            self.store.append_message(
                self.project, tid, "user" if role == "U" else "agent", role
            )

    def title(self, tid: str) -> str:
        thread = self.store.load(self.project, tid)
        assert thread is not None
        return thread.title

    def watcher(self, gen: Any, **kw: Any) -> AutoTitleWatcher:
        kw.setdefault("start", False)
        return AutoTitleWatcher(
            self.core,
            generate=gen,
            clock=lambda: self.now,
            on_error=lambda ctx, exc: self.errors.append(f"{ctx}: {exc}"),
            **kw,
        )

    def poll(self, watcher: AutoTitleWatcher, advance: float = 0.0) -> int:
        self.now += advance
        return watcher.poll_once()

    def close(self) -> None:
        self.core.close()


@asynccontextmanager
async def running_sync(
    source: FakeSource,
    port: Any,
    clock: FakeClock,
    *,
    data_dir: Path | None = None,
    codec: DiscordCodec | None = None,
    limits: Limits | None = None,
    cap: int = 2,
    sleep: Any = asyncio.sleep,
) -> AsyncGenerator[NameSync]:
    """Run a `NameSync` on `port` and stop it at the end."""
    sync = NameSync(
        codec or DiscordCodec(),
        source,
        limits=limits
        or Limits(
            delay=30.0, unblock_delay=60.0, cap=cap, pacer_burst=100, pacer_rate=1000.0
        ),
        data_dir=data_dir,
        clock=clock,
        sleep=sleep,
    )
    sync.start(port)
    try:
        yield sync
    finally:
        await sync.stop()
