"""Discord event-loop bridge, HTTP timeout wrapper, and flag-stopped typing loops."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from collections.abc import Callable, Coroutine, Iterable
from concurrent.futures import Future, wait
from contextlib import suppress
from typing import Any, TypeVar

from agentkit.chat._types import DeliveryUnknown

TYPING_INTERVAL = 8.0
TYPING_STOP_STATUSES = frozenset({403, 404})

logger = logging.getLogger("agentkit.chat.discord")
_T = TypeVar("_T")
_Loop = asyncio.AbstractEventLoop
_Cb = Callable[[], None] | None
_BeforeClose = Callable[[], Coroutine[Any, Any, None]] | None
_Make = Callable[[Any, threading.Event], Coroutine[Any, Any, _T]]


def wrap_http_timeout(client: Any, timeout: float) -> None:
    """Wrap `client.http.request` with an explicit `aiohttp.ClientTimeout`."""
    http = getattr(client, "http", None)
    if http is None or not callable(orig := getattr(http, "request", None)):
        return
    import aiohttp

    ct = aiohttp.ClientTimeout(total=timeout)

    async def _req(*args: Any, **kw: Any) -> Any:
        kw["timeout"] = ct if kw.get("timeout") is None else kw["timeout"]
        return await orig(*args, **kw)

    http.request = _req


def create_client(send_timeout: float) -> Any:
    """Return a client that reads message text and pings no role or everyone."""
    import discord

    intents = discord.Intents.default()
    intents.message_content = True
    return discord.Client(
        intents=intents,
        allowed_mentions=discord.AllowedMentions(
            everyone=False, roles=False, users=True
        ),
        max_ratelimit_timeout=max(send_timeout, 30.0),
    )


class LoopBridge:
    """Thread-safe bridge to the running Discord asyncio loop and client."""

    __slots__ = ("_client", "_lock", "_loop", "_stopping")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: _Loop | None = None
        self._client: Any = None
        self._stopping = False

    def attach(self, loop: _Loop | None, client: Any) -> None:
        with self._lock:
            self._loop, self._client, self._stopping = loop, client, False

    @property
    def client(self) -> Any:
        with self._lock:
            return self._client

    @property
    def is_stopping(self) -> bool:
        with self._lock:
            return self._stopping

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(
                not self._stopping
                and self._loop
                and self._client
                and not self._loop.is_closed()
            )

    def call_soon(self, fn: Callable[..., Any], *args: Any) -> None:
        with self._lock:
            loop = self._loop
        if loop and not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(fn, *args)

    def stop_client(
        self, before_close: _BeforeClose = None, *, on_stop: _Cb = None
    ) -> None:
        with self._lock:
            loop, client = self._loop, self._client
            if self._stopping or not loop or client is None or loop.is_closed():
                return
            self._stopping = True
            if on_stop is not None:
                on_stop()

            async def _stop() -> None:
                try:
                    if before_close is not None:
                        await before_close()
                finally:
                    await client.close()

            coro = _stop()
            try:
                asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError:
                coro.close()

    def submit(
        self,
        make: _Make[_T],
        *,
        timeout: float,
        on_done: _Cb = None,
        visible: list[str | None] | None = None,
        unknown_on_timeout: bool = True,
    ) -> _T:
        """Schedule a coroutine on the Discord loop without cancelling on timeout."""
        expired, coro, on_loop = threading.Event(), None, False
        try:
            with self._lock:
                loop, client, stopping = self._loop, self._client, self._stopping
                if stopping or not loop or client is None or loop.is_closed():
                    raise RuntimeError("Discord adapter is not running")
                with suppress(RuntimeError):
                    on_loop = asyncio.get_running_loop() is loop
                if on_loop:
                    raise RuntimeError("Discord writes must not run on the event loop")
                coro = make(client, expired)
                future, coro = asyncio.run_coroutine_threadsafe(coro, loop), None
        except BaseException:
            if coro is not None:
                coro.close()
            if on_done:
                on_done()
            raise

        def _done(fut: Future[_T]) -> None:
            if on_done:
                on_done()
            if expired.is_set() and not fut.cancelled() and (exc := fut.exception()):
                logger.warning("Late Discord request failure: %s", exc)

        future.add_done_callback(_done)
        done, _ = wait((future,), timeout=timeout)
        if not done:
            expired.set()
            err = TimeoutError("Discord request timed out")
            if not unknown_on_timeout:
                raise err
            ext = visible[0] if visible else None
            raise DeliveryUnknown(err, visible_ext_id=ext)
        return future.result()


class TypingLoops:
    """Per-thread Discord typing loops stopped via flag without cancelling HTTP calls."""

    __slots__ = ("_bridge", "_busy", "_lock", "_tasks", "_waits")

    def __init__(self, bridge: LoopBridge) -> None:
        self._bridge, self._lock = bridge, threading.Lock()
        self._busy: set[int] = set()
        self._tasks: dict[int, asyncio.Task[Any]] = {}
        self._waits: dict[int, asyncio.Task[Any]] = {}

    def _is_busy(self, tid: int) -> bool:
        with self._lock:
            return tid in self._busy

    def set_busy(self, tid: int, busy: bool) -> None:
        with self._lock:
            (self._busy.add if busy else self._busy.discard)(tid)
        self._bridge.call_soon(self.sync_on_loop, tid)

    def start_pending_on_loop(self) -> None:
        self._tasks, self._waits = {}, {}
        with self._lock:
            pending = list(self._busy)
        for tid in pending:
            self.sync_on_loop(tid)

    def sync_on_loop(self, tid: int) -> None:
        if not self._is_busy(tid) or (client := self._bridge.client) is None:
            if wait := self._waits.pop(tid, None):
                wait.cancel()
            return
        if not ((task := self._tasks.get(tid)) and not task.done()):
            self._tasks[tid] = asyncio.create_task(self._keep_typing(client, tid))

    async def aclose(self) -> None:
        with self._lock:
            self._busy.clear()
        for wait_task in self._waits.values():
            wait_task.cancel()
        tasks, self._tasks, self._waits = list(self._tasks.values()), {}, {}
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _idle_wait(self, tid: int, coro: Coroutine[Any, Any, Any]) -> bool:
        if not self._is_busy(tid):
            coro.close()
            return False
        wait_task = self._waits[tid] = asyncio.create_task(coro)
        try:
            await wait_task
            return True
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling():
                wait_task.cancel()
                raise
            return False
        finally:
            if self._waits.get(tid) is wait_task:
                del self._waits[tid]

    async def _keep_typing(self, client: Any, tid: int) -> None:
        try:
            while self._is_busy(tid) and not await self._idle_wait(
                tid, client.wait_until_ready()
            ):
                pass
            while self._is_busy(tid):
                try:
                    await client.get_partial_messageable(tid).typing()
                except Exception as exc:
                    if getattr(exc, "status", None) in TYPING_STOP_STATUSES:
                        logger.warning("Stopped typing in thread %s: %s", tid, exc)
                        return
                    logger.warning("Typing failed in thread %s", tid, exc_info=True)
                await self._idle_wait(tid, asyncio.sleep(TYPING_INTERVAL))
        finally:
            if self._tasks.get(tid) is asyncio.current_task():
                del self._tasks[tid]


async def drain_futures(
    futs: Iterable[asyncio.Future[Any]],
) -> asyncio.CancelledError | None:
    """Wait for shielded executor futures to settle, capturing any outer cancellation."""
    pending, cancelled = list(futs), None
    while undone := [f for f in pending if not f.done()]:
        try:
            await asyncio.gather(
                *(asyncio.shield(f) for f in undone), return_exceptions=True
            )
        except asyncio.CancelledError as exc:
            cancelled = exc
    return cancelled


class DispatchQueue:
    """Per-thread async queue delivering ingested messages to `Router` off-loop."""

    __slots__ = ("_get_router", "_is_stopping", "_notice", "_queues", "_tasks")

    def __init__(
        self,
        get_router: Callable[[], Any],
        is_stopping: Callable[[], bool],
        notice: str,
    ) -> None:
        self._get_router, self._is_stopping, self._notice = (
            get_router,
            is_stopping,
            notice,
        )
        self._queues: dict[int, deque[tuple[Any, Any, asyncio.Event]]] = {}
        self._tasks: dict[int, asyncio.Task[None]] = {}

    def clear(self) -> None:
        self._queues.clear()
        self._tasks.clear()

    def schedule(self, thread: Any, ingested: Any) -> asyncio.Event:
        tid, done = int(thread.id), asyncio.Event()
        self._queues.setdefault(tid, deque()).append((thread, ingested, done))
        if (task := self._tasks.get(tid)) is None or task.done():
            self._tasks[tid] = asyncio.get_running_loop().create_task(self._run(tid))
        return done

    async def _run(self, tid: int) -> None:
        try:
            while queue := self._queues.get(tid):
                thread, ingested, done = queue.popleft()
                try:
                    router = self._get_router()
                    if router is None:
                        raise RuntimeError("Discord adapter is not bound to a Router")
                    await asyncio.to_thread(router.dispatch_ingested, ingested)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Failed to dispatch Discord thread %s", tid)
                    if not self._is_stopping():
                        with suppress(Exception):
                            await thread.send(self._notice)
                finally:
                    done.set()
            self._queues.pop(tid, None)
        finally:
            if self._tasks.get(tid) is asyncio.current_task():
                self._tasks.pop(tid, None)
            if queue := self._queues.pop(tid, None):
                while queue:
                    queue.popleft()[2].set()

    async def drain(
        self, cancelled: asyncio.CancelledError | None
    ) -> asyncio.CancelledError | None:
        while pending := [t for t in self._tasks.values() if not t.done()]:
            if cancelled is not None:
                for task in pending:
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await asyncio.gather(*pending, return_exceptions=True)
                break
            try:
                await asyncio.gather(*pending, return_exceptions=True)
            except asyncio.CancelledError as exc:
                cancelled = exc
        self.clear()
        return cancelled
