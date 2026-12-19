"""Per-thread re-entrant close barrier (`Lifecycle`) and `@gated` method decorator."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])

__all__ = ["Lifecycle", "gated"]


class Lifecycle:
    """Close barrier that rejects new entries once closed and drains active work.

    Entries are re-entrant per thread: nested `enter()` calls on a thread that
    already holds the gate succeed even if `close()` began concurrently, while
    the outer exit releases the barrier once all nested work finishes.
    """

    __slots__ = (
        "_active",
        "_close_done",
        "_closed",
        "_cond",
        "_idle",
        "_local",
        "_what",
    )

    def __init__(
        self,
        cond: threading.Condition,
        what: str,
        *,
        idle: Callable[[], bool] = lambda: True,
    ) -> None:
        self._cond = cond
        self._what = what
        self._idle = idle
        self._active = 0
        self._closed = False
        self._close_done = False
        self._local = threading.local()

    @property
    def closed(self) -> bool:
        """Return whether `close()` has been called."""
        with self._cond:
            return self._closed

    @property
    def active(self) -> int:
        """Return the number of threads currently inside `enter()`."""
        with self._cond:
            return self._active

    def check_open(self) -> None:
        """Raise `RuntimeError` if closed, unless this thread is already inside."""
        if getattr(self._local, "depth", 0) > 0:
            return
        with self._cond:
            if self._closed:
                raise RuntimeError(f"{self._what} is closed")

    def enter(self) -> AbstractContextManager[None]:
        """Return a context manager guarding one action against concurrent `close()`."""
        return self._enter()

    @contextmanager
    def _enter(self) -> Generator[None]:
        depth: int = getattr(self._local, "depth", 0)
        if depth > 0:
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth = depth
            return
        with self._cond:
            if self._closed:
                raise RuntimeError(f"{self._what} is closed")
            self._active += 1
        self._local.depth = 1
        try:
            yield
        finally:
            self._local.depth = 0
            with self._cond:
                self._active -= 1
                self.wake_if_idle()

    def close(
        self,
        *,
        on_mark: Callable[[], None] | None = None,
        after_mark: Callable[[], None] | None = None,
    ) -> None:
        """Mark closed, run optional hooks, and wait until all active work drains.

        `on_mark` runs while holding `cond` immediately after setting `_closed`.
        `after_mark` runs outside `cond` before waiting for active work and `idle()`.
        Concurrent callers wait until the first `close()` completes.
        """
        with self._cond:
            if self._closed:
                while not self._close_done:
                    self._cond.wait()
                return
            self._closed = True
            try:
                if on_mark is not None:
                    on_mark()
            except BaseException:
                self._close_done = True
                self._cond.notify_all()
                raise
        try:
            if after_mark is not None:
                after_mark()
            with self._cond:
                while self._active > 0 or not self._idle():
                    self._cond.wait()
        finally:
            with self._cond:
                self._close_done = True
                self._cond.notify_all()

    def wake_if_idle(self) -> None:
        """Notify close waiters when no action is active and `idle()` holds.

        Caller must hold `cond`.
        """
        if self._active == 0 and self._idle():
            self._cond.notify_all()


def gated(method: F) -> F:
    """Wrap `method` in `self._life.enter()` and mark `__gated__ = True`."""

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._life.enter():
            return method(self, *args, **kwargs)

    cast(Any, wrapper).__gated__ = True
    return cast(F, wrapper)
