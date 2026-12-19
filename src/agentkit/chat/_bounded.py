"""Bounded LRU/FIFO mappings and refcounted per-key mutex tables."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import (
    Generator,
    ItemsView,
    Iterator,
    MutableMapping,
    ValuesView,
)
from contextlib import contextmanager
from typing import Any, Generic, TypeVar

from agentkit.chat._validate import positive_int

K = TypeVar("K")
V = TypeVar("V")

__all__ = ["BoundedDict", "KeyedLocks"]


class BoundedDict(MutableMapping[K, V]):
    """Fixed-capacity mapping evicting the oldest entry on overflow.

    With `lru=True` (default), reads refresh recency; with `lru=False`, only
    writes refresh recency (insertion/MRW order).
    """

    __slots__ = ("_cap", "_data", "_lru")

    def __init__(self, max_size: int, *, lru: bool = True) -> None:
        self._cap = positive_int(max_size, "max_size")
        self._lru = lru
        self._data: OrderedDict[K, V] = OrderedDict()

    @property
    def max_size(self) -> int:
        """Maximum number of entries retained."""
        return self._cap

    def __getitem__(self, key: K) -> V:
        value = self._data[key]
        if self._lru:
            self._data.move_to_end(key)
        return value

    def peek(self, key: K, default: Any = None) -> Any:
        """Return `self[key]` without changing recency order, or `default`."""
        return self._data.get(key, default)

    def __setitem__(self, key: K, value: V) -> None:
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
            return
        self._data[key] = value
        while len(self._data) > self._cap:
            self._data.popitem(last=False)

    def __delitem__(self, key: K) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(tuple(self._data)) if self._lru else iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def values(self) -> ValuesView[V]:
        return self._data.values()

    def items(self) -> ItemsView[K, V]:
        return self._data.items()

    def clear(self) -> None:
        self._data.clear()

    def pop(self, key: K, *args: Any) -> Any:
        return self._data.pop(key, *args)


class _LockEntry:
    __slots__ = ("lock", "refs")

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.refs = 0


class KeyedLocks(Generic[K]):
    """Refcounted per-key re-entrant lock map that evicts entries once idle.

    Each key gets an `RLock` shared by concurrent holders and waiters; when the
    last holder/waiter exits, the entry is removed so idle keys never leak.
    """

    __slots__ = ("_entries", "_guard")

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._entries: dict[K, _LockEntry] = {}

    def __len__(self) -> int:
        with self._guard:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._guard:
            return key in self._entries

    @contextmanager
    def acquire(self, key: K) -> Generator[None]:
        """Serialize callers sharing `key` and evict the entry when the last exits."""
        with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                entry = _LockEntry()
                self._entries[key] = entry
            entry.refs += 1
        acquired = False
        try:
            entry.lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                entry.lock.release()
            with self._guard:
                entry.refs -= 1
                if entry.refs == 0 and self._entries.get(key) is entry:
                    del self._entries[key]

    def __call__(self, key: K) -> Any:
        """Shorthand for `acquire(key)`."""
        return self.acquire(key)
