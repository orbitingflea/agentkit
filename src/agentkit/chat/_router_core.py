"""Decisions of the router, made by the separate program in `delivery-core/`."""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import os
import shutil
import subprocess
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from urllib.parse import quote, unquote

from agentkit.chat._router_store import AmbiguousSaveError
from agentkit.chat._types import ThreadLog

logger = logging.getLogger(__name__)
PROGRAM = "agentkit-delivery-core"
DISK_ERRS = (OSError, ValueError, TypeError, RuntimeError)
_WIRE_CACHE_MAX = 128
Field = str | int | None
Logs = dict[str, tuple[str, ThreadLog]]


def groups(fields: Iterable[str], size: int) -> list[tuple[str, ...]]:
    return list(zip(*[iter(fields)] * size, strict=True))


def _text(field: Field) -> str:
    if isinstance(field, str):
        return quote(field, safe="/:", errors="surrogatepass")
    return "" if field is None else f"{field:d}"


@functools.lru_cache(4096)
def _seconds(ts: str) -> int:
    try:
        return max(0, int(datetime.fromisoformat(ts).timestamp()))
    except ValueError:
        return 0


def _log_fields(log: ThreadLog) -> Iterable[Field]:
    yield "log"
    for entry in log.entries:
        msg = entry.message
        yield from (not entry.deleted, msg.role == "user", msg.addressed)
        yield from (len(msg.files), _seconds(msg.ts), msg.author_id)


class DeliveryCore:
    """One running program. It asks back for the logs and for each save of the rows."""

    def __init__(
        self,
        read_log: Callable[[str], tuple[str, ThreadLog] | None],
        save: Callable[[Sequence[str]], None],
    ) -> None:
        program = os.environ.get("AGENTKIT_DELIVERY_CORE_BIN") or shutil.which(PROGRAM)
        if not program:
            raise RuntimeError(f"{PROGRAM} is not installed")
        self._read_log, self._save, self._lock = read_log, save, threading.Lock()
        self._wire_by_tid: OrderedDict[
            str, tuple[weakref.ref[ThreadLog], int, weakref.finalize]
        ] = OrderedDict()
        self._wire_bytes: dict[int, bytes] = {}
        self._wire_seq = itertools.count()
        # An own process group keeps Ctrl-C from ending the program before `close`.
        self._proc = subprocess.Popen(
            [program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, process_group=0
        )

    def ask(
        self, *question: Field, logs: Logs | None = None, strict: bool = False
    ) -> list[str]:
        """Return the answer, and put the logs that it is based on into `logs`.

        Raises the error of a save that failed. The rows on the disk are then the old ones.
        The answer leaves out threads whose log cannot be read. With `strict`, raises that error.
        """
        with self._lock:
            return self._ask_locked(question, logs, strict)

    def ask_many(self, *questions: Sequence[Field]) -> list[list[str]]:
        """Run multiple read-only queries under one lock acquisition."""
        with self._lock:
            return [self._ask_locked(question, None, False) for question in questions]

    def _ask_locked(
        self, question: Sequence[Field], logs: Logs | None, strict: bool
    ) -> list[str]:
        error: Exception | None = None
        try:
            self._say(question)
            while (reply := self._hear())[0] != "ok":
                if reply[0] == "log":
                    try:
                        found = self._read_log(reply[1])
                    except DISK_ERRS as exc:
                        logger.warning("Skipping unreadable log %s: %s", reply[1], exc)
                        found, error = None, exc if strict else error
                    if found is None:
                        self._drop_wire(reply[1])
                        self._say(("gone",))
                        continue
                    if logs is not None:
                        logs[reply[1]] = found
                    self._write_line(self._encode_log(reply[1], found[1]))
                    continue
                try:
                    self._save(reply[1:])
                    self._say((True,))
                except AmbiguousSaveError:
                    raise
                except DISK_ERRS as exc:
                    error = exc
                    self._say((False,))
        except BaseException:
            with contextlib.suppress(OSError):
                self._proc.kill()
            with contextlib.suppress(OSError):
                self._proc.wait()
            raise
        if error is not None:
            raise error
        return reply[1:]

    def _drop_wire(self, tid: str) -> None:
        if (old := self._wire_by_tid.pop(tid, None)) is not None:
            old[2].detach()
            self._wire_bytes.pop(old[1], None)

    def _encode_log(self, tid: str, log: ThreadLog) -> bytes:
        hit = self._wire_by_tid.get(tid)
        if (
            hit is not None
            and hit[0]() is log
            and (wire := self._wire_bytes.get(hit[1])) is not None
        ):
            self._wire_by_tid.move_to_end(tid)
            return wire
        self._drop_wire(tid)
        while len(self._wire_by_tid) >= _WIRE_CACHE_MAX:
            _, evicted = self._wire_by_tid.popitem(last=False)
            evicted[2].detach()
            self._wire_bytes.pop(evicted[1], None)
        wire = ("\t".join(map(_text, _log_fields(log))) + "\n").encode()
        token = next(self._wire_seq)
        self._wire_bytes[token] = wire
        fin = weakref.finalize(log, self._wire_bytes.pop, token, None)
        self._wire_by_tid[tid] = (weakref.ref(log), token, fin)
        return wire

    def _say(self, fields: Iterable[Field]) -> None:
        self._write_line(("\t".join(map(_text, fields)) + "\n").encode())

    def _write_line(self, line: bytes) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"{PROGRAM} has stopped") from exc

    def _hear(self) -> list[str]:
        assert self._proc.stdout is not None
        if not (line := self._proc.stdout.readline()):
            raise RuntimeError(f"{PROGRAM} stopped with {self._proc.wait()}")
        fields = line.decode().rstrip("\n").split("\t")
        return [unquote(field, errors="surrogatepass") for field in fields]

    def close(self) -> None:
        with self._lock:
            for _, tok, fin in self._wire_by_tid.values():
                fin.detach()
                self._wire_bytes.pop(tok, None)
            self._wire_by_tid.clear()
            self._wire_bytes.clear()
            with contextlib.suppress(OSError), self._proc:
                pass
