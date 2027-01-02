"""Starvation-free Compactor scheduler, persisted per-pool progress, and backoff state."""

from __future__ import annotations

import contextlib
import json
import math
import os
import selectors
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, TypeVar
from urllib.parse import unquote

from agentkit.memory import AgentKitMemoryError, CompactorConfig, Pool
from agentkit.memory._ids import item_sort_key
from agentkit.memory._locks import (
    _LOCKS_DIRNAME,
    atomic_write_json,
    file_lock,
    finite_nonneg_float,
    nonneg_int,
    read_regular_bytes,
    state_subdir,
)
from agentkit.memory._quota import record_profile_quota_backoff
from agentkit.memory._routing import PoolRouting

UnitKind = Literal["patrol", "oversized", "buffer"]
COMPACTOR_CORE_PROGRAM = "agentkit-compactor-core"
_COMPACTOR_DIRNAME = "compactor"
_CORE_TIMEOUT_SECONDS = 30.0
_US = 1_000_000
_U64_MAX = (1 << 64) - 1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class CompactorUnit:
    """One scheduled Compactor wake target produced by `next_unit()`."""

    kind: UnitKind
    pool: Pool
    reason: str
    channel: str | None = None
    buffer_ids: tuple[str, ...] = ()


@dataclass(slots=True)
class ChannelProgress:
    """Per-channel retry backoff, no-progress backoff, page cursor, and small-channel streak."""

    retry_after: float = 0.0
    failures: int = 0
    no_progress_until: float = 0.0
    no_progress_count: int = 0
    cursor_item_id: str = ""
    small_streak: int = 0


@dataclass(slots=True)
class ItemBackoff:
    """Per-buffered-item retry backoff preventing head-of-line blocking."""

    flush_retry_after: float = 0.0
    failures: int = 0


@dataclass(slots=True)
class CompactorState:
    """Persisted Compactor scheduling state for one pool."""

    last_run_at: float = 0.0
    last_patrol_at: float = 0.0
    channels: dict[str, ChannelProgress] = field(default_factory=dict)
    buffer_items: dict[str, ItemBackoff] = field(default_factory=dict)
    last_sync_at: float = 0.0


_Record = TypeVar("_Record", ChannelProgress, ItemBackoff, CompactorState)
_Field = str | int


def _core_bin() -> str:
    program = os.environ.get("AGENTKIT_COMPACTOR_CORE_BIN") or shutil.which(
        COMPACTOR_CORE_PROGRAM
    )
    if not program:
        raise AgentKitMemoryError(f"{COMPACTOR_CORE_PROGRAM} is not installed")
    return program


def _line(row: Sequence[_Field]) -> bytes:
    parts = (
        str(v)
        .replace("%", "%25")
        .replace("\t", "%09")
        .replace("\n", "%0A")
        .replace("\r", "%0D")
        for v in row
    )
    return ("\t".join(parts) + "\n").encode("utf-8")


def _unline(raw: bytes) -> list[str]:
    try:
        text = raw.decode("utf-8", errors="strict")
        return [
            unquote(part, errors="strict")
            for part in text.removesuffix("\n").removesuffix("\r").split("\t")
        ]
    except UnicodeDecodeError as exc:
        raise _bad_reply([repr(raw)]) from exc


def _us(seconds: float) -> int:
    if math.isnan(seconds) or seconds <= 0.0:
        return 0
    if math.isinf(seconds) or seconds >= _U64_MAX / _US:
        return _U64_MAX
    return min(_U64_MAX, max(1, round(seconds * _US)))


def _signed_us(seconds: float) -> int:
    if math.isnan(seconds):
        return 0
    if seconds >= _I64_MAX / _US:
        return _I64_MAX
    if seconds <= _I64_MIN / _US:
        return _I64_MIN
    return max(_I64_MIN, min(_I64_MAX, round(seconds * _US)))


def _u(value: int) -> int:
    return min(_U64_MAX, max(0, value))


def _bad_reply(reply: Sequence[str]) -> AgentKitMemoryError:
    return AgentKitMemoryError(
        f"unknown answer from {COMPACTOR_CORE_PROGRAM}: {list(reply)}"
    )


def _nat(text: str, reply: Sequence[str]) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise _bad_reply(reply) from exc
    if value < 0:
        raise _bad_reply(reply)
    return value


def _timeout_error() -> AgentKitMemoryError:
    return AgentKitMemoryError(
        f"{COMPACTOR_CORE_PROGRAM} timed out after {_CORE_TIMEOUT_SECONDS:g}s"
    )


def _exchange_line(
    stdin_fd: int,
    stdout_fd: int,
    payload: bytes,
    read_buf: bytearray,
    deadline: float,
) -> tuple[bytes | None, bool]:
    write_view = memoryview(payload)
    written = 0
    stdin_open = len(write_view) > 0
    stdout_eof = False
    with selectors.DefaultSelector() as sel:
        if stdin_open:
            sel.register(stdin_fd, selectors.EVENT_WRITE)
        sel.register(stdout_fd, selectors.EVENT_READ)
        while True:
            nl = read_buf.find(b"\n")
            if nl != -1 and (not stdin_open or written >= len(write_view)):
                line = bytes(read_buf[: nl + 1])
                del read_buf[: nl + 1]
                return line, False
            if stdout_eof and (not stdin_open or written >= len(write_view)):
                if read_buf:
                    line = bytes(read_buf)
                    read_buf.clear()
                    return line, True
                return None, True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _timeout_error()
            events = sel.select(remaining)
            if not events:
                raise _timeout_error()
            for key, _ in events:
                if key.fd == stdin_fd:
                    try:
                        n = os.write(stdin_fd, write_view[written:])
                    except BlockingIOError:
                        continue
                    except OSError:
                        stdin_open = False
                        sel.unregister(stdin_fd)
                        continue
                    written += n
                    if written >= len(write_view):
                        stdin_open = False
                        sel.unregister(stdin_fd)
                elif key.fd == stdout_fd:
                    try:
                        chunk = os.read(stdout_fd, 4096)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        stdout_eof = True
                        sel.unregister(stdout_fd)
                    else:
                        read_buf.extend(chunk)


def _drain_stdout(stdout_fd: int, read_buf: bytearray, deadline: float) -> bytes:
    with selectors.DefaultSelector() as sel:
        sel.register(stdout_fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _timeout_error()
            events = sel.select(remaining)
            if not events:
                raise _timeout_error()
            try:
                chunk = os.read(stdout_fd, 4096)
            except BlockingIOError:
                continue
            except OSError:
                break
            if not chunk:
                break
            read_buf.extend(chunk)
    return bytes(read_buf)


def _ask(
    rows: Iterable[Sequence[_Field]],
    on_need_miss: Callable[[], Iterable[Sequence[_Field]]] | None = None,
) -> list[list[str]]:
    payload = b"".join(map(_line, rows))
    if on_need_miss is None:
        try:
            proc = subprocess.run(
                [_core_bin()],
                input=payload,
                capture_output=True,
                check=False,
                timeout=_CORE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise _timeout_error() from exc
        except OSError as exc:
            raise AgentKitMemoryError(
                f"could not run {COMPACTOR_CORE_PROGRAM}: {exc}"
            ) from exc
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", errors="replace").strip()
            raise AgentKitMemoryError(
                f"{COMPACTOR_CORE_PROGRAM} failed with {proc.returncode}: {detail}"
            )
        raw_lines = proc.stdout.splitlines()
        if not raw_lines:
            raise _bad_reply([])
        return [_unline(line) for line in raw_lines]

    with tempfile.TemporaryFile() as err_file:
        deadline = time.monotonic() + _CORE_TIMEOUT_SECONDS
        try:
            pop = subprocess.Popen(
                [_core_bin()],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_file,
            )
        except OSError as exc:
            raise AgentKitMemoryError(
                f"could not run {COMPACTOR_CORE_PROGRAM}: {exc}"
            ) from exc
        with pop:
            assert pop.stdin and pop.stdout
            stdin_fd = pop.stdin.fileno()
            stdout_fd = pop.stdout.fileno()
            os.set_blocking(stdin_fd, False)
            os.set_blocking(stdout_fd, False)
            reply: list[str] | None = None
            trailing = b""
            read_buf = bytearray()
            try:
                first, eof = _exchange_line(
                    stdin_fd, stdout_fd, payload, read_buf, deadline
                )
                reply = _unline(first) if first else None
                if reply == ["need_miss_counts"]:
                    miss_payload = b"".join(map(_line, on_need_miss()))
                    second, eof = _exchange_line(
                        stdin_fd, stdout_fd, miss_payload, read_buf, deadline
                    )
                    reply = _unline(second) if second else None
                with contextlib.suppress(OSError):
                    pop.stdin.close()
                trailing = (
                    bytes(read_buf)
                    if eof
                    else _drain_stdout(stdout_fd, read_buf, deadline)
                )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _timeout_error()
                try:
                    rc = pop.wait(timeout=remaining)
                except subprocess.TimeoutExpired as exc:
                    raise _timeout_error() from exc
            except BaseException:
                if pop.poll() is None:
                    with contextlib.suppress(OSError):
                        pop.kill()
                raise
        err_file.seek(0)
        stderr = err_file.read()
    if rc != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise AgentKitMemoryError(
            f"{COMPACTOR_CORE_PROGRAM} failed with {rc}: {detail}"
        )
    if reply is None or trailing:
        raise _bad_reply(reply or [])
    return [reply]


def _ask1(rows: Iterable[Sequence[_Field]]) -> list[str]:
    replies = _ask(rows)
    if len(replies) != 1:
        raise _bad_reply(replies[0])
    return replies[0]


def _prog(slug: str, p: ChannelProgress) -> tuple[_Field, ...]:
    return (
        slug,
        _us(p.retry_after),
        _u(p.failures),
        _us(p.no_progress_until),
        _u(p.no_progress_count),
        p.cursor_item_id,
        _u(p.small_streak),
    )


def _mutate_channel(
    state: CompactorState, slug: str, cmd: str, *extra: _Field, now: float
) -> None:
    p = state.channels.get(slug, ChannelProgress())
    r = _ask1([(cmd, *_prog(slug, p), *extra)])
    match r:
        case [
            "channel",
            out_slug,
            retry,
            fails,
            np_until,
            np_cnt,
            cursor,
            streak,
        ] if out_slug == slug:
            state.channels[out_slug] = ChannelProgress(
                _nat(retry, r) / _US,
                _nat(fails, r),
                _nat(np_until, r) / _US,
                _nat(np_cnt, r),
                cursor,
                _nat(streak, r),
            )
            state.last_run_at = now
        case _:
            raise _bad_reply(r)


def compactor_lock_path(state_dir: Path, pool: Pool) -> Path:
    """Return `<state_dir>/locks/compactor-<pool>.lock` after creating its directory safely."""
    return state_subdir(state_dir, _LOCKS_DIRNAME) / f"compactor-{pool.value}.lock"


def compactor_state_path(state_dir: Path, pool: Pool) -> Path:
    """Return `<state_dir>/compactor/<pool>.json` after creating its directory safely."""
    return state_subdir(state_dir, _COMPACTOR_DIRNAME) / f"{pool.value}.json"


def _load_fields(cls: type[_Record], entry: Mapping[str, Any]) -> _Record:
    record = cls()
    for f in fields(cls):
        default, value = getattr(record, f.name), entry.get(f.name)
        if isinstance(default, float):
            setattr(record, f.name, finite_nonneg_float(value))
        elif isinstance(default, int):
            setattr(record, f.name, nonneg_int(value))
        elif isinstance(default, str) and isinstance(value, str):
            setattr(record, f.name, value)
    return record


def _load_records(cls: type[_Record], entries: object) -> dict[str, _Record]:
    if not isinstance(entries, dict):
        return {}
    return {
        k: _load_fields(cls, v) for k, v in entries.items() if k and isinstance(v, dict)
    }


def load_compactor_state(state_dir: Path, pool: Pool) -> CompactorState:
    """Load persisted Compactor scheduling state for `pool`, resetting safely if absent/corrupt."""
    path = compactor_state_path(state_dir, pool)
    if not path.exists() or path.is_symlink():
        return CompactorState()
    try:
        data = json.loads((read_regular_bytes(path) or b"").decode("utf-8"))
    except ValueError:
        return CompactorState()
    if not isinstance(data, dict):
        return CompactorState()
    state = _load_fields(CompactorState, data)
    state.channels = _load_records(ChannelProgress, data.get("channels"))
    state.buffer_items = _load_records(ItemBackoff, data.get("buffer_items"))
    return state


def save_compactor_state(state_dir: Path, pool: Pool, state: CompactorState) -> None:
    """Persist Compactor scheduling state atomically with file and directory fsync."""
    path = compactor_state_path(state_dir, pool)
    with file_lock(path.with_suffix(".lock")):
        atomic_write_json(path, asdict(state))


def prune_compactor_state(state: CompactorState, routing: PoolRouting) -> None:
    """Drop stale backoff entries for channels or buffer items no longer present."""
    replies = _ask(
        [
            ("prune",),
            *(("channel", *_prog(s, p)) for s, p in state.channels.items()),
            *(("live_channel", s) for s in routing.channels),
            *(
                ("buffer", i, _us(b.flush_retry_after), _u(b.failures))
                for i, b in state.buffer_items.items()
            ),
            *(("live_buffer", i) for i in routing.buffer_ids),
        ]
    )
    if replies[-1] != ["done"]:
        raise _bad_reply(replies[-1])
    kept_ch, kept_buf = set[str](), set[str]()
    for row in replies[:-1]:
        match row:
            case ["channel", slug]:
                kept_ch.add(slug)
            case ["buffer", iid]:
                kept_buf.add(iid)
            case _:
                raise _bad_reply(row)
    state.channels = {s: p for s, p in state.channels.items() if s in kept_ch}
    state.buffer_items = {i: b for i, b in state.buffer_items.items() if i in kept_buf}


def record_channel_failure(
    state: CompactorState, slug: str, *, now: float, cursor_item_id: str | None = None
) -> None:
    """Apply exponential per-channel backoff so a failing channel never starves peers."""
    _mutate_channel(
        state,
        slug,
        "record_channel_failure",
        _us(now),
        int(cursor_item_id is not None),
        cursor_item_id or "",
        now=now,
    )


def record_channel_page_progress(
    state: CompactorState, slug: str, *, cursor_item_id: str, now: float
) -> None:
    """Checkpoint page progress mid-channel without advancing `channel.checked`."""
    _mutate_channel(
        state, slug, "record_channel_page_progress", cursor_item_id, now=now
    )


def record_compactor_outage(
    state_dir: Path,
    pool: Pool,
    state: CompactorState,
    *,
    seat_name: str,
    error_kind: str | None,
    detail: str,
    retry_after_s: float | None,
    now: float,
) -> None:
    """Advance profile quota breaker monotonically using provider `retry_after_s` or backoff."""
    state.last_run_at = now
    record_profile_quota_backoff(
        state_dir,
        seat_name,
        retry_after_s=retry_after_s,
        error_kind=error_kind or "quota_exhausted",
        detail=detail,
        now=now,
    )
    save_compactor_state(state_dir, pool, state)


def record_channel_completed(
    state: CompactorState,
    slug: str,
    *,
    member_count: int,
    policy: CompactorConfig,
    now: float,
    was_patrol: bool,
    was_oversized: bool,
) -> None:
    """Clear channel cursor/retry backoff, update `small_streak` and oversized `no_progress_until`."""
    _mutate_channel(
        state,
        slug,
        "record_channel_completed",
        _u(member_count),
        _u(policy.drawer_soft_min),
        _u(policy.drawer_soft_max),
        _us(now),
        int(was_oversized),
        now=now,
    )
    if was_patrol:
        state.last_patrol_at = now


def record_buffer_item_failure(
    state: CompactorState, item_id: str, *, now: float
) -> None:
    """Apply exponential per-item `flush_retry_after` backoff preventing HOL blocking."""
    b = state.buffer_items.get(item_id, ItemBackoff())
    r = _ask1(
        [
            (
                "record_buffer_failure",
                item_id,
                _us(b.flush_retry_after),
                _u(b.failures),
                _us(now),
            )
        ]
    )
    match r:
        case ["buffer", out_id, retry, fails] if out_id == item_id:
            state.buffer_items[out_id] = ItemBackoff(
                _nat(retry, r) / _US, _nat(fails, r)
            )
        case _:
            raise _bad_reply(r)


def is_within_min_gap(last_at: float, policy: CompactorConfig, now: float) -> bool:
    """Return True when `last_at` is still inside `policy.min_gap_minutes`."""
    r = _ask1(
        [
            (
                "is_within_min_gap",
                _us(last_at),
                _us(policy.min_gap_minutes * 60.0),
                _us(now),
            )
        ]
    )
    if r in (["1"], ["0"]):
        return r[0] == "1"
    raise _bad_reply(r)


def _misses(
    src: Mapping[str, int] | Callable[[], Mapping[str, int]] | None,
) -> Mapping[str, int]:
    return {} if src is None else (src() if callable(src) else src)


def _buf_rows(
    routing: PoolRouting,
    created_at: Mapping[str, float],
    state: CompactorState | None = None,
) -> list[tuple[_Field, ...]]:
    return [
        (
            "buf",
            iid,
            _signed_us(created_at[iid]),
            item_sort_key(iid)[0],
            _us(b.flush_retry_after)
            if state is not None and (b := state.buffer_items.get(iid))
            else 0,
        )
        for iid in routing.buffer_ids
    ]


def select_flush_unit(
    routing: PoolRouting,
    buffer_created_at: Mapping[str, float],
    policy: CompactorConfig,
) -> CompactorUnit | None:
    """Select an explicit flush batch ordered oldest-first by the verified core."""
    reply = _ask1(
        [
            ("select_flush", _u(policy.buffer_batch_size)),
            *_buf_rows(routing, buffer_created_at),
        ]
    )
    match reply:
        case ["ok", "idle"]:
            return None
        case ["ok", "batch", *ids] if ids:
            return CompactorUnit(
                "buffer", routing.pool, "explicit flush", buffer_ids=tuple(ids)
            )
        case _:
            raise _bad_reply(reply)


def select_patrol_unit(
    routing: PoolRouting,
    miss_counts: Mapping[str, int] | Callable[[], Mapping[str, int]] | None,
) -> CompactorUnit | None:
    """Select an explicit patrol channel ordered by the verified core."""
    if not routing.channels:
        return None
    counts = _misses(miss_counts)
    reply = _ask1(
        [
            ("select_patrol",),
            *(
                ("cand", ch.slug, ch.checked, _u(counts.get(ch.slug, 0)))
                for ch in routing.channels.values()
            ),
        ]
    )
    match reply:
        case ["ok", "idle"]:
            return None
        case ["ok", "patrol", slug, checked]:
            return CompactorUnit(
                "patrol",
                routing.pool,
                f"explicit patrol (checked={checked})",
                channel=slug,
            )
        case _:
            raise _bad_reply(reply)


def next_unit(
    routing: PoolRouting,
    compactor_state: CompactorState,
    policy: CompactorConfig,
    now: float,
    *,
    miss_counts: Mapping[str, int] | Callable[[], Mapping[str, int]] | None = None,
    buffer_created_at: Mapping[str, float],
) -> CompactorUnit | None:
    """Select the next starvation-free Compactor wake unit per R6 priority ordering."""
    rows: list[tuple[_Field, ...]] = [
        (
            "next_unit",
            _us(now),
            _us(compactor_state.last_run_at),
            _us(compactor_state.last_patrol_at),
            _us(policy.min_gap_minutes * 60.0),
            _us(policy.patrol_interval_hours * 3600.0),
            _us(policy.buffer_max_age_hours * 3600.0),
            _u(policy.buffer_high),
            _u(policy.buffer_batch_size),
            _u(policy.drawer_soft_max),
        ),
        *(
            (
                "ch",
                ch.slug,
                ch.checked,
                len(ch.members),
                _us(p.retry_after)
                if (p := compactor_state.channels.get(ch.slug))
                else 0,
                _us(p.no_progress_until) if p else 0,
            )
            for ch in routing.channels.values()
        ),
        *_buf_rows(routing, buffer_created_at, compactor_state),
        ("end",),
    ]
    reply = _ask(
        rows,
        lambda: [
            *(("miss", s, _u(c)) for s, c in _misses(miss_counts).items()),
            ("end",),
        ],
    )[0]
    match reply:
        case ["ok", "idle"]:
            return None
        case ["ok", "patrol", slug, checked]:
            return CompactorUnit(
                "patrol",
                routing.pool,
                f"reserved periodic patrol (checked={checked})",
                channel=slug,
            )
        case ["ok", "aged_buffer", age_us, *ids] if ids:
            age_h = _nat(age_us, reply) / (_US * 3600.0)
            return CompactorUnit(
                "buffer",
                routing.pool,
                f"aged L0 buffer ({age_h:.1f}h >= {policy.buffer_max_age_hours:g}h)",
                buffer_ids=tuple(ids),
            )
        case ["ok", "oversized", slug, count]:
            return CompactorUnit(
                "oversized",
                pool=routing.pool,
                reason=f"oversized channel ({_nat(count, reply)} > {policy.drawer_soft_max})",
                channel=slug,
            )
        case ["ok", "high_buffer", total, *ids] if ids:
            return CompactorUnit(
                "buffer",
                routing.pool,
                f"high-count L0 buffer ({_nat(total, reply)} >= {policy.buffer_high})",
                buffer_ids=tuple(ids),
            )
        case _:
            raise _bad_reply(reply)
