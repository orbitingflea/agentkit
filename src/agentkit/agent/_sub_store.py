"""Per-scope session text-subscription store with atomic flock persistence."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import secrets
import stat
import time
from collections.abc import Callable, Generator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, TypeAlias, TypeVar

from agentkit.agent._errors import ConfigError, SubscriptionError
from agentkit.agent._sub_scope import (
    SubscriptionScope,
    dir_chain,
    expand_path,
    filter_paths,
    intersect_entries,
    prune_old_files,
    resolve_allowlist_items,
    resolve_home,
    resolve_subscription_scope,
    sha256_hex,
    write_private_file,
)
from agentkit.agent._sub_state import (
    SUBSCRIPTIONS_SCHEMA_VERSION,
    ReadTracker,
    SubscriptionState,
    filter_tracker,
    parse_state,
)

DEFAULT_IDLE_PRUNE_SECONDS: Final[float] = 30.0 * 86400.0
DEFAULT_ANNOUNCED_PRUNE_SECONDS: Final[float] = 7.0 * 86400.0
_SUBS_PARTS: Final[tuple[str, ...]] = ("state", "subscriptions")
_T = TypeVar("_T")

SyncOutcome: TypeAlias = Literal["absent", "seeded", "handoff", "same"]


def _utc_now() -> str:
    return datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds") + "Z"


@contextlib.contextmanager
def _subs_lock(home_dir: Path) -> Generator[Path, None, None]:
    subs_dir = dir_chain(home_dir / ".agentkit", _SUBS_PARTS, create=True)
    assert subs_dir is not None
    lock_path = subs_dir / ".lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise SubscriptionError(f"cannot open lock {lock_path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SubscriptionError(f"{lock_path} is not a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield subs_dir
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_state(path: Path) -> SubscriptionState | None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SubscriptionError(
            f"cannot open subscription state {path}: {exc}"
        ) from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SubscriptionError(f"{path} is not a regular file")
        with open(fd, "rb", closefd=False) as fh:
            raw = fh.read()
        state = parse_state(path, raw)
        with contextlib.suppress(OSError):
            os.utime(fd)
        return state
    except SubscriptionError:
        raise
    except OSError as exc:
        raise SubscriptionError(
            f"cannot read subscription state {path}: {exc}"
        ) from exc
    finally:
        os.close(fd)


def _write_state(subs_dir: Path, scope_id: str, state: SubscriptionState) -> None:
    target = subs_dir / f"{scope_id}.json"
    with contextlib.suppress(FileNotFoundError):
        if not stat.S_ISREG(os.lstat(target).st_mode):
            raise SubscriptionError(f"{target} is not a regular file")
    tmp = subs_dir / f".{scope_id}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    payload = (
        json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n"
    ).encode()
    try:
        write_private_file(tmp, payload)
        os.replace(tmp, target)
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise SubscriptionError(f"cannot write {target}: {exc}") from exc


def _resolve_target(target: str | SubscriptionScope) -> SubscriptionScope:
    return (
        target
        if isinstance(target, SubscriptionScope)
        else resolve_subscription_scope(target)
    )


def _check_paths(paths: object) -> None:
    if isinstance(paths, (str, bytes, bytearray)) or not isinstance(paths, Sequence):
        raise ConfigError(
            "paths must be a sequence of paths, not a single string or bytes"
        )
    if not paths:
        raise ConfigError("at least one path is required")


def _require_regular_files(paths: Sequence[str]) -> None:
    for path in paths:
        try:
            if not stat.S_ISREG(os.stat(path).st_mode):
                raise ConfigError(f"cannot subscribe {path!r}: not a regular file")
        except OSError as exc:
            raise ConfigError(f"cannot subscribe {path!r}: {exc}") from exc


def sync_pending_sentinel(home_dir: Path, scope_id: str, *, active: bool) -> None:
    """Create or unlink the 0-byte .pending/<scope_id> sentinel without creating dirs on clear."""
    if active:
        pdir = dir_chain(
            home_dir / ".agentkit", (*_SUBS_PARTS, ".pending"), create=True
        )
        assert pdir is not None
        sentinel = pdir / scope_id
        try:
            fd = os.open(sentinel, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise SubscriptionError(
                        f"pending sentinel {sentinel} is not a regular file"
                    )
                os.utime(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            raise SubscriptionError(
                f"cannot write pending sentinel {sentinel}: {exc}"
            ) from exc
        return
    try:
        pdir = dir_chain(
            home_dir / ".agentkit", (*_SUBS_PARTS, ".pending"), create=False
        )
    except SubscriptionError:
        return
    if pdir is not None:
        with contextlib.suppress(OSError):
            os.unlink(pdir / scope_id)


def read_subscriptions(
    target: str | SubscriptionScope, *, home: Path | None = None
) -> SubscriptionState | None:
    """Read subscription state for target without creating files on disk."""
    scope = _resolve_target(target)
    subs_dir = dir_chain(resolve_home(home) / ".agentkit", _SUBS_PARTS, create=False)
    return (
        None if subs_dir is None else _read_state(subs_dir / f"{scope.scope_id}.json")
    )


def subscribe(
    target: str | SubscriptionScope,
    paths: Sequence[Path | str],
    *,
    home: Path | None = None,
    cwd: Path | None = None,
    session_id: str | None = None,
) -> SubscriptionState:
    """Validate and add regular file paths or allowed catalog names to target's subscription list."""
    _check_paths(paths)
    scope = _resolve_target(target)
    home_dir = resolve_home(home)
    if read_subscriptions(scope, home=home_dir) is None:
        _require_regular_files([expand_path(p, home=home_dir, cwd=cwd) for p in paths])
    with _subs_lock(home_dir) as subs_dir:
        existing = _read_state(subs_dir / f"{scope.scope_id}.json")
        allowlist = existing.allowlist if existing is not None else None
        normalized = resolve_allowlist_items(
            paths, allowlist, home=home_dir, cwd=cwd, action="subscribe"
        )
        _require_regular_files(normalized)
        entries = list(existing.entries) if existing is not None else []
        seen_real = {os.path.realpath(item) for item in entries}
        changed = existing is None
        for item in normalized:
            real = os.path.realpath(item)
            if real not in seen_real:
                entries.append(item)
                seen_real.add(real)
                changed = True
        next_sid = (
            session_id
            if session_id is not None
            else (existing.last_session_id if existing is not None else None)
        )
        changed = changed or (
            existing is not None and next_sid != existing.last_session_id
        )
        updated = _utc_now() if changed or existing is None else existing.updated_at
        state = SubscriptionState(
            SUBSCRIPTIONS_SCHEMA_VERSION,
            tuple(entries),
            next_sid,
            updated,
            allowlist=allowlist,
            read_tracker=existing.read_tracker if existing is not None else None,
        )
        if changed:
            _write_state(subs_dir, scope.scope_id, state)
        return state


def unsubscribe(
    target: str | SubscriptionScope,
    paths: Sequence[Path | str],
    *,
    home: Path | None = None,
    cwd: Path | None = None,
) -> SubscriptionState | None:
    """Remove matching paths or allowed catalog names without creating missing state."""
    _check_paths(paths)
    scope = _resolve_target(target)
    home_dir = resolve_home(home)
    if read_subscriptions(scope, home=home_dir) is None:
        return None
    with _subs_lock(home_dir) as locked:
        existing = _read_state(locked / f"{scope.scope_id}.json")
        if existing is None:
            return None
        norms = resolve_allowlist_items(
            paths, existing.allowlist, home=home_dir, cwd=cwd, action="unsubscribe"
        )
        kept = filter_paths(existing.entries, norms, keep=False)
        next_tracker = filter_tracker(existing.read_tracker, norms, keep=False)
        if kept == existing.entries and next_tracker == existing.read_tracker:
            return existing
        state = SubscriptionState(
            SUBSCRIPTIONS_SCHEMA_VERSION,
            kept,
            existing.last_session_id,
            _utc_now(),
            allowlist=existing.allowlist,
            read_tracker=next_tracker,
        )
        _write_state(locked, scope.scope_id, state)
        if next_tracker is None:
            sync_pending_sentinel(home_dir, scope.scope_id, active=False)
        return state


def sync_scope_state(
    scope: SubscriptionScope,
    *,
    session_id: str,
    default_paths: Sequence[str] = (),
    allowlist: tuple[tuple[str, str], ...] | None = None,
    update_session: bool = True,
    home: Path | None = None,
) -> tuple[SubscriptionState | None, SyncOutcome]:
    """Read state, lazily seed defaults or allowlist, intersect entries, or update session_id on handoff."""
    home_dir = resolve_home(home)
    effective_defaults = (
        intersect_entries(default_paths, allowlist)
        if allowlist is not None
        else tuple(dict.fromkeys(default_paths))
    )
    existing = read_subscriptions(scope, home=home_dir)
    if existing is None and not effective_defaults and allowlist is None:
        return None, "absent"
    if existing is not None:
        need_session = update_session and existing.last_session_id != session_id
        need_allow = allowlist is not None and (
            existing.allowlist != allowlist
            or intersect_entries(existing.entries, allowlist) != existing.entries
        )
        if not need_session and not need_allow:
            return existing, "same"
    with _subs_lock(home_dir) as subs_dir:
        current = _read_state(subs_dir / f"{scope.scope_id}.json")
        if current is None:
            if not effective_defaults and allowlist is None:
                return None, "absent"
            seeded = SubscriptionState(
                SUBSCRIPTIONS_SCHEMA_VERSION,
                effective_defaults,
                session_id,
                _utc_now(),
                allowlist=allowlist,
            )
            _write_state(subs_dir, scope.scope_id, seeded)
            return seeded, ("seeded" if effective_defaults else "absent")
        next_allow = allowlist if allowlist is not None else current.allowlist
        next_entries = (
            intersect_entries(current.entries, allowlist)
            if allowlist is not None
            else current.entries
        )
        handoff = update_session and current.last_session_id != session_id
        next_sid = session_id if handoff else current.last_session_id
        next_tracker = (
            None
            if (handoff and not next_entries)
            else filter_tracker(current.read_tracker, next_entries, keep=True)
        )
        if (
            not handoff
            and next_allow == current.allowlist
            and next_entries == current.entries
            and next_tracker == current.read_tracker
        ):
            return current, "same"
        updated = SubscriptionState(
            SUBSCRIPTIONS_SCHEMA_VERSION,
            next_entries,
            next_sid,
            _utc_now(),
            allowlist=next_allow,
            read_tracker=next_tracker,
        )
        _write_state(subs_dir, scope.scope_id, updated)
        if next_tracker is None and current.read_tracker is not None:
            sync_pending_sentinel(home_dir, scope.scope_id, active=False)
        return updated, ("handoff" if handoff else "same")


def update_read_tracker(
    scope: SubscriptionScope,
    transform: Callable[[SubscriptionState], tuple[ReadTracker | None, _T]],
    *,
    max_nudges: int,
    home: Path | None = None,
) -> tuple[SubscriptionState | None, _T | None]:
    """Atomically transform scope's ReadTracker under flock and synchronize its .pending sentinel."""
    home_dir = resolve_home(home)
    with _subs_lock(home_dir) as subs_dir:
        current = _read_state(subs_dir / f"{scope.scope_id}.json")
        if current is None:
            sync_pending_sentinel(home_dir, scope.scope_id, active=False)
            return None, None
        next_tracker, payload = transform(current)
        if next_tracker is not None and not next_tracker.pending:
            next_tracker = None
        active = (
            next_tracker is not None
            and bool(next_tracker.pending)
            and next_tracker.nudges < max_nudges
        )
        state = current
        if next_tracker != current.read_tracker:
            state = SubscriptionState(
                SUBSCRIPTIONS_SCHEMA_VERSION,
                current.entries,
                current.last_session_id,
                current.updated_at,
                allowlist=current.allowlist,
                read_tracker=next_tracker,
            )
            _write_state(subs_dir, scope.scope_id, state)
        sync_pending_sentinel(home_dir, scope.scope_id, active=active)
        return state, payload


def reconcile_pending_sentinel(
    scope: SubscriptionScope,
    *,
    max_nudges: int,
    home: Path | None = None,
) -> None:
    """Reconcile an existing .pending/<scope_id> sentinel under flock without creating missing dirs."""
    home_dir = resolve_home(home)
    sentinel = home_dir.joinpath(".agentkit", *_SUBS_PARTS, ".pending", scope.scope_id)
    try:
        os.lstat(sentinel)
    except OSError:
        return
    try:
        with _subs_lock(home_dir) as subs_dir:
            try:
                current = _read_state(subs_dir / f"{scope.scope_id}.json")
            except SubscriptionError:
                current = None
            active = (
                max_nudges > 0
                and current is not None
                and current.read_tracker is not None
                and bool(current.read_tracker.pending)
                and current.read_tracker.nudges < max_nudges
            )
            sync_pending_sentinel(home_dir, scope.scope_id, active=active)
    except SubscriptionError:
        return


def _has_stale_json(subs_dir: Path, *, cutoff: float, exclude: str | None) -> bool:
    with contextlib.suppress(OSError):
        for entry in os.scandir(subs_dir):
            if not entry.name.endswith(".json") or entry.name == exclude:
                continue
            with contextlib.suppress(OSError):
                st = os.lstat(entry.path)
                if stat.S_ISREG(st.st_mode) and st.st_mtime < cutoff:
                    return True
    return False


def prune_idle_subscriptions(
    home: Path | None = None,
    *,
    exclude_scope_id: str | None = None,
    max_age_seconds: float = DEFAULT_IDLE_PRUNE_SECONDS,
    now: float | None = None,
) -> int:
    """Remove idle subscription JSON files untouched longer than max_age_seconds."""
    home_dir = resolve_home(home)
    try:
        subs_dir = dir_chain(home_dir / ".agentkit", _SUBS_PARTS, create=False)
    except SubscriptionError:
        return 0
    if subs_dir is None:
        return 0
    now_ts = time.time() if now is None else now
    exclude = f"{exclude_scope_id}.json" if exclude_scope_id else None
    if not _has_stale_json(subs_dir, cutoff=now_ts - max_age_seconds, exclude=exclude):
        return 0
    try:
        with _subs_lock(home_dir) as locked:
            removed = prune_old_files(
                locked,
                max_age_seconds=max_age_seconds,
                suffix=".json",
                exclude=exclude,
                now=now_ts,
            )
            pdir = dir_chain(
                home_dir / ".agentkit", (*_SUBS_PARTS, ".pending"), create=False
            )
            if pdir is not None:
                with contextlib.suppress(OSError):
                    for entry in os.scandir(pdir):
                        if entry.name == exclude_scope_id:
                            continue
                        if (locked / f"{entry.name}.json").exists():
                            continue
                        with contextlib.suppress(OSError):
                            st = os.lstat(entry.path)
                            if stat.S_ISREG(st.st_mode):
                                os.unlink(entry.path)
            return removed
    except SubscriptionError:
        return 0


def is_announced(session_id: str, *, home: Path | None = None) -> bool:
    """Check in O(1) stat whether session_id already completed turn-1 announcement."""
    sentinel = resolve_home(home).joinpath(
        ".agentkit", *_SUBS_PARTS, ".announced", sha256_hex(session_id)
    )
    try:
        return stat.S_ISREG(os.lstat(sentinel).st_mode)
    except OSError:
        return False


def mark_announced(
    session_id: str,
    *,
    home: Path | None = None,
    max_age_seconds: float = DEFAULT_ANNOUNCED_PRUNE_SECONDS,
    now: float | None = None,
) -> None:
    """Create a 0-byte announcement sentinel for session_id and prune stale sentinels."""
    ann_dir = dir_chain(
        resolve_home(home) / ".agentkit", (*_SUBS_PARTS, ".announced"), create=True
    )
    assert ann_dir is not None
    prune_old_files(ann_dir, max_age_seconds=max_age_seconds, now=now)
    sentinel = ann_dir / sha256_hex(session_id)
    try:
        os.close(os.open(sentinel, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600))
    except OSError as exc:
        raise SubscriptionError(f"cannot write sentinel {sentinel}: {exc}") from exc


def log_subscription_error(
    problem: str,
    *,
    home: Path | None = None,
    scope_id: str | None = None,
    session_id: str | None = None,
) -> None:
    """Append a structured subscription failure record to errors.jsonl best-effort."""
    try:
        state_dir = dir_chain(resolve_home(home) / ".agentkit", ("state",), create=True)
        assert state_dir is not None
        log_path = state_dir / "errors.jsonl"
        fd = os.open(
            log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return
            rec = {"time": _utc_now(), "source": "subscriptions", "problem": problem}
            if scope_id is not None:
                rec["scope"] = scope_id
            if session_id is not None:
                rec["session_id"] = session_id
            with open(fd, "ab", closefd=False) as fh:
                fh.write((json.dumps(rec, ensure_ascii=False) + "\n").encode())
        finally:
            os.close(fd)
    except (OSError, SubscriptionError):
        return
