"""Session state storage, locking, atomic JSON/JSONL I/O, and telemetry events."""

from __future__ import annotations

import contextlib
import datetime
import errno
import hashlib
import json
import math
import os
import shlex
import stat
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit.agent import parse_session_target
from agentkit.memory import (
    ITEM_ID_RE,
    AgentKitMemoryError,
    CatalogEntry,
    Pool,
    RevisionMarker,
    SeatProfile,
    SessionContext,
    ValidationError,
)
from agentkit.memory._ids import item_sort_key
from agentkit.memory._locks import (
    _open_rw_file,
    atomic_write_json,
    ensure_safe_dir,
    file_lock,
    nonneg_int,
)
from agentkit.memory._store import load_item

_TELEMETRY_FILENAME = "telemetry.jsonl"
_EVENTS_FILENAME = "events.jsonl"
_ORGANIZER_LOG_FILENAME = "organizer.jsonl"
_SELECTOR_LOG_FILENAME = "selector.jsonl"
_SESSIONS_DIRNAME = "sessions"
_MAX_EVENT_DETAIL_CHARS = 500


def _flag_arg(flag: str, value: str) -> str:
    quoted = shlex.quote(value)
    return f"{flag}={quoted}" if value.startswith("-") else f"{flag} {quoted}"


def format_read_cmd(session_id: str, *, host_config: Path | None = None) -> str:
    """Build a shell-safe `agentkit memory read` command, including `--host` when configured."""
    cmd = f"agentkit memory read <id> {_flag_arg('--session', session_id)}"
    if host_config is not None:
        resolved = host_config.expanduser().resolve()
        cmd += f" {_flag_arg('--host', str(resolved))}"
    return cmd


def format_overflow_cmd(token: str, *, host_config: Path | None = None) -> str:
    """Build a shell-safe `agentkit memory overflow` command, including `--host` when configured."""
    cmd = f"agentkit memory overflow {token}"
    if host_config is not None:
        resolved = host_config.expanduser().resolve()
        cmd += f" {_flag_arg('--host', str(resolved))}"
    return cmd


def default_state_dir() -> Path:
    """Return the host-local ephemeral state directory (`~/.local/state/agentkit-memory`)."""
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return base / "agentkit-memory"


def _validate_session_id(session: str) -> str:
    if not session or not session.strip():
        raise ValidationError("session id cannot be empty")
    if "\0" in session or "\n" in session or "\r" in session:
        raise ValidationError(f"invalid session id: {session!r}")
    return session


def _read_exact_slice(fd: int, start: int, length: int) -> bytes:
    os.lseek(fd, start, os.SEEK_SET)
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        data = os.read(fd, remaining)
        if not data:
            break
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _find_clean_jsonl_end(fd: int, size: int) -> int:
    if size <= 0:
        return 0
    if _read_exact_slice(fd, size - 1, 1) == b"\n":
        return size
    pos = size
    while pos > 0:
        read_start = max(0, pos - 4096)
        chunk = _read_exact_slice(fd, read_start, pos - read_start)
        if not chunk:
            return 0
        nl = chunk.rfind(b"\n")
        if nl != -1:
            return read_start + nl + 1
        pos = read_start
    return 0


def _append_jsonl(state_dir: Path, filename: str, record: Mapping[str, Any]) -> None:
    ensure_safe_dir(state_dir)
    log_path = state_dir / filename
    lock_path = state_dir / f".{filename}.lock"
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8", "replace")
    flags = (
        os.O_RDWR
        | os.O_CREAT
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    with file_lock(lock_path):
        if log_path.is_symlink():
            raise AgentKitMemoryError(f"log file cannot be a symlink: {log_path}")
        fd = _open_rw_file(log_path, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise AgentKitMemoryError(
                    f"log file must be a regular file: {log_path}"
                )
            if (st.st_mode & 0o600) != 0o600:
                os.fchmod(fd, 0o600)
            clean_end = _find_clean_jsonl_end(fd, st.st_size)
            if clean_end != st.st_size:
                os.ftruncate(fd, clean_end)
            os.lseek(fd, clean_end, os.SEEK_SET)
            view = memoryview(line)
            written = 0
            try:
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError(errno.EIO, "short write appending jsonl")
                    written += n
                os.fsync(fd)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.ftruncate(fd, clean_end)
                raise
        finally:
            os.close(fd)


def append_event(
    state_dir: Path,
    *,
    event: str,
    status: str,
    session: str | None = None,
    detail: str = "",
) -> None:
    """Append a compact host-local diagnostic event for skipped or failed triggers."""
    record: dict[str, Any] = {
        "ts": datetime.datetime.now(datetime.UTC).isoformat(),
        "event": event,
        "status": status,
    }
    if session is not None:
        record["session"] = session
    trimmed = detail.strip()
    if trimmed:
        record["detail"] = trimmed[:_MAX_EVENT_DETAIL_CHARS]
    _append_jsonl(state_dir, _EVENTS_FILENAME, record)


def _log_event_safe(
    state_dir: Path | None,
    *,
    event: str,
    status: str,
    session: object = None,
    detail: str = "",
) -> None:
    with contextlib.suppress(Exception):
        target = state_dir if state_dir is not None else default_state_dir()
        append_event(
            target,
            event=event,
            status=status,
            session=session if isinstance(session, str) else None,
            detail=detail,
        )


def _log_organizer_run_safe(
    state_dir: Path,
    *,
    status: str,
    seat: SeatProfile,
    duration_ms: int,
    session: str | None,
    reason: str,
    changed: Sequence[str] = (),
    error: str = "",
    slot_wait_ms: int = 0,
    slot: int = -1,
    max_concurrency: int = 0,
) -> None:
    record: dict[str, Any] = {
        "ts": datetime.datetime.now(datetime.UTC).isoformat(),
        "status": status,
        "runner": seat.runner,
        "model": seat.model,
        "effort": seat.effort,
        "duration_ms": max(0, duration_ms),
        "slot_wait_ms": max(0, slot_wait_ms),
        "slot": slot,
        "max_concurrency": max_concurrency,
    }
    if session is not None:
        record["session"] = session
    if reason.strip():
        record["reason"] = reason.strip()[:_MAX_EVENT_DETAIL_CHARS]
    if changed:
        record["changed"] = sorted(changed)
    if error.strip():
        record["error"] = error.strip()[:_MAX_EVENT_DETAIL_CHARS]
    with contextlib.suppress(Exception):
        _append_jsonl(state_dir, _ORGANIZER_LOG_FILENAME, record)


@dataclass(slots=True)
class _SessionState:
    injected: dict[str, dict[str, Any]] = field(default_factory=dict)
    read: dict[str, dict[str, Any]] = field(default_factory=dict)
    read_seq: int = 0
    round: int = 0
    seen_conflicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    deferred: dict[str, Any] = field(default_factory=dict)
    pending_deliveries: dict[str, dict[str, Any]] = field(default_factory=dict)
    target: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    def apply_delivery(self, rec: Mapping[str, Any]) -> list[str]:
        """Apply one reconciled/committed delivery record onto session state."""
        target_round = nonneg_int(rec.get("round", 0))
        prev_round = self.round
        self.round = max(self.round, target_round)
        newly_added: list[str] = []
        for item in rec.get("items", ()):
            if not isinstance(item, Mapping):
                continue
            item_id = item.get("id")
            if not isinstance(item_id, str) or not ITEM_ID_RE.match(item_id):
                continue
            existing_meta = self.injected.get(item_id)
            if existing_meta is None:
                newly_added.append(item_id)
            if existing_meta is None or target_round >= nonneg_int(
                existing_meta.get("round", 0)
            ):
                lh = item.get("line_hash")
                seq = (
                    nonneg_int(existing_meta.get("seq", 0))
                    if existing_meta is not None
                    else 0
                ) or _next_injected_seq(self.injected)
                self.injected[item_id] = {
                    "round": target_round,
                    "line_hash": lh if isinstance(lh, str) else "",
                    "grade": _clamp_grade(item.get("grade")),
                    "seq": seq,
                }
        seen_c = rec.get("seen_conflicts", {})
        if isinstance(seen_c, Mapping):
            for group_key, state_hash in seen_c.items():
                if not (isinstance(group_key, str) and isinstance(state_hash, str)):
                    continue
                existing_c = self.seen_conflicts.get(group_key)
                if existing_c is None or target_round >= nonneg_int(
                    existing_c.get("round", 0)
                ):
                    self.seen_conflicts[group_key] = {
                        "state_hash": state_hash,
                        "round": target_round,
                    }
        if target_round >= prev_round:
            raw_deferred = rec.get("deferred", [])
            if isinstance(raw_deferred, list) and raw_deferred:
                self.deferred = {"round": target_round, "items": list(raw_deferred)}
            else:
                self.deferred = {}
        return newly_added

    def reset_after_replay(
        self,
        replayed_items: Sequence[Any] = (),
        replayed_conflicts: Mapping[str, str] = {},
    ) -> None:
        """Reset transient session state after `PostCompact` replay."""
        self.read.clear()
        self.pending_deliveries.clear()
        self.deferred.clear()
        self.injected = {
            m.id: {
                "round": self.round,
                "line_hash": m.line_hash,
                "grade": m.grade,
                "seq": idx,
            }
            for idx, m in enumerate(replayed_items, start=1)
        }
        self.seen_conflicts = {
            k: {"state_hash": h, "round": self.round}
            for k, h in replayed_conflicts.items()
        }


def active_deferred_entries(
    deferred: Mapping[str, Any], session_round: int
) -> tuple[tuple[str, int], ...]:
    """Return `(item_id, grade)` pairs deferred for `session_round`, or empty tuple."""
    if (
        not isinstance(deferred, Mapping)
        or deferred.get("round") != session_round
        or not isinstance(deferred.get("items"), list)
    ):
        return ()
    return tuple(
        (entry["id"], _clamp_grade(entry.get("grade", 2)))
        for entry in deferred["items"]
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str)
    )


def _int_or_zero(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _clamp_grade(value: object) -> int:
    if isinstance(value, bool):
        return 2
    if isinstance(value, int):
        return max(1, min(3, value))
    if isinstance(value, float) and math.isfinite(value):
        return max(1, min(3, round(value)))
    return 2


def _parse_id_grade_list(
    raw: object, *, with_hash: bool = False
) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for it in raw:
        if (
            isinstance(it, dict)
            and isinstance(it.get("id"), str)
            and ITEM_ID_RE.match(it["id"])
        ):
            row: dict[str, Any] = {
                "id": it["id"],
                "grade": _clamp_grade(it.get("grade")),
            }
            if with_hash:
                lh = it.get("line_hash")
                row["line_hash"] = lh if isinstance(lh, str) else ""
            out.append(row)
    return out


def _ordered_seq_ids(
    table: Mapping[str, Mapping[str, Any]], seq_key: str
) -> tuple[str, ...]:
    return tuple(
        sorted(table, key=lambda iid: (nonneg_int(table[iid].get(seq_key, 0)), iid))
    )


def _next_injected_seq(injected: Mapping[str, Mapping[str, Any]]) -> int:
    return max((nonneg_int(m.get("seq", 0)) for m in injected.values()), default=0) + 1


def _load_session_state(state_path: Path) -> _SessionState:
    if state_path.is_symlink():
        raise AgentKitMemoryError(
            f"session state file cannot be a symlink: {state_path}"
        )
    state = _SessionState()
    if not state_path.exists():
        return state
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        state.warnings.append(f"reset corrupted session snapshot: {exc}")
        return state
    if not isinstance(data, dict):
        state.warnings.append("reset corrupted session snapshot: expected JSON object")
        return state

    raw_injected = data.get("injected", [])
    if isinstance(raw_injected, list):
        for idx, entry in enumerate(raw_injected, start=1):
            if (
                isinstance(entry, dict)
                and isinstance(item_id := entry.get("id"), str)
                and ITEM_ID_RE.match(item_id)
                and item_id not in state.injected
            ):
                lh = entry.get("line_hash")
                state.injected[item_id] = {
                    "round": nonneg_int(entry.get("round", 0)),
                    "line_hash": lh if isinstance(lh, str) else "",
                    "grade": _clamp_grade(entry.get("grade")),
                    "seq": nonneg_int(entry.get("seq", idx)) or idx,
                }
    else:
        state.warnings.append("ignored malformed 'injected' list in session snapshot")

    state.round = nonneg_int(data.get("round", 0))
    state.read_seq = nonneg_int(data.get("read_seq", 0))

    raw_sc = data.get("seen_conflicts")
    if isinstance(raw_sc, dict):
        for k, v in raw_sc.items():
            if not isinstance(k, str) or not k:
                continue
            if isinstance(v, dict) and isinstance(v.get("state_hash"), str):
                state.seen_conflicts[k] = {
                    "state_hash": v["state_hash"],
                    "round": nonneg_int(v.get("round", 0)),
                }

    raw_def = data.get("deferred")
    if isinstance(raw_def, dict):
        def_items = _parse_id_grade_list(raw_def.get("items"))
        if def_items:
            state.deferred = {
                "round": nonneg_int(raw_def.get("round", 0)),
                "items": def_items,
            }

    raw_pd = data.get("pending_deliveries")
    if isinstance(raw_pd, dict):
        for tok, entry in raw_pd.items():
            if not isinstance(tok, str) or not tok or not isinstance(entry, dict):
                continue
            sc_map = (
                {
                    ck: ch
                    for ck, ch in (entry.get("seen_conflicts") or {}).items()
                    if isinstance(ck, str) and ck and isinstance(ch, str) and ch
                }
                if isinstance(entry.get("seen_conflicts"), dict)
                else {}
            )
            created = entry.get("created_at")
            state.pending_deliveries[tok] = {
                "round": nonneg_int(entry.get("round", 0)),
                "items": _parse_id_grade_list(entry.get("items"), with_hash=True),
                "seen_conflicts": sc_map,
                "deferred": _parse_id_grade_list(entry.get("deferred")),
                "created_at": created if isinstance(created, str) else "",
            }

    raw_target = data.get("target")
    if isinstance(raw_target, dict):
        state.target = dict(raw_target)

    read_raw = data.get("read", {})
    if isinstance(read_raw, dict):
        for key, val in read_raw.items():
            if (
                isinstance(key, str)
                and ITEM_ID_RE.match(key)
                and isinstance(val, dict)
                and isinstance(val.get("sha256"), str)
            ):
                state.read[key] = {
                    "mtime_ns": _int_or_zero(val.get("mtime_ns", 0)),
                    "size": nonneg_int(val.get("size", 0)),
                    "sha256": val["sha256"],
                    "read_seq": nonneg_int(val.get("read_seq", 0)),
                }
    else:
        state.warnings.append("ignored malformed 'read' table in session snapshot")
    return state


def _session_path(state_dir: Path, session: str) -> Path:
    digest = hashlib.sha256(session.encode("utf-8")).hexdigest()
    return state_dir / _SESSIONS_DIRNAME / f"{digest}.json"


@contextlib.contextmanager
def _locked_session(state_dir: Path, session: str) -> Generator[_SessionState]:
    """Yield the session state under its lock and save it with dir fsync on success."""
    state_path = _session_path(state_dir, session)
    ensure_safe_dir(state_dir)
    ensure_safe_dir(state_path.parent)
    with file_lock(state_path.with_suffix(".lock")):
        state = _load_session_state(state_path)
        yield state
        payload: dict[str, Any] = {
            "session": session,
            "round": state.round,
            "read_seq": state.read_seq,
            "injected": [
                {**state.injected[item_id], "id": item_id}
                for item_id in _ordered_seq_ids(state.injected, "seq")
            ],
            "read": state.read,
        }
        if state.seen_conflicts:
            payload["seen_conflicts"] = state.seen_conflicts
        if state.deferred:
            payload["deferred"] = state.deferred
        if state.pending_deliveries:
            payload["pending_deliveries"] = state.pending_deliveries
        if state.target is not None:
            payload["target"] = state.target
        atomic_write_json(state_path, payload)


def load_session_context(session: str, *, state_dir: Path) -> SessionContext:
    """Return injected/read item IDs and session target saved for `session`, if any."""
    _validate_session_id(session)
    state = _load_session_state(_session_path(state_dir, session))
    target = parse_session_target(state.target) if state.target is not None else None
    return SessionContext(
        injected=_ordered_seq_ids(state.injected, "seq"),
        target=target,
        read=_ordered_seq_ids(state.read, "read_seq"),
    )


def _revision_to_dict(rev: RevisionMarker, *, read_seq: int = 0) -> dict[str, Any]:
    return {
        "mtime_ns": rev.mtime_ns,
        "size": rev.size,
        "sha256": rev.sha256,
        "read_seq": read_seq,
    }


def _load_entry(path: Path, pool: Pool, warnings: list[str]) -> CatalogEntry | None:
    try:
        item = load_item(path, pool=pool)
    except ValidationError as exc:
        warnings.append(f"{pool.value}/{path.name}: {exc}")
        return None
    return CatalogEntry(
        id=item.id,
        pool=pool,
        keywords=item.keywords,
        summary=item.summary,
        as_of=item.as_of,
        revision=item.revision,
    )


def _scan_pool_safe(
    directory: Path, pool: Pool
) -> tuple[dict[str, CatalogEntry], list[str]]:
    if not directory.is_dir():
        return {}, []
    valid: dict[str, CatalogEntry] = {}
    warnings: list[str] = []
    md_paths = sorted(
        (p for p in directory.iterdir() if p.suffix == ".md"),
        key=lambda p: item_sort_key(p.stem),
    )
    for path in md_paths:
        entry = _load_entry(path, pool, warnings)
        if entry is not None:
            valid[entry.id] = entry
    return valid, warnings
