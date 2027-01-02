"""Session state storage, locking, atomic JSON/JSONL I/O, and telemetry events."""

from __future__ import annotations

import contextlib
import datetime
import errno
import hashlib
import json
import os
import shlex
import stat
from collections.abc import Collection, Generator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentkit._slots import last_line_end, open_private_file
from agentkit._source_hash import open_regular
from agentkit.memory._locks import (
    atomic_write_bytes,
    encode_json,
    ensure_safe_dir,
    file_lock,
    nonneg_int,
)
from agentkit.memory._types import (
    ITEM_ID_RE,
    AgentKitMemoryError,
    CatalogEntry,
    Pool,
    SeatProfile,
    SessionContext,
    ValidationError,
)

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


def _append_jsonl(state_dir: Path, filename: str, record: Mapping[str, Any]) -> None:
    ensure_safe_dir(state_dir)
    log_path = state_dir / filename
    lock_path = state_dir / f".{filename}.lock"
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8", "replace")
    with file_lock(lock_path):
        if log_path.is_symlink():
            raise AgentKitMemoryError(f"log file cannot be a symlink: {log_path}")
        fd = open_private_file(log_path)
        try:
            clean_end = last_line_end(fd)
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


@dataclass(frozen=True, slots=True)
class PendingPost:
    """One planned inbox message that has no confirmed receipt yet."""

    key: str
    text: str
    items: list[dict[str, Any]]
    seen_conflicts: dict[str, str]


@dataclass(slots=True)
class SessionDelivery:
    """The plan of the latest selector batch and all unsent posts; it is complete without posts."""

    batch: str
    round: int
    log: dict[str, Any]
    posts: list[PendingPost]


_MAX_REQUEST_CHARS = 1500
_MAX_ACTIVITY_CHARS = 6000


@dataclass(frozen=True, slots=True)
class SessionTask:
    """What the user asked a session for and what it did last, as its selector runs saw it."""

    first_request: str = ""
    latest_request: str = ""
    activity: str = ""

    def extended(self, requests: Sequence[str], activity: str) -> SessionTask:
        """Return the task after one more batch of the session."""
        asked = [text[:_MAX_REQUEST_CHARS] for text in requests]
        return SessionTask(
            first_request=self.first_request or next(iter(asked), ""),
            latest_request=asked[-1] if asked else self.latest_request,
            activity="\n".join(filter(None, (self.activity, activity)))[
                -_MAX_ACTIVITY_CHARS:
            ],
        )


@dataclass(slots=True)
class _SessionState:
    injected: dict[str, dict[str, Any]] = field(default_factory=dict)
    earlier: list[str] = field(default_factory=list)
    read: dict[str, dict[str, Any]] = field(default_factory=dict)
    read_seq: int = 0
    round: int = 0
    seen_conflicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    delivery: SessionDelivery | None = None
    target: dict[str, Any] | None = None
    task: SessionTask = SessionTask()
    warnings: list[str] = field(default_factory=list)

    def delivered(self) -> tuple[str, ...]:
        """Return all items ever shown to or read by the session, the latest one last."""
        return _dedup_latest(
            (
                *self.earlier,
                *_ordered_seq_ids(self.injected, "seq"),
                *_ordered_seq_ids(self.read, "read_seq"),
            )
        )

    def drop_items(self, item_ids: Collection[str]) -> None:
        """Remove `item_ids` from `read` and `injected` while keeping them in history."""
        dropped = {iid for iid in item_ids if iid in self.read or iid in self.injected}
        if not dropped:
            return
        retained = [iid for iid in self.delivered() if iid in dropped]
        self.earlier = list(_dedup_latest((*self.earlier, *retained)))
        for item_id in dropped:
            self.read.pop(item_id, None)
            self.injected.pop(item_id, None)

    def apply_post(self, post: PendingPost, target_round: int) -> None:
        """Mark the items and conflict groups of one confirmed post as injected."""
        for item in post.items:
            item_id = item["id"]
            known = self.injected.get(item_id)
            self.injected[item_id] = {
                "round": target_round,
                "line_hash": item["line_hash"],
                "seq": known["seq"] if known else _next_injected_seq(self.injected),
            }
        for group_key, state_hash in post.seen_conflicts.items():
            self.seen_conflicts[group_key] = {
                "state_hash": state_hash,
                "round": target_round,
            }

    def reset_after_replay(
        self,
        replayed_items: Sequence[Any] = (),
        replayed_conflicts: Mapping[str, str] = {},
    ) -> None:
        """Keep only the replayed items as injected, and start a new read table."""
        self.earlier = list(self.delivered())
        self.read.clear()
        self.injected = {
            m.id: {
                "round": self.round,
                "line_hash": m.line_hash,
                "seq": idx,
            }
            for idx, m in enumerate(replayed_items, start=1)
        }
        self.seen_conflicts = {
            k: {"state_hash": h, "round": self.round}
            for k, h in replayed_conflicts.items()
        }


def _parse_delivery(raw: Any) -> SessionDelivery | None:
    try:
        return SessionDelivery(
            batch=raw["batch"],
            round=raw["round"],
            log=raw["log"],
            posts=[PendingPost(**post) for post in raw["posts"]],
        )
    except (KeyError, TypeError):
        return None


def _dedup_latest(ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(reversed(dict.fromkeys(reversed(ids))))


def _ordered_seq_ids(
    table: Mapping[str, Mapping[str, Any]], seq_key: str
) -> tuple[str, ...]:
    return tuple(
        sorted(table, key=lambda iid: (nonneg_int(table[iid].get(seq_key, 0)), iid))
    )


def _next_injected_seq(injected: Mapping[str, Mapping[str, Any]]) -> int:
    return max((nonneg_int(m.get("seq", 0)) for m in injected.values()), default=0) + 1


def _load_session_snapshot(state_path: Path) -> tuple[_SessionState, bytes | None]:
    state = _SessionState()
    try:
        with open_regular(state_path) as handle:
            if handle is None:
                state.warnings.append(
                    f"reset corrupted session snapshot: not a regular file: {state_path}"
                )
                return state, None
            file_mode = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
            raw_bytes = handle.read()
        data = json.loads(raw_bytes.decode("utf-8"))
    except FileNotFoundError:
        return state, None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        if (
            isinstance(exc, OSError)
            and exc.errno == errno.ELOOP
            and state_path.is_symlink()
        ):
            raise AgentKitMemoryError(
                f"session state file cannot be a symlink: {state_path}"
            ) from exc
        state.warnings.append(f"reset corrupted session snapshot: {exc}")
        return state, None
    if not isinstance(data, dict):
        state.warnings.append("reset corrupted session snapshot: expected JSON object")
        return state, None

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
                    "seq": nonneg_int(entry.get("seq", idx)) or idx,
                }
    else:
        state.warnings.append("ignored malformed 'injected' list in session snapshot")

    earlier = data.get("earlier")
    if isinstance(earlier, list):
        state.earlier = [
            iid for iid in earlier if isinstance(iid, str) and ITEM_ID_RE.match(iid)
        ]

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

    state.delivery = _parse_delivery(data.get("delivery"))

    raw_target = data.get("target")
    if isinstance(raw_target, dict):
        state.target = dict(raw_target)

    with contextlib.suppress(TypeError):
        state.task = SessionTask(**data.get("task", {}))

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
                    "sha256": val["sha256"],
                    "read_seq": nonneg_int(val.get("read_seq", 0)),
                }
    else:
        state.warnings.append("ignored malformed 'read' table in session snapshot")
    can_skip = not state.warnings and file_mode == 0o600
    return state, raw_bytes if can_skip else None


def _load_session_state(state_path: Path) -> _SessionState:
    return _load_session_snapshot(state_path)[0]


def _session_path(state_dir: Path, session: str) -> Path:
    digest = hashlib.sha256(session.encode("utf-8")).hexdigest()
    return state_dir / _SESSIONS_DIRNAME / f"{digest}.json"


@contextlib.contextmanager
def _locked_session(state_dir: Path, session: str) -> Generator[_SessionState]:
    """Yield the session state under its lock and save it with dir fsync on change."""
    state_path = _session_path(state_dir, session)
    ensure_safe_dir(state_dir)
    ensure_safe_dir(state_path.parent)
    with file_lock(state_path.with_suffix(".lock")):
        state, loaded_bytes = _load_session_snapshot(state_path)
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
        if state.earlier:
            payload["earlier"] = state.earlier
        if state.seen_conflicts:
            payload["seen_conflicts"] = state.seen_conflicts
        if state.delivery is not None:
            payload["delivery"] = asdict(state.delivery)
        if state.target is not None:
            payload["target"] = state.target
        if state.task != SessionTask():
            payload["task"] = asdict(state.task)
        encoded = encode_json(payload)
        if encoded != loaded_bytes:
            atomic_write_bytes(state_path, encoded)


def load_session_context(session: str, *, state_dir: Path) -> SessionContext:
    """Return injected/read item IDs and session target saved for `session`, if any."""
    _validate_session_id(session)
    state = _load_session_state(_session_path(state_dir, session))
    if state.target is not None:
        from agentkit.agent import parse_session_target

        target = parse_session_target(state.target)
    else:
        target = None
    return SessionContext(
        injected=_ordered_seq_ids(state.injected, "seq"),
        target=target,
        read=_ordered_seq_ids(state.read, "read_seq"),
        delivered=state.delivered(),
    )


def _load_entry(path: Path, pool: Pool, warnings: list[str]) -> CatalogEntry | None:
    from agentkit.memory._store import load_item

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
    from agentkit.memory._ids import item_sort_key
    from agentkit.memory._store import load_item

    with os.scandir(directory) as entries:
        md_entries = [
            (entry.name[:-3], entry.name, entry.path)
            for entry in entries
            if entry.name.endswith(".md") and entry.name != ".md"
        ]
    md_entries.sort(key=lambda triple: item_sort_key(triple[0]))

    valid: dict[str, CatalogEntry] = {}
    warnings: list[str] = []
    for stem, name, raw_path in md_entries:
        try:
            item = load_item(Path(raw_path), pool=pool, expected_id=stem)
        except ValidationError as exc:
            warnings.append(f"{pool.value}/{name}: {exc}")
            continue
        valid[item.id] = CatalogEntry(
            id=item.id,
            pool=pool,
            keywords=item.keywords,
            summary=item.summary,
            as_of=item.as_of,
            revision=item.revision,
        )
    return valid, warnings
