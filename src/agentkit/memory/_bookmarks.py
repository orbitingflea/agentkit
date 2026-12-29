"""Per-session extraction bookmarks, snapshot capture, and review_needed log."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import time
from bisect import bisect_right
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentkit._markdown import render
from agentkit.agent import (
    SessionCursor,
    SessionStreamBatch,
    SessionTarget,
    parse_session_cursor,
    parse_session_target,
)
from agentkit.memory import AgentKitMemoryError, StoreLayout, ValidationError
from agentkit.memory._locks import (
    HEX64_RE,
    atomic_write_bytes,
    atomic_write_json,
    ensure_real_state_dir,
    file_lock,
    finite_nonneg_float,
    nonneg_int,
    read_regular_bytes,
    state_subdir,
)
from agentkit.memory._session_state import _append_jsonl, load_session_context
from agentkit.memory._yaml import utc_now_rfc3339

BOOKMARKS_DIRNAME = "bookmarks"
_PENDING_SUFFIX = ".pending"
_SWEEP_FILENAME = ".sweep"
REVIEW_NEEDED_FILENAME = "review_needed.jsonl"
_MAX_EXTRACTED_SUMMARIES = 100


def is_valid_key(key: object) -> bool:
    """Return True when `key` is a 64-char lowercase hexadecimal bookmark digest."""
    return isinstance(key, str) and bool(HEX64_RE.match(key))


def validate_key(key: str) -> str:
    """Validate and return a 64-char lowercase hexadecimal bookmark digest."""
    if not is_valid_key(key):
        raise ValidationError(f"invalid transcript key: {key!r}")
    return key


def target_key(layout: StoreLayout, target: SessionTarget) -> str:
    """Compute the single key space digest from `(layout, target.canonical_key)`."""
    raw = f"{layout.key()}\0{target.canonical_key}".encode("utf-8", "surrogateescape")
    return hashlib.sha256(raw).hexdigest()


def validate_targets(targets: Sequence[SessionTarget]) -> tuple[SessionTarget, ...]:
    """Verify live targets and deduplicate them by canonical key."""
    resolved: list[SessionTarget] = []
    seen: set[str] = set()
    for target in targets:
        if target.check() != "live":
            raise ValidationError(f"session source not readable: {target.origin}")
        if target.canonical_key not in seen:
            seen.add(target.canonical_key)
            resolved.append(target)
    return tuple(resolved)


def resolve_session_targets(
    targets: Sequence[SessionTarget],
    *,
    session: str | None,
    state_dir: Path,
    command_name: str,
) -> tuple[SessionTarget, ...]:
    """Resolve explicit CLI/API targets or fall back to the session's recorded target."""
    raw: list[SessionTarget] = list(targets)
    if not raw and session is not None:
        ctx = load_session_context(session, state_dir=state_dir)
        if ctx.target is not None and ctx.target.check() == "live":
            raw = [ctx.target]
    validated = validate_targets(raw)
    if not validated:
        raise ValidationError(render("memory/cli#transcript", command=command_name))
    return validated


@dataclass(slots=True)
class TranscriptBookmark:
    """Per-session extraction cursor, trigger state, and extracted summary history."""

    target: SessionTarget
    cursor: SessionCursor
    layout: StoreLayout = field(default_factory=StoreLayout)
    host_config: str | None = None
    session: str | None = None
    request_id: int = 0
    quiet_stamp: tuple[int, ...] = ()
    extracted_summaries: list[dict[str, str]] = field(default_factory=list)
    stop_at: float | None = None
    force_extract: bool = False
    reason: str = ""
    updated_at: float = 0.0

    @property
    def host_config_path(self) -> Path | None:
        return Path(self.host_config) if self.host_config is not None else None

    @property
    def is_pending(self) -> bool:
        """Whether a registered request still waits for a read that acknowledges it."""
        return self.request_id > 0 and (
            not self.quiet_stamp or self.stop_at is not None or self.force_extract
        )

    def is_quiet(self) -> bool:
        if self.request_id == 0:
            return self.target.check() != "missing"
        return self.target.is_quiet(self.quiet_stamp)

    def claim(self, path: Path, now: float) -> Literal["pending", "removed", "skip"]:
        """Under run ownership, arm silent writes and prune confirmed missing targets."""
        status = self.target.check()
        with file_lock(path.with_suffix(".lock")):
            if load_bookmark(path) != self:
                return "skip"
            if status == "missing":
                path.unlink()
                path.with_suffix(_PENDING_SUFFIX).unlink(missing_ok=True)
                return "removed"
            if status != "live" or self.request_id == 0:
                return "skip"
            if self.stop_at is None and not self.force_extract:
                self.stop_at = now
                self.quiet_stamp = ()
                _save_bookmark(path, self)
            else:
                _ensure_pending_marker(path.with_suffix(_PENDING_SUFFIX))
            return "pending"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target": self.target.to_dict(),
            "cursor": self.cursor.to_dict(),
            "synced": (
                str(self.layout.synced) if self.layout.synced is not None else None
            ),
            "local": str(self.layout.local) if self.layout.local is not None else None,
            "host_config": self.host_config,
            "session": self.session,
            "request_id": self.request_id,
            "quiet_stamp": list(self.quiet_stamp),
            "extracted_summaries": self.extracted_summaries,
            "force_extract": self.force_extract,
            "reason": self.reason,
        }
        if self.stop_at is not None:
            out["stop_at"] = self.stop_at
        if self.updated_at > 0:
            out["updated_at"] = self.updated_at
        return out


def bookmarks_dir(state_dir: Path) -> Path:
    return state_subdir(state_dir, BOOKMARKS_DIRNAME)


def bookmark_path(state_dir: Path, key: str) -> Path:
    """Return `<state_dir>/bookmarks/<key>.json`."""
    return bookmarks_dir(state_dir) / f"{validate_key(key)}.json"


def _opt_str(raw: object) -> str | None:
    if isinstance(raw, str) and raw.strip() and "\x00" not in raw:
        return raw
    return None


def _parse_bookmark(raw: Mapping[str, Any]) -> TranscriptBookmark | None:
    raw_target = raw.get("target")
    raw_cursor = raw.get("cursor")
    if not isinstance(raw_target, Mapping) or not isinstance(raw_cursor, Mapping):
        return None
    target = parse_session_target(raw_target)
    cursor = parse_session_cursor(raw_cursor)
    if target is None or cursor is None or cursor.kind != target.kind:
        return None

    raw_sums = raw.get("extracted_summaries", [])
    summaries: list[dict[str, str]] = []
    if isinstance(raw_sums, list):
        for item in raw_sums:
            if (
                isinstance(item, Mapping)
                and isinstance(item.get("id"), str)
                and isinstance(item.get("summary"), str)
            ):
                summaries.append({"id": item["id"], "summary": item["summary"]})
    reason = raw.get("reason")
    raw_synced = _opt_str(raw.get("synced"))
    raw_local = _opt_str(raw.get("local"))
    stamp = raw.get("quiet_stamp")
    return TranscriptBookmark(
        target=target,
        cursor=cursor,
        request_id=nonneg_int(raw.get("request_id")),
        quiet_stamp=tuple(stamp) if isinstance(stamp, list) else (),
        layout=StoreLayout(
            synced=Path(raw_synced) if raw_synced is not None else None,
            local=Path(raw_local) if raw_local is not None else None,
        ),
        host_config=_opt_str(raw.get("host_config")),
        session=_opt_str(raw.get("session")),
        extracted_summaries=summaries[-_MAX_EXTRACTED_SUMMARIES:],
        stop_at=finite_nonneg_float(raw.get("stop_at")) or None,
        force_extract=raw.get("force_extract") is True,
        reason=reason if isinstance(reason, str) else "",
        updated_at=finite_nonneg_float(raw.get("updated_at")),
    )


def load_bookmark(path: Path) -> TranscriptBookmark | None:
    if path.is_symlink():
        raise AgentKitMemoryError(f"bookmark file cannot be a symlink: {path}")
    try:
        raw = read_regular_bytes(path)
    except FileNotFoundError:
        return None
    if raw is None:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return _parse_bookmark(data) if isinstance(data, dict) else None


def _ensure_pending_marker(marker: Path) -> None:
    try:
        if stat.S_ISREG(os.lstat(marker).st_mode):
            return
    except FileNotFoundError:
        pass
    atomic_write_bytes(marker, b"")


def _save_bookmark(path: Path, bm: TranscriptBookmark) -> None:
    """Write a bookmark under its lock; every pending bookmark has a marker beside it."""
    marker = path.with_suffix(_PENDING_SUFFIX)
    if bm.is_pending:
        _ensure_pending_marker(marker)
    atomic_write_json(path, bm.to_dict())
    if not bm.is_pending:
        marker.unlink(missing_ok=True)


def _merge_summaries(
    existing: Sequence[dict[str, str]],
    added: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    out = list(existing)
    seen = {row["id"] for row in out if row.get("id")}
    for row in added:
        iid = row.get("id", "")
        summary = row.get("summary", "")
        if iid and iid not in seen:
            seen.add(iid)
            out.append({"id": iid, "summary": summary})
    return out[-_MAX_EXTRACTED_SUMMARIES:]


def record_target_trigger(
    state_dir: Path,
    layout: StoreLayout,
    target: SessionTarget,
    *,
    session: str | None = None,
    host_config: Path | None = None,
    reason: str = "",
    stop_at: float | None = None,
    force_extract: bool = False,
    now: float | None = None,
) -> str:
    """Create or update a target's bookmark trigger metadata under file lock."""
    key = target_key(layout, target)
    record_request(
        bookmark_path(state_dir, key),
        layout,
        target,
        session=session,
        host_config=host_config,
        reason=reason,
        stop_at=stop_at,
        force_extract=force_extract,
        now=now,
    )
    return key


def record_request(
    bm_file: Path,
    layout: StoreLayout,
    target: SessionTarget,
    *,
    session: str | None,
    host_config: Path | None,
    reason: str,
    force_extract: bool,
    stop_at: float | None = None,
    now: float | None = None,
) -> TranscriptBookmark:
    """Persist routing and return exactly the request this caller registered."""
    with file_lock(bm_file.with_suffix(".lock")):
        bm = load_bookmark(bm_file) or TranscriptBookmark(
            target=target, cursor=target.initial_cursor()
        )
        bm.target = target
        bm.layout = StoreLayout(
            synced=layout.synced.resolve() if layout.synced is not None else None,
            local=layout.local.resolve() if layout.local is not None else None,
        )
        if host_config is not None:
            bm.host_config = os.path.realpath(host_config.expanduser())
        if session is not None:
            bm.session = session
        if reason:
            bm.reason = reason
        if stop_at is not None:
            bm.stop_at = float(stop_at)
        bm.force_extract |= force_extract
        bm.updated_at = time.time() if now is None else float(now)
        bm.request_id += 1
        bm.quiet_stamp = ()
        _save_bookmark(bm_file, bm)
    return bm


def record_written_item(
    bm_file: Path, target: SessionTarget, *, item_id: str, summary: str
) -> None:
    """Tell the next extraction of `target` about an item, without a request for one."""
    with file_lock(bm_file.with_suffix(".lock")):
        bm = load_bookmark(bm_file) or TranscriptBookmark(
            target=target, cursor=target.initial_cursor()
        )
        bm.extracted_summaries = _merge_summaries(
            bm.extracted_summaries, [{"id": item_id, "summary": summary}]
        )
        _save_bookmark(bm_file, bm)


class TranscriptBatch:
    """One captured stream snapshot and its bookmark request under run lock."""

    def __init__(
        self, path: Path, bm: TranscriptBookmark, stream: SessionStreamBatch
    ) -> None:
        self.path = path
        self.request = bm
        self.stream = stream
        start = stream.target.initial_cursor()
        self.cursor = bm.cursor if stream.through_seq else start
        # A session that starts again from line one is a new text.
        if self.cursor == bm.cursor:
            self.summaries = list(bm.extracted_summaries)
            self._stale_ids: frozenset[str] = frozenset()
        else:
            self.summaries = []
            self._stale_ids = frozenset(
                row["id"] for row in bm.extracted_summaries if row.get("id")
            )

    def publish(
        self,
        through_line: int | None = None,
        summaries: Sequence[Mapping[str, str]] = (),
        *,
        drop_ids: Collection[str] = (),
    ) -> None:
        """Commit finalized cursor progress and acknowledge only the covered request."""
        dropped = self._stale_ids | set(drop_ids) if drop_ids else self._stale_ids
        last_seq = self.stream.events[-1].seq if self.stream.events else 0
        settled = through_line is None or through_line >= last_seq
        if settled:
            new_cursor = self.stream.end_cursor
        else:
            passed = [ev for ev in self.stream.events if ev.seq <= through_line]
            new_cursor = passed[-1].cursor_after if passed else self.cursor

        with file_lock(self.path.with_suffix(".lock")):
            on_disk = load_bookmark(self.path)
            current = on_disk if on_disk is not None else self.request
            current.cursor = new_cursor
            base = (
                on_disk.extracted_summaries if on_disk is not None else self.summaries
            )
            if dropped:
                base = [row for row in base if row.get("id") not in dropped]
            current.extracted_summaries = _merge_summaries(base, summaries)
            if settled and current.request_id == self.request.request_id:
                current.quiet_stamp = self.stream.quiet_stamp
                if not self.stream.has_pending:
                    current.stop_at = None
                    current.force_extract = False
            _save_bookmark(self.path, current)
        self._stale_ids = frozenset()
        self.summaries = list(current.extracted_summaries)


def capture_batch(
    bm_file: Path,
    bm: TranscriptBookmark,
    *,
    threshold: int = 0,
) -> TranscriptBatch | None:
    """Capture a stream snapshot when unread work meets `threshold`."""
    stream = bm.target.read(cursor=bm.cursor, min_work=threshold)
    if stream is None:
        return None
    current = load_bookmark(bm_file)
    if current is None or current.request_id != bm.request_id:
        return None
    batch = TranscriptBatch(bm_file, current, stream)
    if stream.has_unread and stream.unread_work_tokens >= threshold:
        return batch
    if not stream.has_unread:
        batch.publish()
    return None


def _next_window(bdir: Path, settled: Sequence[str], size: int) -> list[str]:
    """Advance the sweep position and return the next `size` keys, wrapping at the end."""
    position = bdir / _SWEEP_FILENAME
    try:
        last = read_regular_bytes(position) or b""
    except FileNotFoundError:
        last = b""
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise AgentKitMemoryError(
                f"sweep file cannot be a symlink: {position}"
            ) from exc
        raise
    start = bisect_right(settled, last.decode("utf-8", "replace"))
    window = [*settled[start:], *settled[:start]][:size]
    if window:
        atomic_write_bytes(position, window[-1].encode())
    return window


def iter_bookmarks(
    state_dir: Path, *, sweep: int | None = None
) -> list[tuple[str, Path, TranscriptBookmark]]:
    """Load all bookmarks, or the pending ones and the next `sweep` others, without symlinks."""
    real_state = ensure_real_state_dir(state_dir)
    bdir = real_state / BOOKMARKS_DIRNAME
    if bdir.is_symlink():
        raise AgentKitMemoryError(f"bookmarks directory cannot be a symlink: {bdir}")
    if not bdir.is_dir():
        return []
    names = [os.path.splitext(name) for name in os.listdir(bdir)]
    keys = {key for key, ext in names if ext == ".json" and is_valid_key(key)}
    if sweep is not None:
        pending = keys & {key for key, ext in names if ext == _PENDING_SUFFIX}
        keys = pending.union(_next_window(bdir, sorted(keys - pending), sweep))
    out: list[tuple[str, Path, TranscriptBookmark]] = []
    for key in sorted(keys):
        path = bdir / f"{key}.json"
        bm = load_bookmark(path)
        if bm is not None:
            out.append((key, path, bm))
    return out


def append_review_needed(
    state_dir: Path,
    *,
    session: str | None,
    file_hash8: str,
    orig_path: str,
    chunk_start_line: int,
    chunk_end_line: int,
    raw_draft: Any,
    error: str,
    chunk_text: str,
) -> None:
    """Persist a self-contained failed draft + raw chunk text to `review_needed.jsonl`."""
    record: dict[str, Any] = {
        "ts": utc_now_rfc3339(),
        "session": session,
        "file_hash8": file_hash8,
        "orig_path": orig_path,
        "chunk_start_line": chunk_start_line,
        "chunk_end_line": chunk_end_line,
        "raw_draft": raw_draft,
        "error": error,
        "chunk_text": chunk_text,
    }
    _append_jsonl(state_dir, REVIEW_NEEDED_FILENAME, record)
