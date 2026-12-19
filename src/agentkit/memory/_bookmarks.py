"""Per-transcript extraction bookmarks and review_needed log."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import time
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentkit.memory import AgentKitMemoryError, StoreLayout, ValidationError
from agentkit.memory._locks import (
    HEX64_RE,
    atomic_write_json,
    ensure_real_state_dir,
    ensure_safe_dir,
    file_lock,
    nonneg_int,
    read_regular_bytes,
)
from agentkit.memory._session_state import _append_jsonl, load_session_context
from agentkit.memory._transcript_io import (
    RenderedEvent,
    TranscriptSource,
    transcript_sources,
    transcript_stamp,
    transcript_view,
)
from agentkit.memory._yaml import utc_now_rfc3339

BOOKMARKS_DIRNAME = "bookmarks"
REVIEW_NEEDED_FILENAME = "review_needed.jsonl"
_BOOKMARK_VERSION = 2
_MAX_EXTRACTED_SUMMARIES = 100


def is_valid_key(key: object) -> bool:
    """Return True when `key` is a 64-char lowercase hexadecimal bookmark digest."""
    return isinstance(key, str) and bool(HEX64_RE.match(key))


def validate_key(key: str) -> str:
    """Validate and return a 64-char lowercase hexadecimal bookmark digest."""
    if not is_valid_key(key):
        raise ValidationError(f"invalid transcript key: {key!r}")
    return key


def transcript_key(layout: StoreLayout, transcript: Path | str) -> str:
    """Compute the single key space digest from `(layout, realpath(transcript))`."""
    real_tr = os.path.realpath(os.fspath(transcript))
    raw = f"{layout.key()}\0{real_tr}".encode("utf-8", "surrogateescape")
    return hashlib.sha256(raw).hexdigest()


def validate_transcripts(transcripts: Sequence[Path]) -> tuple[Path, ...]:
    """Resolve and verify existing regular transcript files, deduplicating by realpath."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in transcripts:
        path = Path(os.path.realpath(raw.expanduser()))
        if path.is_symlink() or not path.is_file():
            raise ValidationError(f"transcript file not found: {raw}")
        if path not in seen:
            seen.add(path)
            resolved.append(path)
    return tuple(resolved)


def resolve_session_transcripts(
    transcripts: Sequence[Path],
    *,
    session: str | None,
    state_dir: Path,
    command_name: str,
) -> tuple[Path, ...]:
    """Resolve CLI/API transcripts, falling back to the session's recorded transcript."""
    raw: list[Path] = list(transcripts)
    if not raw and session is not None:
        ctx = load_session_context(session, state_dir=state_dir)
        if ctx.transcript is not None and ctx.transcript.is_file():
            raw = [ctx.transcript]
    validated = validate_transcripts(raw)
    if not validated:
        raise ValidationError(
            f"{command_name} requires `--transcript <path>` or a `--session` with a recorded transcript"
        )
    return validated


@dataclass(slots=True)
class TranscriptBookmark:
    """Per-transcript whole-line extraction cursor, trigger anchor, and summary history."""

    path: str
    layout: StoreLayout = field(default_factory=StoreLayout)
    host_config: str | None = None
    session: str | None = None
    request_id: int = 0
    quiet_stamp: tuple[int, ...] = ()
    extracted_through_byte: int = 0
    prefix_sha256: str = ""
    extracted_summaries: list[dict[str, str]] = field(default_factory=list)
    stop_at: float | None = None
    force_extract: bool = False
    reason: str = ""
    updated_at: float = 0.0

    @property
    def host_config_path(self) -> Path | None:
        return Path(self.host_config) if self.host_config is not None else None

    def is_quiet(self) -> bool:
        if not self.quiet_stamp:
            return False
        try:
            return self.quiet_stamp == transcript_stamp(os.lstat(self.path))
        except OSError:
            return False

    def claim(self, path: Path, now: float) -> Literal["pending", "removed", "skip"]:
        """Under run ownership, discover silent writes and prune confirmed removals."""
        with file_lock(path.with_suffix(".lock")):
            if load_bookmark(path) != self:
                return "skip"
            try:
                st = os.lstat(self.path)
            except FileNotFoundError:
                path.unlink()
                return "removed"
            except OSError:
                return "skip"
            if not stat.S_ISREG(st.st_mode):
                return "skip"
            if self.stop_at is None and not self.force_extract:
                self.stop_at = now
                self.quiet_stamp = ()
                atomic_write_json(path, self.to_dict())
            return "pending"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["v"] = _BOOKMARK_VERSION
        for pool, root in out.pop("layout").items():
            out[pool] = str(root) if root is not None else None
        if self.stop_at is None:
            del out["stop_at"]
        if self.updated_at <= 0:
            del out["updated_at"]
        return out


def bookmarks_dir(state_dir: Path) -> Path:
    real_state = ensure_real_state_dir(state_dir)
    bdir = real_state / BOOKMARKS_DIRNAME
    ensure_safe_dir(bdir)
    return bdir


def bookmark_path(state_dir: Path, key: str) -> Path:
    """Return `<state_dir>/bookmarks/<key>.json`."""
    return bookmarks_dir(state_dir) / f"{validate_key(key)}.json"


def _finite_pos_float(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) and val > 0.0 else None


def _opt_str(raw: object) -> str | None:
    if isinstance(raw, str) and raw.strip() and "\x00" not in raw:
        return raw
    return None


def _parse_bookmark(raw: Mapping[str, Any]) -> TranscriptBookmark | None:
    path = _opt_str(raw.get("path"))
    if path is None:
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
        path=path,
        request_id=nonneg_int(raw.get("request_id")),
        quiet_stamp=tuple(stamp) if isinstance(stamp, list) else (),
        extracted_through_byte=nonneg_int(raw.get("extracted_through_byte")),
        prefix_sha256=_opt_str(raw.get("prefix_sha256")) or "",
        layout=StoreLayout(
            synced=Path(raw_synced) if raw_synced is not None else None,
            local=Path(raw_local) if raw_local is not None else None,
        ),
        host_config=_opt_str(raw.get("host_config")),
        session=_opt_str(raw.get("session")),
        extracted_summaries=summaries[-_MAX_EXTRACTED_SUMMARIES:],
        stop_at=_finite_pos_float(raw.get("stop_at")),
        force_extract=raw.get("force_extract") is True,
        reason=reason if isinstance(reason, str) else "",
        updated_at=_finite_pos_float(raw.get("updated_at")) or 0.0,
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


def record_transcript_trigger(
    state_dir: Path,
    layout: StoreLayout,
    transcript: Path,
    *,
    session: str | None = None,
    host_config: Path | None = None,
    reason: str = "",
    stop_at: float | None = None,
    force_extract: bool = False,
    now: float | None = None,
) -> str:
    """Create or update a transcript's bookmark trigger metadata under file lock."""
    real_tr = os.path.realpath(transcript)
    key = transcript_key(layout, real_tr)
    record_request(
        bookmark_path(state_dir, key),
        layout,
        real_tr,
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
    real_tr: str,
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
        bm = load_bookmark(bm_file) or TranscriptBookmark(path=real_tr)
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
        atomic_write_json(bm_file, bm.to_dict())
    return bm


class TranscriptBatch:
    """One immutable input and its request, held under the transcript run lock."""

    events: tuple[RenderedEvent, ...]

    def __init__(self, path: Path, bm: TranscriptBookmark, source: TranscriptSource):
        self.path = path
        self.request = bm
        self.source = source
        self.offset = bm.extracted_through_byte
        raw = source.raw_bytes
        self.digest = hashlib.sha256(memoryview(raw)[: self.offset])
        self.line = raw.count(b"\n", 0, self.offset)
        if self.offset and self.digest.hexdigest() != bm.prefix_sha256:
            self.line = self.offset = 0
            self.digest = hashlib.sha256()
        self.summaries = bm.extracted_summaries if self.offset else []

    def _advance(self, line: int) -> None:
        raw = self.source.raw_bytes
        start = self.offset
        if line == len(self.source.raw_lines):
            self.offset = len(raw)
        else:
            for _ in range(self.line, line):
                self.offset = raw.index(b"\n", self.offset) + 1
        self.digest.update(memoryview(raw)[start : self.offset])
        self.line = line

    def publish(
        self,
        through_line: int | None = None,
        summaries: Sequence[Mapping[str, str]] = (),
    ) -> None:
        """Commit the processed prefix and acknowledge only the request it covers."""
        if through_line is not None:
            self._advance(through_line)
            self.summaries = _merge_summaries(self.summaries, summaries)
        with file_lock(self.path.with_suffix(".lock")):
            current = load_bookmark(self.path) or self.request
            if through_line is not None:
                current.extracted_through_byte = self.offset
                current.prefix_sha256 = self.digest.hexdigest()
                current.extracted_summaries = self.summaries
            settled = through_line is None or through_line == len(self.source.raw_lines)
            if settled and current.request_id == self.request.request_id:
                current.quiet_stamp = self.source.stamp
                if self.source.complete:
                    current.stop_at = None
                    current.force_extract = False
            atomic_write_json(self.path, current.to_dict())


def capture_batch(
    bm_file: Path, bm: TranscriptBookmark, *, threshold: int = 0
) -> TranscriptBatch | None:
    start = bm.extracted_through_byte if threshold > 1 else 0
    with closing(transcript_sources(Path(bm.path), start)) as inputs:
        for source in inputs:
            if not source.start:
                break
            _, work = transcript_view(source, 0)
            if 0 < work < threshold:
                return None
        else:
            return None
    current = load_bookmark(bm_file)
    if current is None or current.request_id != bm.request_id:
        return None
    batch = TranscriptBatch(bm_file, bm, source)
    batch.events, work = transcript_view(source, batch.line)
    if work >= threshold:
        return batch
    if not work:
        batch.publish()
    return None


def iter_bookmarks(state_dir: Path) -> list[tuple[str, Path, TranscriptBookmark]]:
    """Scan `<state_dir>/bookmarks/*.json` in one pass, rejecting symlinks."""
    real_state = ensure_real_state_dir(state_dir)
    bdir = real_state / BOOKMARKS_DIRNAME
    if bdir.is_symlink():
        raise AgentKitMemoryError(f"bookmarks directory cannot be a symlink: {bdir}")
    if not bdir.is_dir():
        return []
    out: list[tuple[str, Path, TranscriptBookmark]] = []
    with os.scandir(bdir) as it:
        for entry in it:
            name = entry.name
            if name.startswith(".") or not name.endswith(".json"):
                continue
            key = name[:-5]
            if not is_valid_key(key):
                continue
            path = Path(entry.path)
            if path.is_symlink():
                raise AgentKitMemoryError(f"bookmark file cannot be a symlink: {path}")
            bm = load_bookmark(path)
            if bm is not None:
                out.append((key, path, bm))
    out.sort(key=lambda item: item[0])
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
