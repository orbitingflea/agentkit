"""Content-addressed per-request selector progress persisted across transient retries."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit._source_hash import open_regular
from agentkit.memory._delivery import CandidatePick
from agentkit.memory._locks import (
    HEX64_RE,
    atomic_write_json,
    ensure_safe_dir,
)
from agentkit.memory._selector_format import PageSpec
from agentkit.memory._session_state import _validate_session_id
from agentkit.memory._types import AgentKitMemoryError

if TYPE_CHECKING:
    from agentkit.memory._selector_runtime import ParsedPage, SelectorRunState

_PROGRESS_DIRNAME = "selector_progress"
_PROGRESS_VERSION = 1
_PROGRESS_TTL_S = 7200.0
_MAX_FUTURE_SKEW_S = 300.0


@dataclass(frozen=True, slots=True)
class ProgressEntry:
    """Validated parsed outcome of one succeeded selector request."""

    digest: str
    root_nominations: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()
    picks: tuple[CandidatePick, ...] = ()
    ok_row: Mapping[str, Any] = field(default_factory=dict)


def spec_digest(spec: PageSpec) -> str:
    """Return a SHA-256 content digest for `spec` covering key, prompts, and allowlists."""
    payload = json.dumps(
        [
            spec.key,
            spec.system_prompt,
            spec.user_prompt,
            sorted(spec.item_ids),
            sorted(spec.channel_slugs),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()


def _progress_path(state_dir: Path, session_id: str) -> Path:
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return state_dir / _PROGRESS_DIRNAME / f"{digest}.json"


def _is_str_list(raw: object) -> bool:
    return isinstance(raw, list) and all(isinstance(v, str) for v in raw)


def _parse_entry(raw: object) -> ProgressEntry | None:
    if not isinstance(raw, dict):
        return None
    digest = raw.get("digest")
    if not isinstance(digest, str) or not HEX64_RE.match(digest):
        return None
    raw_noms = raw.get("root_nominations", [])
    raw_cands = raw.get("candidates", [])
    raw_picks = raw.get("picks", [])
    raw_ok_row = raw.get("ok_row")
    if (
        not _is_str_list(raw_noms)
        or not _is_str_list(raw_cands)
        or not isinstance(raw_picks, list)
        or not isinstance(raw_ok_row, dict)
        or raw_ok_row.get("status") != "ok"
    ):
        return None
    picks: list[CandidatePick] = []
    for pair in raw_picks:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or not isinstance(pair[1], int)
            or isinstance(pair[1], bool)
            or not (0 <= pair[1] <= 10)
        ):
            return None
        picks.append(CandidatePick(pair[0], pair[1]))
    return ProgressEntry(
        digest=digest,
        root_nominations=tuple(raw_noms),
        candidates=tuple(raw_cands),
        picks=tuple(picks),
        ok_row=dict(raw_ok_row),
    )


def _encode_entry(entry: ProgressEntry) -> dict[str, Any]:
    return {
        "digest": entry.digest,
        "root_nominations": list(entry.root_nominations),
        "candidates": list(entry.candidates),
        "picks": [[pick.id, pick.grade] for pick in entry.picks],
        "ok_row": dict(entry.ok_row),
    }


def load_progress(
    state_dir: Path,
    session_id: str,
    batch_token: str,
    *,
    now: float | None = None,
) -> dict[str, ProgressEntry]:
    """Load valid persisted selector progress for `(session_id, batch_token)`, else `{}`."""
    try:
        _validate_session_id(session_id)
        path = _progress_path(state_dir, session_id)
        if state_dir.is_symlink() or path.parent.is_symlink() or path.is_symlink():
            return {}
        with open_regular(path) as handle:
            if handle is None:
                return {}
            data = json.loads(handle.read().decode("utf-8"))
    except (AgentKitMemoryError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict) or data.get("v") != _PROGRESS_VERSION:
        clear_progress(state_dir, session_id)
        return {}
    if data.get("batch") != batch_token:
        clear_progress(state_dir, session_id)
        return {}
    saved_at = data.get("saved_at")
    current = time.time() if now is None else now
    if (
        not isinstance(saved_at, (int, float))
        or isinstance(saved_at, bool)
        or not math.isfinite(saved_at)
        or saved_at < 0
        or saved_at > current + _MAX_FUTURE_SKEW_S
        or current - saved_at > _PROGRESS_TTL_S
    ):
        clear_progress(state_dir, session_id)
        return {}
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, dict):
        return {}
    parsed: dict[str, ProgressEntry] = {}
    for key, raw_entry in raw_entries.items():
        if isinstance(key, str) and key and (entry := _parse_entry(raw_entry)):
            parsed[key] = entry
    return parsed


def save_progress(
    state_dir: Path,
    session_id: str,
    batch_token: str,
    entries: Mapping[str, ProgressEntry],
    *,
    now: float | None = None,
) -> None:
    """Atomically save best-effort selector progress for `(session_id, batch_token)`."""
    if not entries:
        return
    with contextlib.suppress(AgentKitMemoryError, OSError):
        _validate_session_id(session_id)
        ensure_safe_dir(state_dir)
        path = _progress_path(state_dir, session_id)
        payload = {
            "v": _PROGRESS_VERSION,
            "batch": batch_token,
            "saved_at": time.time() if now is None else now,
            "entries": {key: _encode_entry(entry) for key, entry in entries.items()},
        }
        atomic_write_json(path, payload)


def clear_progress(state_dir: Path, session_id: str) -> None:
    """Remove any persisted selector progress file for `session_id`."""
    with contextlib.suppress(AgentKitMemoryError, OSError):
        _validate_session_id(session_id)
        path = _progress_path(state_dir, session_id)
        if (
            not state_dir.is_symlink()
            and not path.parent.is_symlink()
            and not path.is_symlink()
        ):
            path.unlink(missing_ok=True)


def set_active_specs(run: SelectorRunState, specs: Sequence[PageSpec]) -> None:
    """Bind `specs` as the active wave on `run`, recording their content digests."""
    run.page_item_ids = {s.key: s.item_ids for s in specs}
    run.page_channel_slugs = {s.key: s.channel_slugs for s in specs}
    run.page_digests = {s.key: spec_digest(s) for s in specs}


def record_progress_pages(run: SelectorRunState, pages: Sequence[ParsedPage]) -> None:
    """Store newly parsed `ok` pages into `run.progress_entries` and mark dirty."""
    for page in pages:
        digest = run.page_digests.get(page.key)
        if digest is None:
            continue
        entry = ProgressEntry(
            digest=digest,
            root_nominations=page.root_nominations,
            candidates=page.candidates,
            picks=page.picks,
            ok_row=dict(page.ok_row),
        )
        if run.progress_entries.get(page.key) != entry:
            run.progress_entries[page.key] = entry
            run.progress_dirty = True


def persist_progress_if_dirty(
    run: SelectorRunState, state_dir: Path, session_id: str, batch_token: str
) -> None:
    """Persist `run.progress_entries` when new `ok` pages were recorded."""
    if run.progress_dirty and run.progress_entries:
        save_progress(state_dir, session_id, batch_token, run.progress_entries)
        run.progress_dirty = False


def replay_specs(run: SelectorRunState, specs: Sequence[PageSpec]) -> list[PageSpec]:
    """Apply exact `(key, digest)` hits from `run.progress_entries` and return uncached specs."""
    pending: list[PageSpec] = []
    for spec in specs:
        digest = spec_digest(spec)
        entry = run.progress_entries.get(spec.key)
        if entry is not None and entry.digest == digest:
            if entry.root_nominations:
                run.root_nominations_by_key[spec.key] = entry.root_nominations
            run.candidates.extend(entry.candidates)
            run.picks.extend(entry.picks)
            run.ok_rows.append(dict(entry.ok_row))
        else:
            pending.append(spec)
    return pending
