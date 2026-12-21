"""Incremental upload of local native session files."""

from __future__ import annotations

import json
import stat
from collections.abc import Sequence
from pathlib import Path

from agentkit.agent import (
    SessionViewError,
    iter_native_transcripts,
    open_transcript_file,
)
from agentkit.store._client import StoreClient
from agentkit.store._private_files import private_file_lock, write_private_json
from agentkit.store._tokens import load_client_config
from agentkit.store._transcript import JSONL_TRANSCRIPT_CONTENT_TYPE
from agentkit.store._types import StoreError, StoreHttpError


def _load_state(path: Path) -> dict[str, list[int]]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        raise StoreError(f"invalid sync state {path}: {exc}") from exc
    if not isinstance(state, dict) or not all(
        isinstance(stamp, list)
        and len(stamp) == 2
        and all(type(n) is int for n in stamp)
        for stamp in state.values()
    ):
        raise StoreError(f"invalid sync state {path}")
    return state


def _latest_files(
    roots: Sequence[Path],
) -> tuple[dict[str, tuple[int, int, Path]], list[str]]:
    errors: list[str] = []
    candidates: dict[str, tuple[int, int, Path]] = {}
    for provider, session_id, path in iter_native_transcripts(roots):
        try:
            info = path.stat(follow_symlinks=False)
        except OSError as exc:
            errors.append(str(exc))
            continue
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            continue
        alias = f"{provider}:{session_id}"
        candidate = (info.st_mtime_ns, info.st_size, path)
        if alias not in candidates or candidate > candidates[alias]:
            candidates[alias] = candidate

    return candidates, errors


def sync_native(config: Path, roots: Sequence[Path]) -> dict[str, int]:
    """Publish changed native sessions, keeping the newest local copy per ID."""
    state_path = config.with_name(f"{config.name}.native.json")
    with private_file_lock(state_path):
        cfg = load_client_config(config)
        client = StoreClient(cfg.url, cfg.token)
        previous = _load_state(state_path)
        candidates, errors = _latest_files(roots)
        updated = previous.copy()
        uploaded = unchanged = protected = 0
        for alias, (mtime, size, path) in candidates.items():
            key = f"{cfg.url} {alias}"
            stamp = [mtime, size]
            if previous.get(key, []) >= stamp:
                unchanged += 1
                continue
            try:
                with open_transcript_file(path) as (handle, _):
                    client.upsert_file_by_aliases(
                        [alias],
                        handle,
                        content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
                        if_content_type=JSONL_TRANSCRIPT_CONTENT_TYPE,
                    )
            except (SessionViewError, StoreError) as exc:
                status = exc.status if isinstance(exc, StoreHttpError) else None
                if status == 401:
                    raise
                if status == 412:
                    protected += 1
                else:
                    errors.append(f"{alias}: {exc}")
                    continue
            else:
                uploaded += 1
            updated[key] = stamp
        if updated != previous:
            write_private_json(state_path, updated)
        if errors:
            raise StoreError(f"{len(errors)} uploads failed, first: {errors[0]}")
        return {"uploaded": uploaded, "unchanged": unchanged, "protected": protected}
