"""The shared pool on a machine that does not own it: waiting cards and a read-only copy."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit.agent import AgentKitAgentError, SessionTarget, parse_session_target
from agentkit.memory import AgentKitMemoryError, HostPaths, Pool, ValidationError
from agentkit.memory._bookmarks import append_review_needed
from agentkit.memory._config import resolve_synced_url
from agentkit.memory._ids import mint_item_id
from agentkit.memory._journal import (
    _safe_pool_target,
    build_journal_op,
    commit_and_apply_journal_locked,
    is_pool_copy,
    mark_pool_copy,
    read_locked_pools,
    write_locked_pool,
)
from agentkit.memory._lint import snapshot_pool_v3_files
from agentkit.memory._locks import (
    atomic_write_json,
    ensure_real_state_dir,
    file_lock,
    sha256_file_if_exists,
)
from agentkit.memory._publish import _validate_rel_v3_path
from agentkit.memory._store import format_item
from agentkit.memory._types import (
    CHANNELS_DIRNAME,
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    STORE_TOML_FILENAME,
    V3_DIRNAME,
)
from agentkit.memory._yaml import utc_now_rfc3339

_OUTBOX_DIRNAME = "outbox"
_SNAPSHOT_INDEX_PATHS: frozenset[str] = frozenset(
    f"{V3_DIRNAME}/{name}"
    for name in (STORE_TOML_FILENAME, CONFLICTS_FILENAME, REDIRECTS_FILENAME)
)
_SNAPSHOT_SUBDIRS: frozenset[str] = frozenset({ITEMS_DIRNAME, CHANNELS_DIRNAME})

if TYPE_CHECKING:
    from agentkit._store_access import StoreClient


def upload_session(target: SessionTarget) -> None:
    from agentkit._store_access._sessions import upload_session as _upload

    _upload(target)


@dataclass(frozen=True, slots=True)
class PoolSnapshot:
    """The files of the shared pool at one moment."""

    files: Mapping[str, bytes]
    _digests_cache: dict[str, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @classmethod
    def read_locked(cls, root: Path) -> PoolSnapshot:
        """Read the pool while the caller holds its lock, failing on fs hazards."""
        files, issues = snapshot_pool_v3_files(root, Pool.SYNCED)
        if issues:
            raise AgentKitMemoryError(f"{issues[0].file}: {issues[0].message}")
        return cls(files)

    def _cached_digests(self) -> dict[str, str]:
        cached = self._digests_cache
        if cached is None:
            cached = {rel: sha256(raw).hexdigest() for rel, raw in self.files.items()}
            object.__setattr__(self, "_digests_cache", cached)
        return cached

    @property
    def digests(self) -> dict[str, str]:
        return dict(self._cached_digests())

    @property
    def version(self) -> str:
        return sha256(
            json.dumps(self._cached_digests(), sort_keys=True).encode()
        ).hexdigest()


@dataclass(slots=True)
class PoolSync:
    """What happened to waiting cards and to the copy."""

    warnings: list[str] = field(default_factory=list)
    refused_ids: set[str] = field(default_factory=set)


def queue_card(
    state_dir: Path,
    *,
    host_tag: str,
    keywords: str,
    summary: str,
    sources: Sequence[str],
    body: str,
    as_of: str,
    revises: Sequence[str],
    target: SessionTarget,
    session: str | None,
) -> str:
    """Keep a valid shared card on disk until the owner has it, and return its new ID."""
    item_id = mint_item_id(Pool.SYNCED, host_tag=host_tag, state_dir=state_dir)
    recorded_at = utc_now_rfc3339()
    format_item(
        item_id, keywords, summary, sources, body, as_of=as_of, recorded_at=recorded_at
    )
    card = {
        "item_id": item_id,
        "keywords": keywords,
        "summary": summary,
        "sources": list(sources),
        "body": body,
        "as_of": as_of,
        "recorded_at": recorded_at,
        "revises": list(revises),
    }
    atomic_write_json(
        ensure_real_state_dir(state_dir) / _OUTBOX_DIRNAME / f"{item_id}.json",
        {"card": card, "target": target.to_dict(), "session": session},
    )
    return item_id


def _send_card(
    client: StoreClient, entry: Mapping[str, Any], uploaded: set[str]
) -> None:
    from agentkit._store_access import StoreValidationError

    target = parse_session_target(entry["target"])
    if target is None:
        raise StoreValidationError("the session of this card is not readable")
    if target.canonical_key not in uploaded:
        upload_session(target)
        uploaded.add(target.canonical_key)
    client.request_json("POST", "/v1/pool/items", entry["card"])


def _is_refused(exc: Exception) -> bool:
    from agentkit._store_access import StoreHttpError, StoreValidationError

    if isinstance(exc, StoreHttpError):
        return exc.status in {400, 413, 422}
    return isinstance(exc, StoreValidationError)


def _load_outbox_entry(path: Path) -> Mapping[str, Any]:
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, Mapping):
        raise TypeError("outbox entry must be a JSON object")
    missing = [key for key in ("card", "session", "target") if key not in raw]
    if missing:
        raise ValueError(f"outbox entry missing required key(s): {', '.join(missing)}")
    if raw["session"] is not None and not isinstance(raw["session"], str):
        raise TypeError("outbox entry 'session' must be a string or null")
    if not isinstance(raw["card"], Mapping):
        raise TypeError("outbox entry 'card' must be a JSON object")
    return raw


def _send_waiting_cards(client: StoreClient, state_dir: Path, result: PoolSync) -> bool:
    from agentkit._store_access import StoreError

    has_sent = False
    uploaded: set[str] = set()
    for path in sorted((state_dir / _OUTBOX_DIRNAME).glob("*.json")):
        entry: Mapping[str, Any] = {}
        try:
            entry = _load_outbox_entry(path)
            _send_card(client, entry, uploaded)
            has_sent = True
        except (AgentKitAgentError, OSError, StoreError, TypeError, ValueError) as exc:
            if not _is_refused(exc):
                result.warnings.append(f"shared card {path.stem} is waiting: {exc}")
                continue
            result.warnings.append(f"shared card {path.stem} was refused: {exc}")
            result.refused_ids.add(path.stem)
            append_review_needed(
                state_dir,
                session=entry["session"],
                file_hash8="",
                orig_path=json.dumps(entry["target"]),
                chunk_start_line=0,
                chunk_end_line=0,
                raw_draft=entry["card"],
                error=str(exc),
                chunk_text="",
            )
        path.unlink()
    return has_sent


def _is_pool_snapshot_path(rel: str) -> bool:
    if rel in _SNAPSHOT_INDEX_PATHS:
        return True
    parts = rel.split("/")
    return (
        len(parts) == 3
        and parts[0] == V3_DIRNAME
        and parts[1] in _SNAPSHOT_SUBDIRS
        and parts[2] not in {"", ".", ".."}
    )


def _validated_copy_target(root: Path, rel: str) -> tuple[str, Path]:
    clean_rel = _validate_rel_v3_path(rel)
    if clean_rel != rel:
        raise ValidationError(
            f"publish op path must be a normalized relative path inside v3/: {rel!r}"
        )
    if not _is_pool_snapshot_path(clean_rel):
        raise ValidationError(
            f"publish op path is not a pool snapshot file inside v3/: {rel!r}"
        )
    if root.is_symlink():
        raise AgentKitMemoryError(f"directory cannot be a symlink: {root}")
    target = _safe_pool_target(root, clean_rel)
    parent = target.parent
    while parent != root:
        if parent.is_symlink():
            raise AgentKitMemoryError(f"directory cannot be a symlink: {parent}")
        parent = parent.parent
    return clean_rel, target


def _update_copy(client: StoreClient, root: Path, state_dir: Path) -> None:
    mark_pool_copy(root)
    version = client.request_json("GET", "/v1/pool")["version"]
    with read_locked_pools(state_dir, synced=True):
        copy = PoolSnapshot.read_locked(root)
    if copy.version == version:
        return
    changes = client.request_json("POST", "/v1/pool/changes", copy.digests)
    if not changes:
        return
    with write_locked_pool(state_dir, Pool.SYNCED):
        ops = []
        for rel, text in sorted(changes.items()):
            clean_rel, target = _validated_copy_target(root, rel)
            ops.append(
                build_journal_op(
                    clean_rel,
                    old_sha256=sha256_file_if_exists(target),
                    content=text.encode("utf-8") if text is not None else None,
                )
            )
        commit_and_apply_journal_locked(
            state_dir=state_dir,
            pool=Pool.SYNCED,
            pool_root=root,
            ops=ops,
            from_owner=True,
        )


def check_copy_has_owner(root: Path, paths: HostPaths) -> None:
    """Raise if `root` is a copy of the shared pool and `paths` names no owner for it."""
    url = resolve_synced_url(root, paths.layout.synced, paths.synced_url)
    if is_pool_copy(root) and url is None:
        raise ValidationError(
            f"{root} is a read-only copy without paths.synced_url configured"
        )


def sync_shared_pool(paths: HostPaths, state_dir: Path) -> PoolSync:
    """Update the local copy of the shared pool and send waiting cards to its owner."""
    root = paths.layout.synced
    if root is None:
        return PoolSync()
    if paths.synced_url is None:
        if is_pool_copy(root):
            return PoolSync(
                warnings=[
                    f"shared pool not updated: {root} is a read-only copy without paths.synced_url configured"
                ]
            )
        return PoolSync()
    real_state = ensure_real_state_dir(state_dir)
    result = PoolSync()
    from agentkit._store_access import StoreClient, StoreError, resolve_client_config

    try:
        with file_lock(real_state / "locks" / "shared-pool.lock"):
            client = StoreClient(paths.synced_url, resolve_client_config().token)
            _update_copy(client, root, real_state)
            if _send_waiting_cards(client, real_state, result):
                _update_copy(client, root, real_state)
    except (AgentKitMemoryError, OSError, StoreError) as exc:
        result.warnings.append(f"shared pool not updated: {exc}")
    return result
