"""The shared pool on a machine that does not own it: waiting cards and a read-only copy."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from agentkit._store_access import (
    StoreClient,
    StoreError,
    StoreHttpError,
    StoreValidationError,
    resolve_client_config,
    upload_session,
)
from agentkit.agent import AgentKitAgentError, SessionTarget, parse_session_target
from agentkit.memory import AgentKitMemoryError, HostPaths, Pool, ValidationError
from agentkit.memory._bookmarks import append_review_needed
from agentkit.memory._ids import mint_item_id
from agentkit.memory._journal import (
    build_journal_op,
    commit_and_apply_journal_locked,
    mark_pool_copy,
    read_locked_pools,
    write_locked_pool,
)
from agentkit.memory._lint import snapshot_pool_v3_files
from agentkit.memory._locks import (
    atomic_write_json,
    ensure_real_state_dir,
    file_lock,
)
from agentkit.memory._pool_core import decide_access, decide_copy_update
from agentkit.memory._publish import _validate_rel_v3_path
from agentkit.memory._store import format_item
from agentkit.memory._yaml import utc_now_rfc3339

_OUTBOX_DIRNAME = "outbox"


@dataclass(frozen=True, slots=True)
class PoolSnapshot:
    """The files of the shared pool at one moment."""

    files: Mapping[str, bytes]

    @classmethod
    def read_locked(cls, root: Path) -> PoolSnapshot:
        """Read the pool while the caller holds its lock, failing on fs hazards."""
        files, issues = snapshot_pool_v3_files(root, Pool.SYNCED)
        if issues:
            raise AgentKitMemoryError(f"{issues[0].file}: {issues[0].message}")
        return cls(files)

    @property
    def digests(self) -> dict[str, str]:
        return {rel: sha256(raw).hexdigest() for rel, raw in self.files.items()}

    @property
    def version(self) -> str:
        return sha256(json.dumps(self.digests, sort_keys=True).encode()).hexdigest()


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
    target = parse_session_target(entry["target"])
    if target is None:
        raise StoreValidationError("the session of this card is not readable")
    if target.canonical_key not in uploaded:
        upload_session(target)
        uploaded.add(target.canonical_key)
    client.request_json("POST", "/v1/pool/items", entry["card"])


def _is_refused(exc: Exception) -> bool:
    if isinstance(exc, StoreHttpError):
        return exc.status in {400, 413, 422}
    return isinstance(exc, StoreValidationError)


def _send_waiting_cards(client: StoreClient, state_dir: Path, result: PoolSync) -> bool:
    has_sent = False
    uploaded: set[str] = set()
    for path in sorted((state_dir / _OUTBOX_DIRNAME).glob("*.json")):
        entry = json.loads(path.read_bytes())
        try:
            _send_card(client, entry, uploaded)
            has_sent = True
        except (AgentKitAgentError, OSError, StoreError) as exc:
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


def _update_copy(
    client: StoreClient, root: Path, state_dir: Path, *, has_url: bool = True
) -> None:
    access = decide_access(root, has_url=has_url, action="apply_owner_update")
    if access == "deny_already_owned":
        raise ValidationError(
            f"{root} already holds a pool of its own; "
            "use a new directory for the copy of the shared pool"
        )
    if access == "deny_copy_without_url":
        raise ValidationError(
            f"{root} is a read-only copy without paths.synced_url configured"
        )
    if access != "allow_owner_update":
        raise AgentKitMemoryError(f"unexpected access decision: {access}")
    mark_pool_copy(root)
    version = client.request_json("GET", "/v1/pool")["version"]
    with read_locked_pools(state_dir, synced=True):
        copy = PoolSnapshot.read_locked(root)
    if copy.version == version:
        return
    changes = client.request_json("POST", "/v1/pool/changes", copy.digests)
    with write_locked_pool(state_dir, Pool.SYNCED):
        files, fs_issues = snapshot_pool_v3_files(root, Pool.SYNCED)
        validated: list[tuple[str, str | None]] = []
        path_error: ValidationError | None = None
        for rel, text in sorted(changes.items()):
            try:
                validated.append((_validate_rel_v3_path(rel), text))
            except ValidationError as exc:
                path_error = exc
                break
        decision = decide_copy_update(
            root,
            has_url=has_url,
            has_fs_issues=bool(fs_issues),
            paths_valid=path_error is None,
            has_changes=bool(changes),
        )
        if decision == "noop":
            return
        if decision == "deny_already_owned":
            raise ValidationError(
                f"{root} already holds a pool of its own; "
                "use a new directory for the copy of the shared pool"
            )
        if decision == "deny_copy_without_url":
            raise ValidationError(
                f"{root} is a read-only copy without paths.synced_url configured"
            )
        if decision == "deny_fs_hazard":
            raise AgentKitMemoryError(f"{fs_issues[0].file}: {fs_issues[0].message}")
        if decision == "deny_invalid_path":
            assert path_error is not None
            raise path_error
        if decision != "commit_journal":
            raise AgentKitMemoryError(f"unexpected copy update decision: {decision}")
        digests = PoolSnapshot(files).digests
        ops = [
            build_journal_op(
                rel,
                old_sha256=digests.get(rel),
                content=text.encode("utf-8") if text is not None else None,
            )
            for rel, text in validated
        ]
        commit_and_apply_journal_locked(
            state_dir=state_dir,
            pool=Pool.SYNCED,
            pool_root=root,
            ops=ops,
            from_owner=True,
        )


def sync_shared_pool(paths: HostPaths, state_dir: Path) -> PoolSync:
    """Update the local copy of the shared pool and send waiting cards to its owner."""
    root = paths.layout.synced
    if root is None:
        return PoolSync()
    has_url = paths.synced_url is not None
    result = PoolSync()
    try:
        access = decide_access(root, has_url=has_url, action="sync_copy")
        if access == "noop":
            return result
        if access == "deny_copy_without_url":
            result.warnings.append(
                f"shared pool not updated: {root} is a read-only copy without paths.synced_url configured"
            )
            return result
        if access == "deny_already_owned":
            result.warnings.append(
                f"shared pool not updated: {root} already holds a pool of its own; "
                "use a new directory for the copy of the shared pool"
            )
            return result
        if access != "run_sync":
            raise AgentKitMemoryError(f"unexpected access decision: {access}")
        assert paths.synced_url is not None
        real_state = ensure_real_state_dir(state_dir)
        with file_lock(real_state / "locks" / "shared-pool.lock"):
            client = StoreClient(paths.synced_url, resolve_client_config().token)
            _update_copy(client, root, real_state, has_url=True)
            if _send_waiting_cards(client, real_state, result):
                _update_copy(client, root, real_state, has_url=True)
    except (AgentKitMemoryError, OSError, StoreError) as exc:
        result.warnings.append(f"shared pool not updated: {exc}")
    return result
