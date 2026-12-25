"""HTTP service of the machine that owns the shared pool."""

from __future__ import annotations

import json
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agentkit._store_access import StoreHttpError, TokenHTTPServer, TokenRequestHandler
from agentkit.memory import AgentKitMemoryError, HostPaths, Pool, ValidationError
from agentkit.memory._ids import validate_item_id
from agentkit.memory._journal import check_pool_owned, read_locked_pools
from agentkit.memory._lint import lint_virtual_pool, snapshot_pool_v3_files
from agentkit.memory._locks import (
    atomic_write_bytes,
    ensure_real_state_dir,
    file_lock,
    read_regular_bytes,
)
from agentkit.memory._ops import append_item
from agentkit.memory._pool_core import (
    decide_ingest,
    decide_missing_source,
    decide_serve,
)
from agentkit.memory._pool_sync import PoolSnapshot
from agentkit.memory._store import format_item, pool_items_dir, verify_v3_store

_MAX_BODY_BYTES = 16 * 1024 * 1024
_RECEIVED_DIRNAME = "received"
_HEX_CHARS = frozenset("0123456789abcdef")
_CARD_FIELDS: dict[str, type] = {
    "item_id": str,
    "keywords": str,
    "summary": str,
    "sources": list,
    "body": str,
    "as_of": str,
    "recorded_at": str,
    "revises": list,
}


def _check_card(card: Mapping[str, Any]) -> None:
    if card.keys() != _CARD_FIELDS.keys() or not all(
        isinstance(card[name], kind) for name, kind in _CARD_FIELDS.items()
    ):
        raise ValidationError("malformed card")
    if not all(isinstance(v, str) for v in (*card["sources"], *card["revises"])):
        raise ValidationError("malformed card")


def _card_sha256(card: Mapping[str, Any]) -> str:
    return sha256(json.dumps(dict(card), sort_keys=True).encode("utf-8")).hexdigest()


def _serialize_receipt(card: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(card), sort_keys=True).encode("utf-8")


def _read_receipt(
    state_dir: Path, item_id: str
) -> tuple[str, str, frozenset[str] | None]:
    """Inspect `received/<item_id>` as `(kind, sha256, sources_or_none)`."""
    receipt = state_dir / _RECEIVED_DIRNAME / item_id
    if not receipt.exists() and not receipt.is_symlink():
        return "absent", "", None
    raw = read_regular_bytes(receipt)
    if raw is None:
        return "corrupt", "", None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "corrupt", "", None
    stripped = text.strip()
    if len(stripped) == 64 and all(ch in _HEX_CHARS for ch in stripped):
        return "legacy_hash", stripped, None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return "corrupt", "", None
    if not isinstance(parsed, Mapping):
        return "corrupt", "", None
    try:
        _check_card(parsed)
    except ValidationError:
        return "corrupt", "", None
    return "json", _card_sha256(parsed), frozenset(parsed["sources"])


def received_sources(state_dir: Path, item_id: str) -> frozenset[str]:
    """Return the sources that came with a card from another machine."""
    kind, _, sources = _read_receipt(state_dir, item_id)
    return sources if kind == "json" and sources is not None else frozenset()


def should_delete_missing_source(
    state_dir: Path,
    item_id: str,
    *,
    all_not_in_store: bool,
    refs: AbstractSet[str],
) -> bool:
    """Return True only when a valid JSON receipt covers every missing source."""
    kind, _, sources = _read_receipt(state_dir, item_id)
    covered = sources is not None and bool(refs) and refs <= sources
    decision = decide_missing_source(
        receipt_kind=kind,
        all_not_in_store=all_not_in_store,
        all_refs_covered=covered,
    )
    return decision == "delete_unstored"


def _observe_item_on_disk(
    root: Path, state_dir: Path, item_id: str, expected_bytes: bytes
) -> str:
    item_path = pool_items_dir(root, Pool.SYNCED) / f"{item_id}.md"
    with read_locked_pools(state_dir, synced=True):
        if not item_path.exists() and not item_path.is_symlink():
            return "absent"
        raw = read_regular_bytes(item_path)
    if raw is None:
        raise AgentKitMemoryError(f"item path is not a regular file: {item_path}")
    return "matches_card" if raw == expected_bytes else "different"


class PoolServer(TokenHTTPServer):
    """Serves one shared pool to the machines that keep a copy of it."""

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        paths: HostPaths,
        tokens_path: Path,
    ) -> None:
        if paths.layout.synced is None:
            raise ValidationError("synced pool path is not configured")
        self.root = paths.layout.synced
        self.state_dir = paths.state_dir
        check_pool_owned(self.root)
        verify_v3_store(self.root, Pool.SYNCED)
        super().__init__(server_address, _PoolRequestHandler, tokens_path=tokens_path)

    def snapshot(self) -> PoolSnapshot:
        with read_locked_pools(self.state_dir, synced=True):
            store_valid = True
            store_err = ""
            try:
                verify_v3_store(self.root, Pool.SYNCED)
            except AgentKitMemoryError as exc:
                store_valid = False
                store_err = str(exc)
            if store_valid:
                files, fs_issues = snapshot_pool_v3_files(self.root, Pool.SYNCED)
                _, lint_issues = (
                    (0, [])
                    if fs_issues
                    else lint_virtual_pool(
                        Pool.SYNCED, files, allow_legacy_sources=True
                    )
                )
            else:
                files, fs_issues, lint_issues = {}, [], []
            decision = decide_serve(
                self.root,
                store_valid=store_valid,
                has_fs_issues=bool(fs_issues),
                has_lint_issues=bool(lint_issues),
            )
        if decision == "serve":
            return PoolSnapshot(files)
        if decision == "deny_read_only_copy":
            raise AgentKitMemoryError(f"{self.root} is a read-only copy")
        if decision == "deny_store_invalid":
            raise AgentKitMemoryError(store_err or "invalid v3 store")
        if decision == "deny_fs_hazard":
            raise AgentKitMemoryError(f"{fs_issues[0].file}: {fs_issues[0].message}")
        if decision == "deny_pool_invalid":
            raise AgentKitMemoryError(
                f"{lint_issues[0].file}: {lint_issues[0].message}"
            )
        raise AgentKitMemoryError(f"refused to serve pool: {decision}")

    def add_card(self, card: Mapping[str, Any]) -> None:
        """Add a card once, however often its sender repeats it."""
        _check_card(card)
        item_id = validate_item_id(card["item_id"], pool=Pool.SYNCED)
        expected_bytes = format_item(
            item_id,
            card["keywords"],
            card["summary"],
            card["sources"],
            card["body"],
            as_of=card["as_of"],
            recorded_at=card["recorded_at"],
        ).encode("utf-8")
        incoming_sha = _card_sha256(card)
        real_state = ensure_real_state_dir(self.state_dir)
        receipt = real_state / _RECEIVED_DIRNAME / item_id

        with file_lock(real_state / "locks" / "pool-server-ingest.lock"):
            rec_kind, rec_sha, _ = _read_receipt(real_state, item_id)
            item_state = (
                _observe_item_on_disk(self.root, real_state, item_id, expected_bytes)
                if rec_kind == "absent"
                else "absent"
            )
            decision = decide_ingest(
                receipt_kind=rec_kind,
                receipt_sha256=rec_sha,
                item_state=item_state,
                incoming_sha256=incoming_sha,
            )
            if decision == "accept_already_received":
                return
            if decision == "reject_id_collision":
                raise ValidationError(
                    f"{item_id} is another card; each machine needs its own host tag"
                )
            if decision == "reject_corrupt_receipt":
                raise AgentKitMemoryError(f"corrupt receipt for {item_id}")
            if decision == "append_and_write_receipt":
                append_item(
                    self.root,
                    Pool.SYNCED,
                    state_dir=real_state,
                    auto_commit=False,
                    **card,
                )
                atomic_write_bytes(receipt, _serialize_receipt(card))
                return
            if decision in {"write_receipt_and_accept", "upgrade_receipt_and_accept"}:
                atomic_write_bytes(receipt, _serialize_receipt(card))
                return
            raise AgentKitMemoryError(f"unexpected ingest decision: {decision}")


class _PoolRequestHandler(TokenRequestHandler):
    error_status = ((ValidationError, 422), (AgentKitMemoryError, 503))

    @property
    def _pool(self) -> PoolServer:
        assert isinstance(self.server, PoolServer)
        return self.server

    def do_GET(self) -> None:
        self.dispatch(self._handle_get)

    def do_POST(self) -> None:
        self.dispatch(self._handle_post)

    def _handle_get(self) -> None:
        if urlsplit(self.path).path != "/v1/pool":
            raise StoreHttpError(404, "not found")
        self.authenticate()
        self.send_json(200, {"version": self._pool.snapshot().version})

    def _handle_post(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/pool/items":
            self.authenticate()
            self._pool.add_card(self.read_json(_MAX_BODY_BYTES))
            self.send_json(200, {})
        elif path == "/v1/pool/changes":
            self.authenticate()
            known = self.read_json(_MAX_BODY_BYTES)
            pool = self._pool.snapshot()
            changes: dict[str, object] = dict.fromkeys(known.keys() - pool.files.keys())
            for rel, digest in pool.digests.items():
                if known.get(rel) != digest:
                    changes[rel] = pool.files[rel].decode("utf-8")
            self.send_json(200, changes)
        else:
            raise StoreHttpError(404, "not found")
