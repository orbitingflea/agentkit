"""HTTP service of the machine that owns the shared pool."""

from __future__ import annotations

import json
from collections.abc import Mapping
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


def _card_digest(card: Mapping[str, Any]) -> str:
    return sha256(json.dumps(dict(card), sort_keys=True).encode("utf-8")).hexdigest()


def _read_receipt(receipt: Path) -> tuple[str, Any]:
    if not receipt.exists() and not receipt.is_symlink():
        return "absent", None
    raw = read_regular_bytes(receipt)
    if raw is None:
        return "corrupt", None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "corrupt", None
    stripped = text.strip()
    if len(stripped) == 64 and all(ch in _HEX_CHARS for ch in stripped):
        return "legacy_hash", stripped
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return "corrupt", None
    if not isinstance(parsed, Mapping):
        return "corrupt", None
    try:
        _check_card(parsed)
    except ValidationError:
        return "corrupt", None
    return "json", parsed


def received_sources(state_dir: Path, item_id: str) -> frozenset[str]:
    """Return the sources that came with a card from another machine."""
    kind, data = _read_receipt(state_dir / _RECEIVED_DIRNAME / item_id)
    return frozenset(data["sources"]) if kind == "json" else frozenset()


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
            check_pool_owned(self.root)
            verify_v3_store(self.root, Pool.SYNCED)
            files, issues = snapshot_pool_v3_files(self.root, Pool.SYNCED)
        if issues:
            raise AgentKitMemoryError(f"{issues[0].file}: {issues[0].message}")
        _, lint_issues = lint_virtual_pool(
            Pool.SYNCED, files, allow_legacy_sources=True
        )
        if lint_issues:
            raise AgentKitMemoryError(
                f"{lint_issues[0].file}: {lint_issues[0].message}"
            )
        return PoolSnapshot(files)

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
        real_state = ensure_real_state_dir(self.state_dir)
        receipt = real_state / _RECEIVED_DIRNAME / item_id
        receipt_bytes = json.dumps(dict(card), sort_keys=True).encode("utf-8")

        with file_lock(real_state / "locks" / "pool-server-ingest.lock"):
            kind, data = _read_receipt(receipt)
            if kind == "json":
                if data != card:
                    raise ValidationError(
                        f"{item_id} is another card; each machine needs its own host tag"
                    )
                return
            if kind == "legacy_hash":
                if data != _card_digest(card):
                    raise ValidationError(
                        f"{item_id} is another card; each machine needs its own host tag"
                    )
                atomic_write_bytes(receipt, receipt_bytes)
                return
            if kind == "corrupt":
                raise AgentKitMemoryError(f"corrupt receipt for {item_id}")

            item_path = pool_items_dir(self.root, Pool.SYNCED) / f"{item_id}.md"
            with read_locked_pools(real_state, synced=True):
                if item_path.exists() or item_path.is_symlink():
                    raw = read_regular_bytes(item_path)
                    if raw is None:
                        raise AgentKitMemoryError(
                            f"item path is not a regular file: {item_path}"
                        )
                    if raw != expected_bytes:
                        raise ValidationError(
                            f"{item_id} is another card; each machine needs its own host tag"
                        )
                    atomic_write_bytes(receipt, receipt_bytes)
                    return

            append_item(
                self.root,
                Pool.SYNCED,
                state_dir=real_state,
                auto_commit=False,
                **card,
            )
            atomic_write_bytes(receipt, receipt_bytes)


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
