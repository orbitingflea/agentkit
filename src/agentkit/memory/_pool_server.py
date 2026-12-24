"""HTTP service of the machine that owns the shared pool."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agentkit._store_access import StoreHttpError, TokenHTTPServer, TokenRequestHandler
from agentkit.memory import AgentKitMemoryError, HostPaths, Pool, ValidationError
from agentkit.memory._ids import validate_item_id
from agentkit.memory._journal import check_pool_owned, read_locked_pools
from agentkit.memory._lint import snapshot_pool_v3_files
from agentkit.memory._locks import atomic_write_bytes
from agentkit.memory._ops import append_item
from agentkit.memory._pool_sync import PoolSnapshot
from agentkit.memory._store import verify_v3_store

_MAX_BODY_BYTES = 16 * 1024 * 1024
_RECEIVED_DIRNAME = "received"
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


def received_sources(state_dir: Path, item_id: str) -> frozenset[str]:
    """Return the sources that came with a card from another machine."""
    receipt = state_dir / _RECEIVED_DIRNAME / item_id
    if not receipt.exists():
        return frozenset()
    return frozenset(json.loads(receipt.read_text(encoding="utf-8"))["sources"])


def _check_card(card: Mapping[str, Any]) -> None:
    if card.keys() != _CARD_FIELDS.keys() or not all(
        isinstance(card[name], kind) for name, kind in _CARD_FIELDS.items()
    ):
        raise ValidationError("malformed card")
    if not all(isinstance(v, str) for v in (*card["sources"], *card["revises"])):
        raise ValidationError("malformed card")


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
            verify_v3_store(self.root, Pool.SYNCED)
            files, issues = snapshot_pool_v3_files(self.root, Pool.SYNCED)
        if issues:
            raise AgentKitMemoryError(f"{issues[0].file}: {issues[0].message}")
        return PoolSnapshot(files)

    def add_card(self, card: Mapping[str, Any]) -> None:
        """Add a card once, however often its sender repeats it."""
        _check_card(card)
        item_id = validate_item_id(card["item_id"], pool=Pool.SYNCED)
        receipt = self.state_dir / _RECEIVED_DIRNAME / item_id
        if receipt.exists():
            if json.loads(receipt.read_text(encoding="utf-8")) != card:
                raise ValidationError(
                    f"{item_id} is another card; each machine needs its own host tag"
                )
            return
        append_item(
            self.root,
            Pool.SYNCED,
            state_dir=self.state_dir,
            auto_commit=False,
            **card,
        )
        atomic_write_bytes(receipt, json.dumps(card).encode())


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
