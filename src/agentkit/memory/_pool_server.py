"""HTTP service of the machine that owns the shared pool."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agentkit._store_access import StoreHttpError, TokenHTTPServer, TokenRequestHandler
from agentkit.memory import AgentKitMemoryError, HostPaths, Pool, ValidationError
from agentkit.memory._ids import validate_item_id
from agentkit.memory._journal import check_pool_owned, read_locked_pools
from agentkit.memory._lint import (
    _ChannelLintCacheEntry,
    _ItemLintCacheEntry,
    _lint_virtual_pool_impl,
    lint_virtual_pool,
)
from agentkit.memory._locks import (
    atomic_write_bytes,
    ensure_real_state_dir,
    file_lock,
    read_regular_bytes,
)
from agentkit.memory._ops import append_item
from agentkit.memory._pool_sync import PoolSnapshot
from agentkit.memory._store import format_item, pool_items_dir, verify_v3_store
from agentkit.memory._types import LintIssue

_DEFAULT_LINT_VIRTUAL_POOL = lint_virtual_pool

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


def _check_card(card: Mapping[str, Any]) -> None:
    if card.keys() != _CARD_FIELDS.keys() or not all(
        isinstance(card[name], kind) for name, kind in _CARD_FIELDS.items()
    ):
        raise ValidationError("malformed card")
    if not all(isinstance(v, str) for v in (*card["sources"], *card["revises"])):
        raise ValidationError("malformed card")


def _read_receipt(receipt: Path) -> dict[str, Any] | None:
    """Return the card that a receipt holds, or None without a receipt."""
    if not receipt.exists() and not receipt.is_symlink():
        return None
    try:
        card = json.loads(read_regular_bytes(receipt) or b"")
        if not isinstance(card, dict):
            raise ValidationError("malformed card")
        _check_card(card)
    except (ValueError, ValidationError) as exc:
        raise AgentKitMemoryError(f"corrupt receipt for {receipt.name}") from exc
    return card


def received_sources(state_dir: Path, item_id: str) -> frozenset[str]:
    """Return the sources that came with a card from another machine."""
    try:
        card = _read_receipt(state_dir / _RECEIVED_DIRNAME / item_id)
    except AgentKitMemoryError:
        return frozenset()
    return frozenset(card["sources"]) if card is not None else frozenset()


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
        self._lint_memo_lock = threading.Lock()
        self._item_lint_memo: dict[tuple[str, bytes, bool], _ItemLintCacheEntry] = {}
        self._channel_lint_memo: dict[tuple[str, bytes], _ChannelLintCacheEntry] = {}
        check_pool_owned(self.root)
        verify_v3_store(self.root, Pool.SYNCED)
        super().__init__(server_address, _PoolRequestHandler, tokens_path=tokens_path)

    def _lint_snapshot(self, files: Mapping[str, bytes]) -> list[LintIssue]:
        if lint_virtual_pool is not _DEFAULT_LINT_VIRTUAL_POOL:
            _, lint_issues = lint_virtual_pool(Pool.SYNCED, files)
            return lint_issues
        with self._lint_memo_lock:
            item_memo = dict(self._item_lint_memo)
            channel_memo = dict(self._channel_lint_memo)
        _, lint_issues = _lint_virtual_pool_impl(
            Pool.SYNCED,
            files,
            item_memo=item_memo,
            channel_memo=channel_memo,
        )
        live_items = {
            key: entry
            for key, entry in item_memo.items()
            if files.get(key[0]) == key[1]
        }
        live_channels = {
            key: entry
            for key, entry in channel_memo.items()
            if files.get(key[0]) == key[1]
        }
        with self._lint_memo_lock:
            self._item_lint_memo = live_items
            self._channel_lint_memo = live_channels
        return lint_issues

    def snapshot(self, *, lint: bool = True) -> PoolSnapshot:
        with read_locked_pools(self.state_dir, synced=True):
            check_pool_owned(self.root)
            verify_v3_store(self.root, Pool.SYNCED)
            pool = PoolSnapshot.read_locked(self.root)
        if lint:
            lint_issues = self._lint_snapshot(pool.files)
            if lint_issues:
                raise AgentKitMemoryError(
                    f"{lint_issues[0].file}: {lint_issues[0].message}"
                )
        return pool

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
            received = _read_receipt(receipt)
            if received is not None:
                if received != card:
                    raise ValidationError(
                        f"{item_id} is another card; each machine needs its own host tag"
                    )
                return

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
        self.send_json(200, {"version": self._pool.snapshot(lint=False).version})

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
