"""Tests for PoolServer snapshot health, crash-safe ingest, and legacy receipts."""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any, cast

import pytest

from agentkit.memory import (
    AgentKitMemoryError,
    Pool,
    ValidationError,
    append_item,
    lint_store,
)
from agentkit.memory._compactor_tool_state import verify_requested_sources
from agentkit.memory._pool_sync import PoolSnapshot, _update_copy
from agentkit.store import StoreClient, StoreHttpError
from tests.memory._support import append_nocommit
from tests.memory.test_shared_pool import _SHARED, Machines, _session


def _card(item_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "keywords": "fact",
        "summary": _SHARED,
        "sources": [f"session:{_session(9)}@00000000#L1#sha:0123456789ab"],
        "body": _SHARED,
        "as_of": "2026-01-01",
        "recorded_at": "2026-01-01T00:00:00Z",
        "revises": [],
        **extra,
    }


def test_owner_refuses_unhealthy_pool_and_preserves_copy(machines: Machines) -> None:
    host, remote = machines.paths("host"), machines.paths("remote")
    assert host.layout.synced is not None and remote.layout.synced is not None
    item_id, _ = append_nocommit(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        keywords="fact",
        summary=_SHARED,
        sources=["repo:facts.md#L1#sha:0123456789ab"],
        body=_SHARED,
    )
    global_ch = host.layout.synced / "v3" / "channels" / "global.md"
    global_ch.write_text(f"{global_ch.read_text().rstrip()}\n{item_id}\n")
    assert machines.sync() == []
    assert machines.cards("remote") == [item_id]

    client = StoreClient(machines.pool_url, machines.token)
    item_file = host.layout.synced / "v3" / "items" / f"{item_id}.md"
    saved = item_file.read_bytes()
    item_file.unlink()
    assert isinstance(client.request_json("GET", "/v1/pool")["version"], str)
    with pytest.raises(StoreHttpError) as err:
        client.request_json("POST", "/v1/pool/changes", {})
    assert err.value.status == 503
    (warning,) = machines.sync()
    assert "dangling channel member" in warning
    assert machines.cards("remote") == [item_id]
    assert lint_store(remote.layout.synced, None, state_dir=remote.state_dir).ok

    item_file.write_bytes(saved)
    global_ch.unlink()
    assert isinstance(client.request_json("GET", "/v1/pool")["version"], str)
    with pytest.raises(StoreHttpError) as err:
        client.request_json("POST", "/v1/pool/changes", {})
    assert err.value.status == 503
    assert "global.md" in machines.sync()[0]
    assert machines.cards("remote") == [item_id]


def test_get_pool_skips_lint_but_keeps_fs_and_ownership_checks(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._pool_server as pool_server_mod

    host = machines.paths("host")
    assert host.layout.synced is not None
    client = StoreClient(machines.pool_url, machines.token)

    lint_calls = 0
    real_lint = pool_server_mod._lint_virtual_pool_impl

    def counting_lint(*args: Any, **kwargs: Any) -> Any:
        nonlocal lint_calls
        lint_calls += 1
        return real_lint(*args, **kwargs)

    monkeypatch.setattr(pool_server_mod, "_lint_virtual_pool_impl", counting_lint)
    assert isinstance(client.request_json("GET", "/v1/pool")["version"], str)
    assert lint_calls == 0

    client.request_json("POST", "/v1/pool/changes", {})
    assert lint_calls == 1
    assert machines.server is not None
    assert len(machines.server._channel_lint_memo) == 1

    # Symlink filesystem hazard fails GET /v1/pool with 503.
    bad_link = host.layout.synced / "v3" / "items" / "s-3g0xjr20099.md"
    bad_link.symlink_to(host.layout.synced / "v3" / "store.toml")
    try:
        with pytest.raises(StoreHttpError) as err:
            client.request_json("GET", "/v1/pool")
        assert err.value.status == 503
    finally:
        bad_link.unlink()

    # Non-owned copy marker fails GET /v1/pool with 422.
    copy_marker = host.layout.synced / ".read-only-copy"
    copy_marker.write_bytes(b"")
    try:
        with pytest.raises(StoreHttpError) as err:
            client.request_json("GET", "/v1/pool")
        assert err.value.status == 422
    finally:
        copy_marker.unlink()


def test_add_card_recovers_after_crash_between_append_and_receipt(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._pool_server as pool_server_mod

    host = machines.paths("host")
    assert host.layout.synced is not None
    card = _card("s-3g0xjr20091")
    client = StoreClient(machines.pool_url, machines.token)
    real_write = pool_server_mod.atomic_write_bytes
    crashed = {"done": False}

    def _crash_once(path: Path, data: bytes, **kwargs: Any) -> None:
        if path.parent.name == "received" and not crashed["done"]:
            crashed["done"] = True
            raise OSError("simulated crash")
        real_write(path, data, **kwargs)

    monkeypatch.setattr(pool_server_mod, "atomic_write_bytes", _crash_once)
    with pytest.raises(StoreHttpError):
        client.request_json("POST", "/v1/pool/items", card)
    receipt = host.state_dir / "received" / card["item_id"]
    assert machines.cards("host") == [card["item_id"]] and not receipt.exists()

    client.request_json("POST", "/v1/pool/items", card)
    assert json.loads(receipt.read_text()) == card
    client.request_json("POST", "/v1/pool/items", card)

    card2 = _card("s-3g0xjr20092")
    append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        auto_commit=False,
        **card2,
    )
    with pytest.raises(StoreHttpError, match="needs its own host tag") as err:
        client.request_json(
            "POST", "/v1/pool/items", {**card2, "summary": "Other", "body": "Other"}
        )
    assert err.value.status == 422


def test_corrupt_receipts_for_ingest_and_verify(
    machines: Machines,
) -> None:
    host = machines.paths("host")
    assert host.layout.synced is not None
    client = StoreClient(machines.pool_url, machines.token)
    receipt_dir = host.state_dir / "received"
    receipt_dir.mkdir(parents=True, exist_ok=True)

    # Corrupt receipt returns 503 on ingest.
    c_bad = _card("s-3g0xjr20097")
    (receipt_dir / c_bad["item_id"]).write_bytes(b"{broken-json")
    with pytest.raises(StoreHttpError, match="corrupt receipt") as err:
        client.request_json("POST", "/v1/pool/items", c_bad)
    assert err.value.status == 503

    # A card with a corrupt receipt is never proposed for deletion.
    c_json = _card("s-3g0xjr20083")
    append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        auto_commit=False,
        **c_bad,
    )
    client.request_json("POST", "/v1/pool/items", c_json)

    ids = [c_bad["item_id"], c_json["item_id"]]
    text, unverified = verify_requested_sources(
        ids,
        pool=Pool.SYNCED,
        synced=host.layout.synced,
        local=None,
        transcript_roots=[machines.root / "none"],
        repo_root=None,
        receipt_log=machines.root / "receipts.jsonl",
        state_dir=host.state_dir,
    )
    assert unverified == 2
    lines = dict(zip(ids, text.splitlines(), strict=True))
    assert "delete this card" not in lines[c_bad["item_id"]]
    assert "delete this card" in lines[c_json["item_id"]]


def test_pool_server_memo_reuses_prunes_and_handles_concurrent_snapshots(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._lint as lint_mod

    host = machines.paths("host")
    assert host.layout.synced is not None and machines.server is not None
    item_id, _ = append_nocommit(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        keywords="fact",
        summary=_SHARED,
        sources=["repo:facts.md#L1#sha:0123456789ab"],
        body=_SHARED,
    )

    item_lint_calls = 0
    channel_lint_calls = 0
    real_item_lint = lint_mod._lint_single_item
    real_channel_lint = lint_mod._lint_single_channel

    def count_item(*args: Any, **kwargs: Any) -> Any:
        nonlocal item_lint_calls
        item_lint_calls += 1
        return real_item_lint(*args, **kwargs)

    def count_channel(*args: Any, **kwargs: Any) -> Any:
        nonlocal channel_lint_calls
        channel_lint_calls += 1
        return real_channel_lint(*args, **kwargs)

    monkeypatch.setattr(lint_mod, "_lint_single_item", count_item)
    monkeypatch.setattr(lint_mod, "_lint_single_channel", count_channel)

    machines.server.snapshot(lint=True)
    assert item_lint_calls == 1 and channel_lint_calls == 0
    assert len(machines.server._item_lint_memo) == 1
    assert len(machines.server._channel_lint_memo) == 1

    machines.server.snapshot(lint=True)
    assert item_lint_calls == 1 and channel_lint_calls == 0

    global_ch = host.layout.synced / "v3" / "channels" / "global.md"
    orig_global = global_ch.read_text(encoding="utf-8")
    global_ch.write_text(f"{orig_global.rstrip()}\n{item_id}\n", encoding="utf-8")
    machines.server.snapshot(lint=True)
    assert item_lint_calls == 1 and channel_lint_calls == 1
    assert len(machines.server._channel_lint_memo) == 1

    item_file = host.layout.synced / "v3" / "items" / f"{item_id}.md"
    item_file.write_text(
        item_file.read_text(encoding="utf-8").replace("one hundred", "ninety nine"),
        encoding="utf-8",
    )
    machines.server.snapshot(lint=True)
    assert item_lint_calls == 2 and channel_lint_calls == 1
    assert len(machines.server._item_lint_memo) == 1

    item_file.write_text(
        item_file.read_text(encoding="utf-8").replace(
            "ninety nine", "/home/alice/secret"
        ),
        encoding="utf-8",
    )
    with pytest.raises(AgentKitMemoryError, match="H5 forbidden"):
        machines.server.snapshot(lint=True)

    global_ch.write_text(orig_global, encoding="utf-8")
    item_file.unlink()
    machines.server.snapshot(lint=True)
    assert machines.server._item_lint_memo == {}
    assert len(machines.server._channel_lint_memo) == 1

    second_id, _ = append_nocommit(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        keywords="fact",
        summary=_SHARED,
        sources=["repo:facts.md#L1#sha:0123456789ab"],
        body=_SHARED,
    )

    def fetch_changes(_: int) -> dict[str, Any]:
        client = StoreClient(machines.pool_url, machines.token)
        return client.request_json("POST", "/v1/pool/changes", {})

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(fetch_changes, range(12)))
    assert all(f"v3/items/{second_id}.md" in resp for resp in responses)
    assert len(machines.server._item_lint_memo) == 1


def test_pool_snapshot_digests_caches_plain_dict_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agentkit.memory._pool_sync as pool_sync_mod

    hash_calls = 0
    real_sha256 = pool_sync_mod.sha256

    def counting_sha256(data: bytes = b"") -> Any:
        nonlocal hash_calls
        hash_calls += 1
        return real_sha256(data)

    monkeypatch.setattr(pool_sync_mod, "sha256", counting_sha256)
    snap = PoolSnapshot({"v3/store.toml": b"a", "v3/items/s-1.md": b"b"})
    version = snap.version
    assert hash_calls == 3

    first = snap.digests
    second = snap.digests
    assert type(first) is dict and first == second
    assert json.loads(json.dumps(first)) == first
    assert hash_calls == 3

    first["v3/store.toml"] = "mutated"
    assert snap.digests["v3/store.toml"] != "mutated"
    assert snap.version == version
    assert snap == PoolSnapshot({"v3/store.toml": b"a", "v3/items/s-1.md": b"b"})


def test_update_copy_empty_changes_skips_journal_and_validates_parent_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._pool_sync as pool_sync_mod

    root = tmp_path / "copy"
    state_dir = tmp_path / "state"
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "s-3g0xjr20001.md"
    secret.write_text("outside", encoding="utf-8")

    journal_calls = 0
    real_commit = pool_sync_mod.commit_and_apply_journal_locked

    def count_commit(*args: Any, **kwargs: Any) -> Any:
        nonlocal journal_calls
        journal_calls += 1
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(pool_sync_mod, "commit_and_apply_journal_locked", count_commit)

    class _FakeClient:
        def __init__(self, changes: dict[str, str | None]) -> None:
            self._changes = changes

        def request_json(
            self, method: str, path: str, body: object | None = None
        ) -> dict[str, Any]:
            if method == "GET" and path == "/v1/pool":
                return {"version": "different-version"}
            return self._changes

    _update_copy(cast(StoreClient, _FakeClient({})), root, state_dir)
    assert journal_calls == 0

    (root / "v3").mkdir(parents=True)
    real_read_locked = PoolSnapshot.read_locked
    snapshot_reads = 0

    def count_read(cls: type[PoolSnapshot], target_root: Path) -> PoolSnapshot:
        nonlocal snapshot_reads
        snapshot_reads += 1
        return real_read_locked(target_root)

    monkeypatch.setattr(PoolSnapshot, "read_locked", classmethod(count_read))
    _update_copy(
        cast(StoreClient, _FakeClient({"v3/store.toml": "version = 3\n"})),
        root,
        state_dir,
    )
    assert snapshot_reads == 1
    assert journal_calls == 1
    assert (root / "v3" / "store.toml").read_text(encoding="utf-8") == "version = 3\n"

    snapshot_reads = 0

    def read_once_then_link(cls: type[PoolSnapshot], target_root: Path) -> PoolSnapshot:
        nonlocal snapshot_reads
        snapshot_reads += 1
        snap = real_read_locked(target_root)
        (target_root / "v3" / "items").symlink_to(outside)
        return snap

    monkeypatch.setattr(PoolSnapshot, "read_locked", classmethod(read_once_then_link))
    with pytest.raises(AgentKitMemoryError, match="escapes pool root"):
        _update_copy(
            cast(StoreClient, _FakeClient({"v3/items/s-3g0xjr20001.md": "new"})),
            root,
            state_dir,
        )
    assert snapshot_reads == 1
    assert journal_calls == 1

    (root / "v3" / "items").unlink()
    (root / "v3" / "channels").mkdir()
    (root / "v3" / "channels" / "global.md").write_text("keep", encoding="utf-8")

    def read_then_in_root_link(
        cls: type[PoolSnapshot], target_root: Path
    ) -> PoolSnapshot:
        snap = real_read_locked(target_root)
        (target_root / "v3" / "items").symlink_to(target_root / "v3" / "channels")
        return snap

    monkeypatch.setattr(
        PoolSnapshot, "read_locked", classmethod(read_then_in_root_link)
    )
    with pytest.raises(AgentKitMemoryError, match="directory cannot be a symlink"):
        _update_copy(
            cast(StoreClient, _FakeClient({"v3/items/s-3g0xjr20001.md": "new"})),
            root,
            state_dir,
        )
    assert journal_calls == 1

    (root / "v3" / "items").unlink()
    monkeypatch.setattr(PoolSnapshot, "read_locked", real_read_locked)
    with pytest.raises(ValidationError, match="normalized relative path"):
        _update_copy(
            cast(StoreClient, _FakeClient({"v3/channels/global.md ": None})),
            root,
            state_dir,
        )
    assert (root / "v3" / "channels" / "global.md").read_text(
        encoding="utf-8"
    ) == "keep"
    assert journal_calls == 1


def test_update_copy_rejects_excluded_v3_paths_and_symlinked_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._pool_sync as pool_sync_mod

    root = tmp_path / "copy"
    state_dir = tmp_path / "state"
    outside = tmp_path / "outside"
    (outside / "v3" / "items").mkdir(parents=True)
    outside_item = outside / "v3" / "items" / "s-3g0xjr20001.md"
    outside_item.write_text("outside", encoding="utf-8")

    (root / "v3" / "extra").mkdir(parents=True)
    (root / "v3" / "store.toml").write_text("version = 3\n", encoding="utf-8")
    (root / ".read-only-copy").write_bytes(b"")
    note = root / "v3" / "notes.txt"
    note.write_text("keep-note", encoding="utf-8")
    nested = root / "v3" / "extra" / "keep.txt"
    nested.write_text("keep-nested", encoding="utf-8")

    journal_calls = 0
    real_commit = pool_sync_mod.commit_and_apply_journal_locked

    def count_commit(*args: Any, **kwargs: Any) -> Any:
        nonlocal journal_calls
        journal_calls += 1
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(pool_sync_mod, "commit_and_apply_journal_locked", count_commit)

    class _FakeClient:
        def __init__(self, changes: dict[str, object]) -> None:
            self._changes = changes

        def request_json(
            self, method: str, path: str, body: object | None = None
        ) -> dict[str, Any]:
            if method == "GET" and path == "/v1/pool":
                return {"version": "different-version"}
            return self._changes

    bad_batches: tuple[dict[str, object], ...] = (
        {"v3/notes.txt": "clobbered"},
        {"v3/notes.txt": None},
        {"v3/extra/keep.txt": "clobbered"},
        {"v3/items/sub/s-3g0xjr20001.md": "created"},
    )
    for bad_changes in bad_batches:
        with pytest.raises(ValidationError, match="pool snapshot file inside v3/"):
            _update_copy(cast(StoreClient, _FakeClient(bad_changes)), root, state_dir)

    assert note.read_text(encoding="utf-8") == "keep-note"
    assert nested.read_text(encoding="utf-8") == "keep-nested"
    assert not (root / "v3" / "items" / "sub").exists()
    assert journal_calls == 0

    real_read_locked = PoolSnapshot.read_locked
    moved_root = tmp_path / "copy-real"

    def read_then_swap_root_to_symlink(
        cls: type[PoolSnapshot], target_root: Path
    ) -> PoolSnapshot:
        snap = real_read_locked(target_root)
        target_root.rename(moved_root)
        target_root.symlink_to(outside)
        return snap

    monkeypatch.setattr(
        PoolSnapshot, "read_locked", classmethod(read_then_swap_root_to_symlink)
    )
    with pytest.raises(AgentKitMemoryError, match="directory cannot be a symlink"):
        _update_copy(
            cast(StoreClient, _FakeClient({"v3/items/s-3g0xjr20001.md": "hijacked"})),
            root,
            state_dir,
        )

    assert outside_item.read_text(encoding="utf-8") == "outside"
    assert journal_calls == 0
