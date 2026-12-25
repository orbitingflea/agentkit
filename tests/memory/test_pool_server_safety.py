"""Tests for PoolServer snapshot health, crash-safe ingest, and legacy receipts."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from agentkit.memory import Pool, append_item, lint_store
from agentkit.memory._compactor_tool_state import verify_requested_sources
from agentkit.store import StoreClient, StoreHttpError
from tests.memory.test_shared_pool import _SHARED, Machines, _session, machines

assert machines is not None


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


def _digest(card: dict[str, Any]) -> bytes:
    return sha256(json.dumps(card, sort_keys=True).encode()).hexdigest().encode("ascii")


def test_owner_refuses_unhealthy_pool_and_preserves_copy(machines: Machines) -> None:
    host, remote = machines.paths("host"), machines.paths("remote")
    assert host.layout.synced is not None and remote.layout.synced is not None
    item_id, _ = append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        host_tag="a1",
        keywords="fact",
        summary=_SHARED,
        sources=["repo:facts.md#L1#sha:0123456789ab"],
        body=_SHARED,
        auto_commit=False,
    )
    global_ch = host.layout.synced / "v3" / "channels" / "global.md"
    global_ch.write_text(f"{global_ch.read_text().rstrip()}\n{item_id}\n")
    assert machines.sync() == []
    assert machines.cards("remote") == [item_id]

    client = StoreClient(machines.pool_url, machines.token)
    item_file = host.layout.synced / "v3" / "items" / f"{item_id}.md"
    saved = item_file.read_bytes()
    item_file.unlink()
    with pytest.raises(StoreHttpError) as err:
        client.request_json("GET", "/v1/pool")
    assert err.value.status == 503
    (warning,) = machines.sync()
    assert "dangling channel member" in warning
    assert machines.cards("remote") == [item_id]
    assert lint_store(remote.layout.synced, None, state_dir=remote.state_dir).ok

    item_file.write_bytes(saved)
    global_ch.unlink()
    with pytest.raises(StoreHttpError) as err2:
        client.request_json("GET", "/v1/pool")
    assert err2.value.status == 503
    assert "global.md" in machines.sync()[0]
    assert machines.cards("remote") == [item_id]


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


def test_legacy_sha256_and_corrupt_receipts_for_ingest_and_verify(
    machines: Machines,
) -> None:
    host = machines.paths("host")
    assert host.layout.synced is not None
    client = StoreClient(machines.pool_url, machines.token)
    receipt_dir = host.state_dir / "received"
    receipt_dir.mkdir(parents=True, exist_ok=True)

    # Matching legacy SHA-256 receipt upgrades to JSON on retry; collision returns 422.
    c_up = _card("s-3g0xjr20095")
    append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        auto_commit=False,
        **c_up,
    )
    (receipt_dir / c_up["item_id"]).write_bytes(_digest(c_up))
    client.request_json("POST", "/v1/pool/items", c_up)
    assert json.loads((receipt_dir / c_up["item_id"]).read_text()) == c_up

    c_col = _card("s-3g0xjr20096")
    (receipt_dir / c_col["item_id"]).write_bytes(_digest(c_col))
    with pytest.raises(StoreHttpError, match="needs its own host tag") as err:
        client.request_json("POST", "/v1/pool/items", {**c_col, "summary": "Different"})
    assert err.value.status == 422
    assert (receipt_dir / c_col["item_id"]).read_bytes() == _digest(c_col)

    # Corrupt receipt returns 503 on ingest.
    c_bad = _card("s-3g0xjr20097")
    (receipt_dir / c_bad["item_id"]).write_bytes(b"{broken-json")
    with pytest.raises(StoreHttpError, match="corrupt receipt") as err2:
        client.request_json("POST", "/v1/pool/items", c_bad)
    assert err2.value.status == 503

    # verify_requested_sources survives legacy + corrupt receipts without deleting them.
    c_leg, c_json = _card("s-3g0xjr20081"), _card("s-3g0xjr20083")
    for card in (c_leg, c_bad):
        append_item(
            host.layout.synced,
            Pool.SYNCED,
            state_dir=host.state_dir,
            auto_commit=False,
            **card,
        )
    (receipt_dir / c_leg["item_id"]).write_bytes(_digest(c_leg))
    client.request_json("POST", "/v1/pool/items", c_json)

    ids = [c_leg["item_id"], c_bad["item_id"], c_json["item_id"]]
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
    assert unverified == 3
    lines = dict(zip(ids, text.splitlines(), strict=True))
    assert "delete this card" not in lines[c_leg["item_id"]]
    assert "delete this card" not in lines[c_bad["item_id"]]
    assert "delete this card" in lines[c_json["item_id"]]
