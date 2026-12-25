"""Tests for the proved `memory-pool-sync` core and shared-pool safety fixes."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    AgentKitMemoryError,
    Pool,
    ValidationError,
    append_item,
    commit_v3_snapshot,
    extract_session,
    init_v3_pool,
    lint_store,
    list_catalog,
    run_compactor,
    sync_synced_pool,
)
from agentkit.memory._bookmarks import iter_bookmarks
from agentkit.memory._cli import main as cli_main
from agentkit.memory._cli_ops import _resolve_store_args
from agentkit.memory._compactor_tool_state import verify_requested_sources
from agentkit.memory._journal import committed_tx_path
from agentkit.memory._pool_core import decide_access
from agentkit.memory._pool_sync import sync_shared_pool
from agentkit.store import StoreClient, StoreHttpError
from tests.memory.test_shared_pool import _SHARED, Machines, _session, machines

assert machines is not None


def _run_git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _card_payload(item_id: str, summary: str = _SHARED, **extra: Any) -> dict[str, Any]:
    card: dict[str, Any] = {
        "item_id": item_id,
        "keywords": "fact",
        "summary": summary,
        "sources": [f"session:{_session(9)}@00000000#L1#sha:0123456789ab"],
        "body": summary,
        "as_of": "2026-01-01",
        "recorded_at": "2026-01-01T00:00:00Z",
        "revises": [],
    }
    card.update(extra)
    return card


def test_copy_sync_fails_on_symlink_without_leaving_unapplicable_journal(
    machines: Machines,
) -> None:
    host = machines.paths("host")
    remote = machines.paths("remote")
    assert host.layout.synced is not None and remote.layout.synced is not None
    first_id, _ = append_item(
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
    assert machines.sync() == []

    outside = machines.root / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    symlink_card = remote.layout.synced / "v3" / "items" / f"{first_id}.md"
    symlink_card.unlink()
    symlink_card.symlink_to(outside)

    append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        host_tag="a1",
        keywords="fact",
        summary="Second fact for sync diff.",
        sources=["repo:facts.md#L2#sha:0123456789ab"],
        body="Second fact for sync diff.",
        auto_commit=False,
    )

    warnings = machines.sync()
    assert len(warnings) == 1
    assert "symlink" in warnings[0]
    assert not committed_tx_path(remote.state_dir, Pool.SYNCED).exists()

    symlink_card.unlink()
    assert machines.sync() == []
    assert len(list_catalog(remote.layout, state_dir=remote.state_dir).entries) == 2


def test_owner_refuses_to_serve_unhealthy_pool_and_preserves_copy(
    machines: Machines,
) -> None:
    host = machines.paths("host")
    remote = machines.paths("remote")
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
    global_before = global_ch.read_text(encoding="utf-8")
    global_ch.write_text(f"{global_before.rstrip()}\n{item_id}\n", encoding="utf-8")
    assert machines.sync() == []
    assert machines.cards("remote") == [item_id]

    client = StoreClient(machines.pool_url, machines.token)

    # Case 1: dangling channel member after item file vanishes.
    item_file = host.layout.synced / "v3" / "items" / f"{item_id}.md"
    saved_item = item_file.read_bytes()
    item_file.unlink()
    with pytest.raises(StoreHttpError) as err:
        client.request_json("GET", "/v1/pool")
    assert err.value.status == 503
    (warning,) = machines.sync()
    assert "dangling channel member" in warning
    assert machines.cards("remote") == [item_id]
    assert lint_store(remote.layout.synced, None, state_dir=remote.state_dir).ok

    # Case 2: missing channels/global.md.
    item_file.write_bytes(saved_item)
    global_ch.unlink()
    with pytest.raises(StoreHttpError) as err2:
        client.request_json("GET", "/v1/pool")
    assert err2.value.status == 503
    (warning2,) = machines.sync()
    assert "global.md" in warning2
    assert machines.cards("remote") == [item_id]


def test_copy_without_synced_url_refuses_extract_and_warns_on_sync(
    machines: Machines,
) -> None:
    cfg = machines.config("remote")
    no_url_paths = replace(cfg.paths, synced_url=None)
    no_url_cfg = replace(cfg, paths=no_url_paths)

    sync_res = sync_shared_pool(no_url_paths, no_url_paths.state_dir)
    assert len(sync_res.warnings) == 1
    assert "without paths.synced_url" in sync_res.warnings[0]

    sid = _session(42)
    transcript = (
        machines.root / "remote" / ".claude" / "projects" / "p" / f"{sid}.jsonl"
    )
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": _SHARED}})
        + "\n",
        encoding="utf-8",
    )
    target = FileSessionTarget.from_input(transcript)

    def _run(_req: Any) -> Any:
        from agentkit.memory import OrganizerResult

        return OrganizerResult(
            reply=json.dumps(
                [
                    {
                        "pool": "synced",
                        "keywords": "fact",
                        "summary": _SHARED,
                        "body": _SHARED,
                        "evidence": [
                            {"line_start": 1, "line_end": 1, "quote": _SHARED}
                        ],
                        "revises": [],
                    }
                ]
            )
        )

    out = extract_session(
        no_url_paths.layout.synced,
        no_url_paths.layout.local,
        targets=[target],
        config=no_url_cfg,
        state_dir=no_url_paths.state_dir,
        runner_override={"fake": _run},
        auto_commit=False,
    )
    assert out.status == "runner_failed"
    assert out.error_kind == "store_error"
    assert "without paths.synced_url" in out.error_message
    assert machines.waiting() == []
    bookmarks = iter_bookmarks(no_url_paths.state_dir)
    assert len(bookmarks) == 1
    _, _, bm = bookmarks[0]
    assert bm.cursor.to_dict().get("byte_offset", 0) == 0
    assert bm.extracted_summaries == []


def test_cli_init_preserves_synced_url_when_synced_flag_matches_config(
    machines: Machines,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = machines.root / "cli_init"
    folder.mkdir()
    shared_dir = folder / "shared"
    config = folder / "host.toml"
    config.write_text(
        f'[host]\nid = "c"\ntag = "c4"\n[paths]\nsynced = "{shared_dir}"\n'
        f'synced_url = "{machines.pool_url}"\nlocal = "{folder}/local"\n'
        f'state_dir = "{folder}/state"\n',
        encoding="utf-8",
    )

    # Passing --synced with the same configured path keeps synced_url and fetches copy.
    assert cli_main(["init", "--host", str(config), "--synced", str(shared_dir)]) == 0
    assert (shared_dir / ".read-only-copy").is_file()
    assert (shared_dir / "v3" / "store.toml").is_file()

    # Default host.toml is also honored even when both --synced and --state-dir are passed.
    shared2 = folder / "shared2"
    config2 = folder / "host2.toml"
    config2.write_text(
        f'[host]\nid = "c2"\ntag = "c5"\n[paths]\nsynced = "{shared2}"\n'
        f'synced_url = "{machines.pool_url}"\nstate_dir = "{folder}/state2"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "agentkit.memory._cli_ops.default_host_config_path", lambda: config2
    )
    resolved = _resolve_store_args(
        argparse.Namespace(
            host=None,
            synced=shared2,
            local=None,
            state_dir=folder / "custom-st",
        )
    )
    assert resolved.synced_url == machines.pool_url
    assert cli_main(["init", "--synced", str(shared2)]) == 0
    assert (shared2 / ".read-only-copy").is_file()

    # Passing a different --synced path clears synced_url and creates an owned pool.
    other = folder / "other-owned"
    assert cli_main(["init", "--host", str(config), "--synced", str(other)]) == 0
    assert (other / "v3" / "store.toml").is_file()
    assert not (other / ".read-only-copy").exists()

    # Running init on a marked copy without a matching synced_url fails loud.
    monkeypatch.setattr(
        "agentkit.memory._cli_ops.default_host_config_path",
        lambda: folder / "missing-host.toml",
    )
    capsys.readouterr()
    assert cli_main(["init", "--synced", str(shared_dir)]) != 0
    assert "without paths.synced_url" in capsys.readouterr().err


def test_add_card_recovers_after_crash_between_append_and_receipt(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.memory._pool_server as pool_server_mod

    card = _card_payload("s-3g0xjr20091")
    client = StoreClient(machines.pool_url, machines.token)
    real_write = pool_server_mod.atomic_write_bytes
    crashed = {"done": False}

    def _crash_once(path: Path, data: bytes, **kwargs: Any) -> None:
        if path.parent.name == "received" and not crashed["done"]:
            crashed["done"] = True
            raise OSError("simulated crash before receipt write")
        real_write(path, data, **kwargs)

    monkeypatch.setattr(pool_server_mod, "atomic_write_bytes", _crash_once)
    with pytest.raises(StoreHttpError):
        client.request_json("POST", "/v1/pool/items", card)
    assert crashed["done"]
    host = machines.paths("host")
    assert machines.cards("host") == [card["item_id"]]
    receipt = host.state_dir / "received" / card["item_id"]
    assert not receipt.exists()

    # Retry recovers cleanly and writes the JSON receipt.
    client.request_json("POST", "/v1/pool/items", card)
    assert receipt.is_file()
    assert json.loads(receipt.read_text(encoding="utf-8")) == card

    # Subsequent retry is idempotent.
    client.request_json("POST", "/v1/pool/items", card)

    # A different card colliding with an unreceipted live item is rejected with 422.
    card2 = _card_payload("s-3g0xjr20092")
    assert host.layout.synced is not None
    append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        auto_commit=False,
        **card2,
    )
    colliding = {
        **card2,
        "summary": "A completely different card.",
        "body": "Different.",
    }
    with pytest.raises(StoreHttpError, match="needs its own host tag") as err:
        client.request_json("POST", "/v1/pool/items", colliding)
    assert err.value.status == 422


def test_git_sync_commit_init_and_compactor_refuse_read_only_copy(
    machines: Machines,
) -> None:
    remote = machines.paths("remote")
    assert remote.layout.synced is not None
    copy_root = remote.layout.synced

    bare = machines.root / "upstream.git"
    _run_git(machines.root, "init", "--bare", str(bare))
    _run_git(copy_root, "init")
    _run_git(copy_root, "config", "user.name", "test")
    _run_git(copy_root, "config", "user.email", "test@example.com")
    _run_git(copy_root, "add", "v3")
    _run_git(copy_root, "commit", "-m", "initial")
    branch = _run_git(copy_root, "rev-parse", "--abbrev-ref", "HEAD")
    _run_git(copy_root, "remote", "add", "origin", str(bare))
    _run_git(copy_root, "push", "-u", "origin", branch)
    head_before = _run_git(copy_root, "rev-parse", "HEAD")

    with pytest.raises(ValidationError, match="read-only copy"):
        sync_synced_pool(copy_root, state_dir=remote.state_dir, auto_push=True)
    with pytest.raises(ValidationError, match="read-only copy"):
        commit_v3_snapshot(copy_root, Pool.SYNCED, state_dir=remote.state_dir)
    with pytest.raises(ValidationError, match="read-only copy"):
        init_v3_pool(copy_root, Pool.SYNCED)
    with pytest.raises(ValidationError, match="read-only copy"):
        run_compactor(
            copy_root,
            None,
            pool=Pool.SYNCED,
            config=machines.config("remote"),
            state_dir=remote.state_dir,
            auto_push=True,
        )
    assert _run_git(copy_root, "rev-parse", "HEAD") == head_before


def test_add_card_handles_legacy_sha256_receipt_and_upgrades_to_json(
    machines: Machines,
) -> None:
    host = machines.paths("host")
    assert host.layout.synced is not None
    client = StoreClient(machines.pool_url, machines.token)

    card = _card_payload("s-3g0xjr20095")
    append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        auto_commit=False,
        **card,
    )
    legacy_digest = sha256(json.dumps(card, sort_keys=True).encode("utf-8")).hexdigest()
    receipt_dir = host.state_dir / "received"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt = receipt_dir / card["item_id"]
    receipt.write_bytes(legacy_digest.encode("ascii"))

    # Matching retry succeeds and upgrades receipt to JSON.
    client.request_json("POST", "/v1/pool/items", card)
    assert json.loads(receipt.read_text(encoding="utf-8")) == card

    # Colliding card against a legacy SHA-256 receipt returns 422 and keeps receipt.
    card2 = _card_payload("s-3g0xjr20096")
    receipt2 = receipt_dir / card2["item_id"]
    digest2 = sha256(json.dumps(card2, sort_keys=True).encode("utf-8")).hexdigest()
    receipt2.write_bytes(digest2.encode("ascii"))
    with pytest.raises(StoreHttpError, match="needs its own host tag") as err:
        client.request_json(
            "POST", "/v1/pool/items", {**card2, "summary": "Other summary"}
        )
    assert err.value.status == 422
    assert receipt2.read_text(encoding="ascii") == digest2

    # Corrupt receipt fails closed with 503.
    card3 = _card_payload("s-3g0xjr20097")
    (receipt_dir / card3["item_id"]).write_bytes(b"not-json-or-hex")
    with pytest.raises(StoreHttpError, match="corrupt receipt") as err3:
        client.request_json("POST", "/v1/pool/items", card3)
    assert err3.value.status == 503


def test_verify_requested_sources_survives_legacy_sha256_and_corrupt_receipts(
    machines: Machines,
) -> None:
    host = machines.paths("host")
    assert host.layout.synced is not None
    client = StoreClient(machines.pool_url, machines.token)

    id_legacy = "s-3g0xjr20081"
    id_corrupt = "s-3g0xjr20082"
    id_json = "s-3g0xjr20083"

    legacy_card = _card_payload(id_legacy)
    corrupt_card = _card_payload(id_corrupt)
    json_card = _card_payload(id_json)

    for card in (legacy_card, corrupt_card):
        append_item(
            host.layout.synced,
            Pool.SYNCED,
            state_dir=host.state_dir,
            auto_commit=False,
            **card,
        )
    receipt_dir = host.state_dir / "received"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    (receipt_dir / id_legacy).write_bytes(
        sha256(json.dumps(legacy_card, sort_keys=True).encode("utf-8"))
        .hexdigest()
        .encode("ascii")
    )
    (receipt_dir / id_corrupt).write_bytes(b"{broken-json")
    client.request_json("POST", "/v1/pool/items", json_card)

    text, unverified = verify_requested_sources(
        [id_legacy, id_corrupt, id_json],
        pool=Pool.SYNCED,
        synced=host.layout.synced,
        local=None,
        transcript_roots=[machines.root / "none"],
        repo_root=None,
        receipt_log=machines.root / "receipts.jsonl",
        state_dir=host.state_dir,
    )
    assert unverified == 3
    lines = dict(zip((id_legacy, id_corrupt, id_json), text.splitlines(), strict=True))
    assert "delete this card" not in lines[id_legacy]
    assert "delete this card" not in lines[id_corrupt]
    assert "delete this card" in lines[id_json]


def test_missing_failing_or_bad_pool_sync_program_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTKIT_MEMORY_POOL_SYNC_BIN", "/missing/pool-sync")
    with pytest.raises(AgentKitMemoryError, match="could not run"):
        decide_access(tmp_path, has_url=False, action="mutate_owned")

    monkeypatch.setenv("AGENTKIT_MEMORY_POOL_SYNC_BIN", "false")
    with pytest.raises(AgentKitMemoryError, match="failed with 1"):
        decide_access(tmp_path, has_url=False, action="mutate_owned")

    monkeypatch.setenv("AGENTKIT_MEMORY_POOL_SYNC_BIN", "true")
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        decide_access(tmp_path, has_url=False, action="mutate_owned")
