from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from agentkit.store import (
    StoreError,
    authenticate,
    issue_token,
    list_tokens,
    load_client_config,
    resolve_client_config,
    revoke_token,
    write_client_config,
)


def test_token_lifecycle_and_permissions(tmp_path: Path) -> None:
    tokens_path = tmp_path / "tokens.json"
    assert list_tokens(tokens_path) == []
    assert authenticate(tokens_path, "missing") is None

    alice = issue_token(tokens_path, "alice")
    bob = issue_token(tokens_path, "bob")

    assert alice != bob
    assert stat.S_IMODE(tokens_path.stat().st_mode) == 0o600
    assert list_tokens(tokens_path) == ["alice", "bob"]
    assert authenticate(tokens_path, alice) == "alice"
    assert authenticate(tokens_path, bob) == "bob"
    assert authenticate(tokens_path, "wrong") is None
    assert authenticate(tokens_path, "") is None

    raw = tokens_path.read_text(encoding="utf-8")
    assert alice not in raw
    assert bob not in raw

    rotated = issue_token(tokens_path, "alice")
    assert rotated != alice
    assert authenticate(tokens_path, alice) is None
    assert authenticate(tokens_path, rotated) == "alice"

    assert revoke_token(tokens_path, "alice") is True
    assert revoke_token(tokens_path, "alice") is False
    assert authenticate(tokens_path, rotated) is None
    assert list_tokens(tokens_path) == ["bob"]


def test_corrupt_token_file_raises_store_error(tmp_path: Path) -> None:
    tokens_path = tmp_path / "tokens.json"
    tokens_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(StoreError):
        authenticate(tokens_path, "any")

    tokens_path.write_text(json.dumps({"tokens": ["bad"]}), encoding="utf-8")
    with pytest.raises(StoreError):
        list_tokens(tokens_path)


def test_client_config_round_trip_and_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "client" / "store.json"
    write_client_config(cfg_path, "https://store.example.com/", "secret-token")
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600

    loaded = load_client_config(cfg_path)
    assert loaded.url == "https://store.example.com"
    assert loaded.token == "secret-token"

    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(cfg_path))
    assert resolve_client_config() == loaded

    other = tmp_path / "other.json"
    write_client_config(other, "http://127.0.0.1:8765", "other-token")
    assert resolve_client_config(other).token == "other-token"


def test_invalid_client_config_raises_store_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"url": "http://localhost"}), encoding="utf-8")
    with pytest.raises(StoreError):
        load_client_config(bad)


def test_concurrent_issue_token_preserves_all_entries(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tokens_path = tmp_path / "tokens.json"
    names = [f"worker-{i}" for i in range(16)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        tokens = list(pool.map(lambda n: issue_token(tokens_path, n), names))
    issued = dict(zip(names, tokens, strict=True))
    assert list_tokens(tokens_path) == sorted(names)
    for name, token in issued.items():
        assert authenticate(tokens_path, token) == name
