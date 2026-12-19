"""Unit tests for v3 host-namespaced Crockford base32 IDs and pool/file locking."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from agentkit.memory import (
    Pool,
    ValidationError,
    decode_base32,
    encode_base32,
    item_sort_key,
    mint_item_id,
    validate_channel_slug,
    validate_host_tag,
    validate_item_id,
)
from agentkit.memory._locks import atomic_write_bytes, pools_lock


def test_crockford_base32_roundtrip_and_exclusion() -> None:
    for val in (0, 1, 31, 32, 1023, 32**4 - 1):
        enc = encode_base32(val, 4)
        assert len(enc) == 4
        assert not any(ch in enc for ch in "ilou")
        assert decode_base32(enc) == val
    with pytest.raises(ValidationError):
        encode_base32(-1, 4)
    with pytest.raises(ValidationError):
        encode_base32(32**2, 2)
    with pytest.raises(ValidationError):
        decode_base32("0i00")


@pytest.mark.parametrize("good", ["a1", "1a", "zz", "h0", "v9"])
def test_validate_host_tag_accepts_valid(good: str) -> None:
    assert validate_host_tag(good) == good


@pytest.mark.parametrize(
    "bad", ["", "a", "abc", "12", "00", "A1", "ai", "al", "ao", "au"]
)
def test_validate_host_tag_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValidationError):
        validate_host_tag(bad)


@pytest.mark.parametrize("good", ["global", "agentkit-memory", "t3-code-2"])
def test_validate_channel_slug_accepts_valid(good: str) -> None:
    assert validate_channel_slug(good) == good


@pytest.mark.parametrize("bad", ["", "Global", "1abc", "a_b", "a" * 33, "../x"])
def test_validate_channel_slug_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValidationError):
        validate_channel_slug(bad)


def test_mint_item_id_zero_cross_host_collision_and_monotonic_across_clock_skew(
    tmp_path: Path,
) -> None:
    t0 = datetime.datetime(2026, 12, 13, 20, 15, 0, tzinfo=datetime.UTC).timestamp()
    state_a = tmp_path / "state-a"
    state_b = tmp_path / "state-b"

    id_a1 = mint_item_id(Pool.SYNCED, host_tag="a1", state_dir=state_a, now_epoch=t0)
    id_a2 = mint_item_id(Pool.SYNCED, host_tag="a1", state_dir=state_a, now_epoch=t0)
    id_b1 = mint_item_id(Pool.SYNCED, host_tag="b2", state_dir=state_b, now_epoch=t0)

    assert id_a1 != id_b1
    assert id_a1 < id_a2
    assert validate_item_id(id_a1, pool=Pool.SYNCED) == id_a1

    # Backward clock skew never regresses or reuses an earlier ID.
    id_a3 = mint_item_id(
        Pool.SYNCED, host_tag="a1", state_dir=state_a, now_epoch=t0 - 3600
    )
    assert id_a3 > id_a2

    # Advancing wall clock advances minute prefix and resets counter to 0000.
    id_a4 = mint_item_id(
        Pool.SYNCED, host_tag="a1", state_dir=state_a, now_epoch=t0 + 120
    )
    assert id_a4 > id_a3
    assert id_a4.endswith("0000")

    # Skipping colliding existing_ids still advances monotonically.
    next_expected = mint_item_id(
        Pool.LOCAL, host_tag="a1", state_dir=state_a, now_epoch=t0
    )
    assert next_expected.startswith("l-")
    id_l2 = mint_item_id(
        Pool.LOCAL,
        host_tag="a1",
        state_dir=state_a,
        now_epoch=t0,
        existing_ids={next_expected},
    )
    assert id_l2 > next_expected
    assert item_sort_key(id_a4) < item_sort_key(next_expected)


def test_create_only_os_link_prevents_overwrite_and_pools_lock_reentrant_order(
    tmp_path: Path,
) -> None:
    target = tmp_path / "item.md"
    atomic_write_bytes(target, b"first", tmp_dir=tmp_path / ".tmp", create_only=True)
    assert target.read_bytes() == b"first"
    with pytest.raises(FileExistsError):
        atomic_write_bytes(
            target, b"second", tmp_dir=tmp_path / ".tmp", create_only=True
        )
    assert target.read_bytes() == b"first"

    state = tmp_path / "state"
    with pools_lock(state, synced_mode="sh", local_mode="ex"):
        assert (state / "locks" / "apply-synced.lock").is_file()
        assert (state / "locks" / "apply-local.lock").is_file()
