from __future__ import annotations

import os
from pathlib import Path

import pytest
from store_helpers import create_bytes, upsert_bytes

from agentkit.store import ArtifactNotFoundError, LocalStore, StoreError
from agentkit.store import _export as store_export


def test_export_copies_empty_multichunk_and_smaller_artifacts(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    large_size = store_export._COPY_BUFFER_BYTES * 2 + 137
    large_payload = (bytes(range(251)) * (large_size // 251 + 1))[:large_size]
    payloads = {
        create_bytes(store, "alice", b"").artifact_id: b"",
        create_bytes(store, "alice", large_payload).artifact_id: large_payload,
        create_bytes(
            store, "alice", b"tail-after-large"
        ).artifact_id: b"tail-after-large",
    }
    exported: dict[str, bytes] = {}
    for batch in store.export():
        for path in batch.iterdir():
            exported[path.name] = path.read_bytes()
    assert exported == payloads
    assert list(store.tmp_dir.iterdir()) == []


def test_export_single_pass_does_not_reopen_exported_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path / "data")
    artifact = create_bytes(store, "alice", b"single-pass-payload" * 2048)
    opened: list[tuple[Path, str]] = []
    real_open = Path.open

    def tracking_open(self: Path, mode: str = "r", *args, **kwargs):
        opened.append((self, mode))
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracking_open)
    for batch in store.export():
        copy_modes = [
            mode for path, mode in opened if path.name == artifact.artifact_id
        ]
        blob_modes = [mode for path, mode in opened if path.name == artifact.sha256]
        assert copy_modes == ["wb"]
        assert blob_modes == ["rb"]
        assert (batch / artifact.artifact_id).read_bytes() == (
            b"single-pass-payload" * 2048
        )


def test_export_detects_corrupted_blob_and_cleans_up_tmp(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    artifact = create_bytes(store, "alice", b"good-bytes" * 1024)
    blob = store.blob_path(artifact.sha256)
    blob.write_bytes(b"corrupted!" * 1024)

    with pytest.raises(
        StoreError, match=f"blob integrity mismatch for {artifact.sha256}"
    ):
        next(store.export())
    assert list(store.tmp_dir.iterdir()) == []


def test_export_detects_truncated_blob_and_missing_local_blob(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    first = create_bytes(store, "alice", b"x" * (store_export._COPY_BUFFER_BYTES + 64))
    store.blob_path(first.sha256).write_bytes(b"x" * 16)
    with pytest.raises(StoreError, match=f"blob integrity mismatch for {first.sha256}"):
        next(store.export([first.artifact_id]))
    assert list(store.tmp_dir.iterdir()) == []

    second = create_bytes(store, "alice", b"ephemeral")
    store.blob_path(second.sha256).unlink()
    with pytest.raises(StoreError, match=f"local blob not found: {second.sha256}"):
        next(store.export([second.artifact_id]))
    assert list(store.tmp_dir.iterdir()) == []

    with pytest.raises(ArtifactNotFoundError, match="missing-id"):
        next(store.export(["missing-id"]))


def test_export_produces_independent_copies_for_store_and_duplicate_blobs(
    tmp_path: Path,
) -> None:
    store = LocalStore(tmp_path / "data")
    payload = b"shared-content-across-artifacts" * 512
    first = create_bytes(store, "alice", payload)
    second = create_bytes(store, "bob", payload)
    assert first.sha256 == second.sha256
    blob = store.blob_path(first.sha256)
    blob_stat = os.stat(blob)

    for batch in store.export():
        first_copy = batch / first.artifact_id
        second_copy = batch / second.artifact_id
        first_stat = os.stat(first_copy)
        second_stat = os.stat(second_copy)
        assert first_stat.st_nlink == 1
        assert second_stat.st_nlink == 1
        assert first_stat.st_ino != blob_stat.st_ino
        assert second_stat.st_ino != blob_stat.st_ino
        assert first_stat.st_ino != second_stat.st_ino

        first_copy.write_bytes(b"mutated-by-caller")
        assert second_copy.read_bytes() == payload
        assert blob.read_bytes() == payload


def test_export_reflects_concurrent_replacement_between_batches(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "data")
    expected: dict[str, bytes] = {}
    aliases: dict[str, str] = {}
    for idx in range(4):
        alias = f"export:{idx}"
        data = bytes([idx + 1]) * 40
        artifact = upsert_bytes(store, "alice", data, [alias])
        expected[artifact.artifact_id] = data
        aliases[artifact.artifact_id] = alias

    exported: dict[str, bytes] = {}
    batch_sizes: list[int] = []
    for batch in store.export(batch_bytes=100):
        files = list(batch.iterdir())
        batch_sizes.append(sum(path.stat().st_size for path in files))
        for path in files:
            exported[path.name] = path.read_bytes()
        if len(batch_sizes) == 1:
            for artifact_id in sorted(expected.keys() - exported.keys()):
                replacement = b"r" * 70
                upsert_bytes(store, "alice", replacement, [aliases[artifact_id]])
                expected[artifact_id] = replacement

    assert exported == expected
    assert batch_sizes == [80, 70, 70]
    assert list(store.tmp_dir.iterdir()) == []
