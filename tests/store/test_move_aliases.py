from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from store_helpers import raw_request

from agentkit.store import Artifact, LocalStore, StoreClient, StoreHttpError


@pytest.fixture
def clients(running_server: dict[str, object]) -> tuple[StoreClient, StoreClient]:
    url = str(running_server["url"])
    return StoreClient(url, str(running_server["alice"])), StoreClient(
        url, str(running_server["bob"])
    )


def test_transfer_to_new_target_preserves_previous_history(
    clients: tuple[StoreClient, StoreClient],
) -> None:
    owner, reader = clients
    first = owner.upsert_bytes_by_aliases(
        ["session:1", "origin:a"], b"first", move_aliases=["room:r", "label:latest"]
    )
    assert reader.resolve_alias("room:r") == first
    second = owner.upsert_bytes_by_aliases(
        ["session:2"], b"second", move_aliases=["room:r"]
    )
    assert second.artifact_id != first.artifact_id
    assert second.aliases == ("room:r", "session:2")
    assert reader.resolve_alias("room:r") == second
    old = reader.resolve_alias("session:1")
    assert old.artifact_id == first.artifact_id
    assert old.aliases == ("label:latest", "origin:a", "session:1")
    assert reader.download_bytes(first.artifact_id) == b"first"

    edited = owner.upsert_bytes_by_aliases(["origin:a"], b"edited")
    assert edited.artifact_id == first.artifact_id
    assert reader.download_bytes_by_alias("session:1") == b"edited"
    assert reader.download_bytes_by_alias("room:r") == b"second"
    assert reader.download_bytes_by_alias("label:latest") == b"edited"


def test_move_to_existing_artifact_and_repeat_with_deduplicated_aliases(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    owner, reader = clients
    one = owner.upsert_bytes_by_aliases(["doc:a", "label:a"], b"a")
    two = owner.upsert_bytes_by_aliases(["doc:b", "label:b"], b"b")
    target = owner.upsert_bytes_by_aliases(["doc:c"], b"c")
    path = tmp_path / "new"
    path.write_bytes(b"new")
    for _ in range(2):
        moved = owner.upsert_file_by_aliases(
            ["doc:c", "doc:d"],
            path,
            move_aliases=["label:b", "label:a", "label:b", "label:c"],
        )
        assert moved.artifact_id == target.artifact_id
        assert moved.aliases == ("doc:c", "doc:d", "label:a", "label:b", "label:c")
    for alias in moved.aliases:
        assert reader.download_bytes_by_alias(alias) == b"new"
    assert reader.download_bytes(one.artifact_id) == b"a"
    assert reader.download_bytes(two.artifact_id) == b"b"


def test_failed_transfer_does_not_modify_any_record(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    alice, bob = clients
    source = alice.upsert_bytes_by_aliases(["doc:a", "label:one"], b"original")
    target = alice.upsert_bytes_by_aliases(
        ["doc:b"], b"target", content_type="text/plain"
    )
    other = bob.upsert_bytes_by_aliases(["doc:x", "label:other"], b"other")
    path = tmp_path / "update"
    path.write_bytes(b"changed")
    from agentkit._store_access._types import _MAX_ALIASES_PER_CALL

    for aliases, moves, status in (
        ([], ["label:one"], 400),
        (["doc:b"], ["doc:b"], 400),
        (["doc:b"], ["invalid"], 400),
        (["doc:b"], ["label:one"] * _MAX_ALIASES_PER_CALL, 400),
        (["doc:b", "doc:a"], ["label:one"], 409),
        (["doc:b"], ["label:one", "label:other"], 403),
        (["doc:x"], ["label:one"], 403),
        (["doc:b"], ["label:one"], 412),
    ):
        with pytest.raises(StoreHttpError) as exc:
            alice.upsert_file_by_aliases(
                aliases, path, if_content_type="image/png", move_aliases=moves
            )
        assert exc.value.status == status
    for artifact, body in (
        (source, b"original"),
        (target, b"target"),
        (other, b"other"),
    ):
        for alias in artifact.aliases:
            assert bob.resolve_alias(alias) == artifact
        assert bob.download_bytes(artifact.artifact_id) == body


def test_failure_inside_commit_rolls_back_both_label_and_data(
    clients: tuple[StoreClient, StoreClient], running_server: dict[str, object]
) -> None:
    alice, reader = clients
    source = alice.upsert_bytes_by_aliases(["doc:a", "label:a"], b"original")
    target = alice.upsert_bytes_by_aliases(["doc:b"], b"before")
    db = Path(str(running_server["data_dir"])) / "catalog.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("""
            CREATE TRIGGER stop_transfer AFTER UPDATE OF artifact_id ON artifact_aliases
            BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END
        """)
    with pytest.raises(StoreHttpError) as exc:
        alice.upsert_bytes_by_aliases(
            ["doc:b", "doc:new"], b"after", move_aliases=["label:a"]
        )
    assert exc.value.status == 500
    assert reader.resolve_alias("label:a") == source
    assert reader.resolve_alias("doc:b") == target
    assert reader.download_bytes(target.artifact_id) == b"before"
    with pytest.raises(StoreHttpError, match="404"):
        reader.resolve_alias("doc:new")


def test_concurrent_publishers_preserve_their_own_bytes(
    clients: tuple[StoreClient, StoreClient],
) -> None:
    owner, reader = clients
    barrier = threading.Barrier(2, timeout=5)

    def publish(name: str) -> Artifact:
        barrier.wait()
        return owner.upsert_bytes_by_aliases(
            [f"doc:{name}"], name.encode(), move_aliases=["label:current"]
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(publish, ("a", "b"))
    assert a.artifact_id != b.artifact_id
    current = reader.resolve_alias("label:current")
    assert current.artifact_id in (a.artifact_id, b.artifact_id)
    for name, saved in (("a", a), ("b", b)):
        artifact = reader.resolve_alias(f"doc:{name}")
        assert artifact.artifact_id == saved.artifact_id
        assert ("label:current" in artifact.aliases) == (artifact == current)
        assert reader.download_bytes(artifact.artifact_id) == name.encode()


def test_get_cannot_transfer_an_alias(running_server: dict[str, object]) -> None:
    url = urlsplit(str(running_server["url"]))
    assert url.hostname is not None and url.port is not None
    assert (
        raw_request(
            url.hostname,
            url.port,
            "GET",
            "/v1/aliases?alias=doc:a&move_alias=label:b",
            [("Authorization", f"Bearer {running_server['alice']}")],
        )
        == 400
    )


def test_moving_the_last_name_preserves_id_only_access(
    clients: tuple[StoreClient, StoreClient],
) -> None:
    owner, reader = clients
    old = owner.upsert_bytes_by_aliases(["tag:latest"], b"v1")
    new = owner.upsert_bytes_by_aliases(
        ["version:2"], b"v2", move_aliases=["tag:latest"]
    )
    assert new.artifact_id != old.artifact_id
    assert reader.download_bytes(old.artifact_id) == b"v1"
    assert reader.download_bytes_by_alias("tag:latest") == b"v2"
    restored = owner.bind_aliases(old.artifact_id, ["version:1"])
    assert restored.aliases == ("version:1",)


def test_lookup_sees_one_snapshot_during_transfer(
    clients: tuple[StoreClient, StoreClient],
    running_server: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer, reader = clients
    original = writer.upsert_bytes_by_aliases(["doc:one", "label:current"], b"first")
    lookup = LocalStore(Path(str(running_server["data_dir"])))
    fetch = lookup._fetch_artifact

    def transfer_before_metadata(
        conn: sqlite3.Connection, artifact_id: str
    ) -> Artifact | None:
        writer.upsert_bytes_by_aliases(
            ["doc:two"], b"second", move_aliases=["label:current"]
        )
        return fetch(conn, artifact_id)

    monkeypatch.setattr(lookup, "_fetch_artifact", transfer_before_metadata)
    assert lookup.get_artifact_by_alias("label:current") == original
    assert reader.download_bytes_by_alias("label:current") == b"second"


def test_file_write_precondition_applies_only_to_existing_owned_artifacts(
    clients: tuple[StoreClient, StoreClient], tmp_path: Path
) -> None:
    alice, bob = clients
    path = tmp_path / "payload"
    path.write_bytes(b"one")
    aliases = [f"doc:{i}" for i in range(512)]
    first = alice.upsert_file_by_aliases(
        aliases, path, content_type="text/plain", if_content_type="text/plain"
    )
    assert set(first.aliases) == set(aliases)
    assert bob.resolve_alias(aliases[-1]) == first
    path.write_bytes(b"two")
    for client, status in ((bob, 403), (alice, 412)):
        with pytest.raises(StoreHttpError) as caught:
            client.upsert_file_by_aliases(
                ["doc:1", "doc:extra"], path, if_content_type="text/html"
            )
        assert caught.value.status == status
    assert alice.resolve_alias("doc:1") == first
    assert alice.download_bytes(first.artifact_id) == b"one"
    with pytest.raises(StoreHttpError, match="404"):
        alice.resolve_alias("doc:extra")
    second = alice.upsert_file_by_aliases(
        ["doc:1"], path, content_type="text/html", if_content_type="text/plain"
    )
    assert second.artifact_id == first.artifact_id
    assert second.content_type == "text/html"
    last = alice.upsert_file_by_aliases(["doc:1"], path, content_type="text/plain")
    assert last.content_type == "text/plain"
