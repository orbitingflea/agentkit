from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import json
import random
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit._store_access import _client
from agentkit._store_access._delta import signature, write_delta
from agentkit.agent import FileSessionTarget
from agentkit.store import (
    StoreClient,
    StoreHttpError,
    StoreServer,
    upload_session,
    write_client_config,
)
from agentkit.store._native import sync_native
from agentkit.store._server import StoreRequestHandler

_OLD = random.Random(1).randbytes(1_000_000)
_NEW = _OLD[:400_000] + b"changed" + _OLD[400_100:] + b"appended"


class _Store:
    """A running store that records the encoding and size of every upload."""

    def __init__(self, running: dict[str, object]) -> None:
        server = running["server"]
        assert isinstance(server, StoreServer)
        server.max_bytes = 2_000_000
        self.server = server
        self.url = str(running["url"])
        self.token = str(running["alice"])
        self.other_token = str(running["bob"])
        self.client = StoreClient(self.url, self.token)
        self.uploads: list[tuple[str | None, int]] = []

    @property
    def encodings(self) -> list[str | None]:
        return [encoding for encoding, _ in self.uploads]


@pytest.fixture
def store(running_server: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> _Store:
    recorded = _Store(running_server)
    request_body = StoreRequestHandler.request_body

    def record(self: StoreRequestHandler, max_bytes: int | None):
        size = int(self.headers["Content-Length"])
        recorded.uploads.append((self.headers["Content-Encoding"], size))
        return request_body(self, max_bytes)

    monkeypatch.setattr(StoreRequestHandler, "request_body", record)
    return recorded


def _replace_bytes(client: StoreClient, artifact_id: str, path: Path) -> None:
    client.replace_bytes(artifact_id, path.read_bytes())


def _replace_file(client: StoreClient, artifact_id: str, path: Path) -> None:
    client.replace_file(artifact_id, path)


def _upsert_bytes(client: StoreClient, _: str, path: Path) -> None:
    client.upsert_bytes_by_aliases(["build:new", "build:one"], path.read_bytes())


def _upsert_open_file(client: StoreClient, _: str, path: Path) -> None:
    padded = path.with_name("padded")
    padded.write_bytes(b"skipped" + path.read_bytes())
    with padded.open("rb") as handle:
        handle.seek(len(b"skipped"))
        client.upsert_file_by_aliases(["build:one"], handle)


@pytest.mark.parametrize(
    "update", [_replace_bytes, _replace_file, _upsert_bytes, _upsert_open_file]
)
@pytest.mark.parametrize("new", [_NEW, _OLD, b""])
def test_an_update_sends_only_the_changes(
    store: _Store,
    tmp_path: Path,
    update: Callable[[StoreClient, str, Path], None],
    new: bytes,
) -> None:
    created = store.client.upsert_bytes_by_aliases(["build:one"], _OLD)
    source = tmp_path / "new"
    source.write_bytes(new)
    update(store.client, created.artifact_id, source)

    assert store.encodings == ["gzip", "rdiff, gzip"]
    assert store.uploads[1][1] < 20_000
    artifact = store.client.resolve_alias("build:one")
    assert artifact.artifact_id == created.artifact_id
    assert artifact.sha256 == hashlib.sha256(new).hexdigest()
    assert store.client.download_bytes(created.artifact_id) == new
    assert list(store.server.store.tmp_dir.iterdir()) == []


def test_session_uploads_send_only_the_changes(
    store: _Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "client.json"
    write_client_config(config, store.url, store.token)
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(config))
    session_id = "12345678-1234-1234-1234-123456789abc"
    root = tmp_path / "projects"
    session = root / "project" / f"{session_id}.jsonl"
    session.parent.mkdir(parents=True)
    line = json.dumps({"type": "user", "text": _OLD[:300_000].hex()}) + "\n"
    session.write_text(line)
    target = FileSessionTarget(path=str(session))

    sync_native(config, [root])
    upload_session(target)
    with session.open("a") as handle:
        handle.write('{"type": "user", "text": "more"}\n')
    sync_native(config, [root])
    upload_session(target)

    assert store.encodings == ["gzip"] * 2 + ["rdiff, gzip"] * 2
    assert max(size for _, size in store.uploads[2:]) < 20_000
    trace = store.client.download_bytes_by_alias(f"native-trace:{session_id}")
    assert trace == session.read_bytes()


def test_a_version_that_changed_after_the_signature_gives_a_full_upload(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = _OLD[::-1]
    store.client.upsert_bytes_by_aliases(["build:one"], _OLD)
    local = store.server.store

    def replace_then_write_delta(*args) -> str:
        with local.stage_upload(io.BytesIO(other).read) as staged:
            local.upsert_by_aliases("alice", "text/plain", staged, ["build:one"])
        return write_delta(*args)

    monkeypatch.setattr(_client, "write_delta", replace_then_write_delta)
    store.client.upsert_bytes_by_aliases(["build:one"], _NEW)

    assert store.encodings == ["gzip", "rdiff, gzip", "gzip"]
    assert store.client.download_bytes_by_alias("build:one") == _NEW


def test_an_update_without_a_local_old_version_is_a_full_upload(store: _Store) -> None:
    created = store.client.upload_bytes(_OLD)
    store.server.store.blob_path(created.sha256).unlink()
    store.client.replace_bytes(created.artifact_id, _NEW)

    assert store.encodings == ["gzip", "gzip"]
    assert store.client.download_bytes(created.artifact_id) == _NEW


def test_an_update_fits_if_only_its_changes_are_over_the_limit(store: _Store) -> None:
    created = store.client.upload_bytes(_OLD)
    new = b"other" * 200_000
    store.server.max_bytes = len(new)
    store.client.replace_bytes(created.artifact_id, new)

    assert store.encodings == ["gzip", "rdiff, gzip", "gzip"]
    assert store.client.download_bytes(created.artifact_id) == new


def test_an_update_from_a_machine_without_rdiff_is_a_full_upload(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = store.client.upload_bytes(_OLD)
    monkeypatch.setattr(_client, "can_delta", lambda: False)
    store.client.replace_bytes(created.artifact_id, _NEW)

    assert store.encodings == ["gzip", "gzip"]
    assert store.client.download_bytes(created.artifact_id) == _NEW


def test_changes_cannot_replace_the_artifact_of_another_owner(store: _Store) -> None:
    store.client.upsert_bytes_by_aliases(["build:one"], _OLD)
    other = StoreClient(store.url, store.other_token)
    with pytest.raises(StoreHttpError) as error:
        other.upsert_bytes_by_aliases(["build:one"], _NEW)

    assert error.value.status == 403
    assert store.client.download_bytes_by_alias("build:one") == _OLD


def _delta(old: bytes, new: bytes) -> bytes:
    with tempfile.TemporaryFile() as old_file, tempfile.TemporaryFile() as delta_file:
        old_file.write(old)
        old_file.flush()
        write_delta(signature(old_file), io.BytesIO(new), delta_file)
        delta_file.seek(0)
        return delta_file.read()


@pytest.mark.parametrize(
    ("make_delta", "declared", "expected"),
    [
        (lambda: _delta(_OLD, _NEW), _OLD, 422),
        (lambda: _delta(_OLD, _NEW)[:-1], _OLD, 422),
        (lambda: b"not a delta", _NEW, 422),
        (lambda: b"", _NEW, 422),
        (lambda: _delta(_OLD, _OLD * 3), _OLD * 3, 413),
    ],
)
def test_the_old_version_stays_if_the_changes_do_not_give_the_declared_content(
    store: _Store, make_delta: Callable[[], bytes], declared: bytes, expected: int
) -> None:
    created = store.client.upload_bytes(_OLD)
    conn = http.client.HTTPConnection("127.0.0.1", store.server.server_port, timeout=5)
    headers = {
        "Authorization": f"Bearer {store.token}",
        "Content-Encoding": "rdiff, gzip",
        "Content-SHA256": hashlib.sha256(declared).hexdigest(),
    }
    path = f"/v1/artifacts/{created.artifact_id}"
    conn.request("PUT", path, body=gzip.compress(make_delta()), headers=headers)
    response = conn.getresponse()
    response.read()
    conn.close()

    assert response.status == expected
    assert store.client.download_bytes(created.artifact_id) == _OLD
    assert list(store.server.store.tmp_dir.iterdir()) == []
