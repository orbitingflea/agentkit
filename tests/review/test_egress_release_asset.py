"""Tests for release asset uploads that are too large to inspect in full."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import http.client
import http.server
import io
import json
import os
import random
import shutil
import subprocess
import tarfile
import tempfile
import threading
import zipfile
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from egress_support import INLINE_CHECK, ask_once, leak_runner

from agentkit.review._egress import UpstreamRequest, UpstreamResponse
from agentkit.review._egress.http_wire import SpooledBody, default_https_forwarder

MEMORY_LIMIT = 64 * 1024
ASSET_PATH = "/repos/acme/app/releases/42/assets"
UPLOADS_HOST = "uploads.github.com"
needs_zstd = pytest.mark.skipif(shutil.which("zstd") is None, reason="needs zstd")


def _noise(size: int) -> bytes:
    return random.Random(7).randbytes(size)


def _tar(names: list[str]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = MEMORY_LIMIT
            tar.addfile(info, io.BytesIO(_noise(MEMORY_LIMIT)))
    return out.getvalue()


def _archive(archive_format: str, names: list[str]) -> bytes:
    if archive_format == "zip":
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as archive:
            for name in names:
                archive.writestr(name, _noise(MEMORY_LIMIT))
        return out.getvalue()
    if archive_format == "tar.zst":
        return subprocess.run(
            ["zstd", "-qc"], input=_tar(names), capture_output=True, check=True
        ).stdout
    data = _tar(names)
    return gzip.compress(data) if archive_format == "tar.gz" else data


class _Upstream:
    """Forwarder that copies each streamed body and answers 201."""

    def __init__(self) -> None:
        self.requests: list[UpstreamRequest] = []
        self.bodies: list[bytes] = []

    def __call__(self, req: UpstreamRequest) -> UpstreamResponse:
        self.requests.append(req)
        if isinstance(req.body, SpooledBody):
            req.body.file.seek(0)
            self.bodies.append(req.body.file.read())
        else:
            self.bodies.append(req.body)
        return UpstreamResponse(
            201, "Created", (("Content-Type", "application/json"),), b'{"id": 1}'
        )


def _upload(
    host_config_writer: Any,
    data: bytes | Iterator[bytes],
    *,
    path: str = f"{ASSET_PATH}?name=app.bin",
    **options: Any,
) -> tuple[int, str, _Upstream, list[str]]:
    upstream = _Upstream()
    prompts: list[str] = []
    options.setdefault("max_body_bytes", MEMORY_LIMIT)
    options.setdefault("forwarder", upstream)
    options.setdefault("headers", {"Content-Type": "application/octet-stream"})
    resp, reply = ask_once(
        host_config_writer.privacy(extra_toml=INLINE_CHECK),
        "POST",
        path,
        host=UPLOADS_HOST,
        body=data,
        runner_override={"fake": leak_runner(prompts)},
        **options,
    )
    return resp.status, reply.decode("utf-8"), upstream, prompts


def _asset_in(prompt: str) -> dict[str, Any]:
    start = prompt.index('"release_asset": ') + len('"release_asset": ')
    return json.JSONDecoder().raw_decode(prompt[start:])[0]


@pytest.mark.parametrize("chunked", [False, True])
def test_large_asset_is_checked_by_metadata_and_streamed_unchanged(
    host_config_writer: Any, chunked: bool
) -> None:
    data = b"SECRET_LEAK" + _noise(3 * MEMORY_LIMIT)
    status, _, upstream, prompts = _upload(
        host_config_writer, iter([data]) if chunked else data
    )

    assert status == 201
    assert upstream.bodies == [data]
    body = upstream.requests[0].body
    assert isinstance(body, SpooledBody) and body.file.closed
    (prompt,) = prompts
    assert "SECRET_LEAK" not in prompt and "app.bin" in prompt
    assert _asset_in(prompt) == {
        "content_type": "application/octet-stream",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
    }


@pytest.mark.parametrize(
    "archive_format",
    ["tar", "tar.gz", pytest.param("tar.zst", marks=needs_zstd), "zip"],
)
def test_archive_member_names_reach_the_check(
    host_config_writer: Any, archive_format: str
) -> None:
    clean = _archive(archive_format, ["app/bin", "app/README"])
    status, _, upstream, prompts = _upload(host_config_writer, clean)
    assert status == 201 and upstream.bodies == [clean]
    assert _asset_in(prompts[0])["archive"] == {
        "format": archive_format,
        "members": ["app/bin", "app/README"],
        "members_complete": True,
    }

    leaky = _archive(archive_format, ["app/bin", "app/SECRET_LEAK"])
    status, reply, upstream, _ = _upload(host_config_writer, leaky)
    assert status == 403 and "Blocked by privacy gate" in reply
    assert upstream.requests == []


def test_incomplete_member_listing_is_reported(host_config_writer: Any) -> None:
    many = io.BytesIO()
    with zipfile.ZipFile(many, "w") as archive:
        for number in range(2000):
            archive.writestr(f"{number:04}-{'n' * 95}", b"")
    damaged = _archive("tar.gz", ["first", "second"])[: MEMORY_LIMIT + 4096]

    for data, first in ((many.getvalue(), "0000-"), (damaged, "first")):
        status, _, _, prompts = _upload(host_config_writer, data)
        listing = _asset_in(prompts[0])["archive"]
        assert status == 201 and listing["members"][0].startswith(first)
        assert listing["members_complete"] is False
        assert sum(map(len, listing["members"])) <= 128 * 1024


def test_missing_zstd_blocks_with_a_clear_message(
    host_config_writer: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    data = b"\x28\xb5\x2f\xfd" + _noise(2 * MEMORY_LIMIT)
    status, reply, upstream, _ = _upload(host_config_writer, data)
    assert status == 403 and "needs `zstd` on PATH" in reply
    assert upstream.requests == []


def test_small_asset_keeps_full_body_inspection(host_config_writer: Any) -> None:
    data = b"SECRET_LEAK".ljust(MEMORY_LIMIT, b".")
    status, _, upstream, prompts = _upload(host_config_writer, data)
    assert status == 403 and "SECRET_LEAK" in prompts[0]
    assert upstream.requests == []


@pytest.mark.parametrize(
    "path", ["/repos/acme/app/git/blobs", "/repos/acme/app/releases/42"]
)
def test_other_large_writes_still_get_413(host_config_writer: Any, path: str) -> None:
    status, _, upstream, prompts = _upload(
        host_config_writer, _noise(MEMORY_LIMIT + 1), path=path
    )
    assert status == 413 and upstream.requests == [] and prompts == []


def test_asset_above_the_github_limit_gets_413(host_config_writer: Any) -> None:
    status, reply, _, _ = _upload(
        host_config_writer, b"", headers={"Content-Length": str(2 * 1024**3 + 1)}
    )
    assert status == 413 and str(2 * 1024**3) in reply


def test_encoded_large_asset_is_refused(host_config_writer: Any) -> None:
    status, reply, upstream, _ = _upload(
        host_config_writer,
        _noise(2 * MEMORY_LIMIT),
        headers={"Content-Encoding": "gzip"},
    )
    assert status == 403 and "Content-Encoding" in reply
    assert upstream.requests == []


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_full_disk_gives_507(
    host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        tempfile, "TemporaryFile", lambda **_kw: io.FileIO("/dev/full", "r+")
    )
    status, reply, upstream, _ = _upload(host_config_writer, _noise(2 * MEMORY_LIMIT))
    assert status == 507 and "disk space" in reply
    assert upstream.requests == []


@contextlib.contextmanager
def _local_github(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[list[tuple[str | None, bytes]], None, None]:
    received: list[tuple[str | None, bytes]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = self.headers["Content-Length"]
            received.append((length, self.rfile.read(int(length))))
            self.send_response(201)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), _Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setattr(
            http.client,
            "HTTPSConnection",
            lambda _host, _port, *, timeout, context: http.client.HTTPConnection(
                "127.0.0.1", server.server_address[1], timeout=timeout
            ),
        )
        try:
            yield received
        finally:
            server.shutdown()
            thread.join(timeout=5.0)


def test_default_limit_streams_20_mib_through_the_real_forwarder(
    host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _noise(20 * 1024 * 1024)
    with _local_github(monkeypatch) as received:
        status, reply, _, _ = _upload(
            host_config_writer,
            data,
            max_body_bytes=16 * 1024 * 1024,
            forwarder=default_https_forwarder,
        )
    assert status == 201 and reply == "{}"
    assert received == [(str(len(data)), data)]


def test_early_upstream_rejection_is_still_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = Mock()
    connection.endheaders.side_effect = BrokenPipeError
    connection.getresponse.return_value = Mock(
        status=422, reason="Unprocessable", getheaders=list
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", Mock(return_value=connection))
    body = SpooledBody(io.FileIO(os.devnull), 1, "")
    with contextlib.closing(body):
        resp = default_https_forwarder(
            UpstreamRequest("POST", UPLOADS_HOST, ASSET_PATH, (), body)
        )
    assert resp.status == 422
