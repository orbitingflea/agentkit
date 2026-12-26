from __future__ import annotations

import contextlib
import http.client
import io
import subprocess
import sys
import threading
from collections.abc import Generator, Iterable, Mapping, Sequence
from http.server import HTTPServer

from agentkit.store import Artifact, LocalStore
from agentkit.store._storage import StagedBlob


@contextlib.contextmanager
def serve_in_thread(server: HTTPServer) -> Generator[str]:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    formatted_host = f"[{host}]" if ":" in str(host) else str(host)
    try:
        yield f"http://{formatted_host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def stage_bytes(
    store: LocalStore, data: bytes
) -> contextlib.AbstractContextManager[StagedBlob]:
    return store.stage_upload(io.BytesIO(data).read)


def create_bytes(
    store: LocalStore,
    owner: str,
    data: bytes,
    *,
    content_type: str = "text/plain",
) -> Artifact:
    with stage_bytes(store, data) as staged:
        return store.create_artifact(owner, content_type, staged)


def upsert_bytes(
    store: LocalStore,
    owner: str,
    data: bytes,
    aliases: Sequence[str],
    *,
    content_type: str = "text/plain",
    if_content_type: str | None = None,
    move_aliases: Sequence[str] = (),
) -> Artifact:
    with stage_bytes(store, data) as staged:
        return store.upsert_by_aliases(
            owner,
            content_type,
            staged,
            aliases,
            if_content_type=if_content_type,
            move_aliases=move_aliases,
        )


def run_store_cli(
    env: Mapping[str, str],
    *args: str,
    code: int = 0,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "agentkit", "store", *args],
        env=env,
        input=stdin,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == code, proc.stdout + proc.stderr
    return proc


def raw_request(
    host: str,
    port: int,
    method: str,
    path: str,
    headers: Iterable[tuple[str, str]] = (),
    body: bytes = b"",
    *,
    shutdown_write: bool = False,
) -> int:
    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        conn.putrequest(method, path)
        for key, value in headers:
            conn.putheader(key, value)
        conn.endheaders()
        if body:
            conn.send(body)
        if shutdown_write:
            assert conn.sock is not None
            conn.sock.shutdown(1)
        return conn.getresponse().status
    finally:
        conn.close()
