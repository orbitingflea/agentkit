from __future__ import annotations

import contextlib
import http.client
import subprocess
import sys
import threading
from collections.abc import Generator, Iterable, Mapping
from http.server import HTTPServer


@contextlib.contextmanager
def serve_in_thread(server: HTTPServer) -> Generator[str]:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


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
