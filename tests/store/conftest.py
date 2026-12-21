from __future__ import annotations

import threading
from pathlib import Path

import pytest

from agentkit.store import issue_token, serve


@pytest.fixture
def running_server(tmp_path: Path):
    tokens_path = tmp_path / "tokens.json"
    data_dir = tmp_path / "data"
    alice = issue_token(tokens_path, "alice")
    bob = issue_token(tokens_path, "bob")
    server = serve(
        data_dir=data_dir,
        tokens_path=tokens_path,
        host="127.0.0.1",
        port=0,
        max_bytes=1024,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}"
    try:
        yield {
            "server": server,
            "url": url,
            "data_dir": data_dir,
            "tokens_path": tokens_path,
            "alice": alice,
            "bob": bob,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
