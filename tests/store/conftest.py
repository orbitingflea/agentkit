from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from store_helpers import serve_in_thread

from agentkit.store import issue_token, serve


@pytest.fixture
def running_server(tmp_path: Path) -> Generator[dict[str, object]]:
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
    with serve_in_thread(server) as url:
        yield {
            "server": server,
            "url": url,
            "data_dir": data_dir,
            "tokens_path": tokens_path,
            "alice": alice,
            "bob": bob,
        }
