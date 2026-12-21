from __future__ import annotations

import shutil
import sys
import threading
from pathlib import Path

import pytest

from agentkit.store import issue_token, serve

_FAKE_RCLONE = """#!{python}
import json
import shutil
import sys
from pathlib import Path

args = sys.argv[1:]
if args[:3] == ["lsjson", "-R", "--files-only"]:
    root = Path(args[3])
    if not root.exists():
        print("directory not found", file=sys.stderr)
        sys.exit(3)
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            entries.append(
                {{
                    "Path": path.relative_to(root).as_posix(),
                    "Name": path.name,
                    "Size": path.stat().st_size,
                    "IsDir": False,
                }}
            )
    print(json.dumps(entries))
    sys.exit(0)
if args[:1] == ["copyto"] and len(args) == 3:
    src = Path(args[1])
    dst = Path(args[2])
    if not src.is_file():
        print(f"not found: {{src}}", file=sys.stderr)
        sys.exit(1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    sys.exit(0)
print(f"unsupported args: {{args}}", file=sys.stderr)
sys.exit(1)
"""


@pytest.fixture
def rclone_bin(tmp_path: Path) -> str:
    installed = shutil.which("rclone")
    if installed is not None:
        return installed
    script = tmp_path / "bin" / "rclone"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(_FAKE_RCLONE.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)
    return str(script)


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
