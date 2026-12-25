from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable
from functools import cache
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingTCPServer
from threading import Thread
from typing import Any

import pytest

from agentkit.agent._proc import ProcOutcome

_PROGRAM = """#!{python} -IS
import json, socket, sys
with socket.create_connection(("127.0.0.1", {port})) as link, link.makefile("rw") as file:
    file.write(json.dumps(["t3", *sys.argv[1:]]) + "\\n")
    file.flush()
    code, out, err = json.loads(file.readline())
sys.stdout.buffer.write(out.encode("latin-1"))
sys.stderr.buffer.write(err.encode("latin-1"))
sys.exit(code)
"""
_TIMED_OUT = 137
_NOT_FOUND = 127


class _Handler(StreamRequestHandler):
    def handle(self) -> None:
        command = json.loads(self.rfile.readline())
        try:
            outcome = _server().answer(command)
        except FileNotFoundError as exc:
            outcome = ProcOutcome(_NOT_FOUND, b"", str(exc).encode(), False, False)
        code = _TIMED_OUT if outcome.timed_out else outcome.returncode
        out, err = outcome.stdout.decode("latin-1"), outcome.stderr.decode("latin-1")
        self.wfile.write(json.dumps([code, out, err]).encode() + b"\n")


class _Server(ThreadingTCPServer):
    daemon_threads = True
    answer: Callable[..., ProcOutcome]

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.folder = tempfile.mkdtemp(prefix="fake-t3-")
        program = Path(self.folder, "t3")
        port = self.server_address[1]
        program.write_text(_PROGRAM.format(python=sys.executable, port=port))
        program.chmod(0o755)
        Thread(target=self.serve_forever, daemon=True).start()


@cache
def _server() -> _Server:
    return _Server()


def serve_t3(monkeypatch: pytest.MonkeyPatch, answer: Callable[..., Any]) -> None:
    """Put a `t3` program on PATH that gets its answers from a function in the test."""
    server = _server()
    monkeypatch.setattr(server, "answer", answer, raising=False)
    path = os.environ.get("PATH", "")
    if server.folder not in path.split(os.pathsep):
        monkeypatch.setenv("PATH", f"{server.folder}{os.pathsep}{path}")


def thread_page(thread_id: str, items: list[dict[str, Any]]) -> ProcOutcome:
    """The answer of `t3` with some items of one thread."""
    page = {"thread": {"threadId": thread_id}, "items": items}
    return ProcOutcome(0, json.dumps(page).encode(), b"", False, False)
