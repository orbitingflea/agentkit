"""Shared set-up for the push check and proxy tests."""

from __future__ import annotations

import contextlib
import http.client
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Generator, Iterator, Mapping
from pathlib import Path
from typing import Any

from agentkit.review import RunnerFn, SeatRequest, SeatResult
from agentkit.review._egress import (
    PrivacyProxyServer,
    render_git_wrapper,
    run_git_push_gate,
)
from agentkit.review._git import run_git

INLINE_CHECK = '[privacy_check]\nmode = "inline"\nclassifier = "fast"\n'
GATE_ALL_REMOTES = INLINE_CHECK + "gate_all_git_remotes = true\n"


def git(cwd: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def commit(repo: Path, filename: str, content: str, message: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    git(repo, "add", filename)
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def init_bare(path: Path, *, object_format: str = "sha1") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    run_git(
        path.parent,
        "init",
        "-q",
        "--bare",
        f"--object-format={object_format}",
        "--template=",
        str(path),
        safe_config=False,
    )
    return path


def init_pair(root: Path) -> tuple[Path, Path]:
    """Make a bare repository and a working repository that has it as origin."""
    bare = init_bare(root / "remote.git")
    work = root / "work"
    subprocess.run(
        ["git", "init", "-b", "main", str(work)], check=True, capture_output=True
    )
    git(work, "config", "user.name", "Test")
    git(work, "config", "user.email", "test@example.com")
    git(work, "remote", "add", "origin", str(bare))
    return bare, work


def leak_runner(prompts: list[str] | None = None) -> RunnerFn:
    """Make a runner that reports SECRET_LEAK and records each prompt."""

    def _run(req: SeatRequest) -> SeatResult:
        if prompts is not None:
            prompts.append(req.prompt)
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    return _run


def check_git(
    host_config: Path, runner: RunnerFn, argv: list[str], **options: Any
) -> tuple[int, str]:
    """Run the push check on git arguments; return its exit code and its stderr."""
    err = io.StringIO()
    code = run_git_push_gate(
        argv,
        host_config=host_config,
        runner_override={"fake": runner},
        stderr=err,
        **options,
    )
    return code, err.getvalue()


def check_push(
    host_config: Path, runner: RunnerFn, repo: Path, *push_args: str, **options: Any
) -> tuple[int, str]:
    """Run the push check on `git -C <repo> push <push_args>`."""
    argv = ["-C", str(repo), "push", *push_args]
    return check_git(host_config, runner, argv, **options)


def install_git_wrapper(bin_dir: Path, host_config: Path) -> tuple[Path, str]:
    """Install the git wrapper and an `agentkit` script; return the wrapper and PATH."""
    bin_dir.mkdir()
    src_root = Path(__file__).resolve().parents[2] / "src"
    agentkit_script = bin_dir / "agentkit"
    agentkit_script.write_text(
        "#!/bin/sh\n"
        '[ "$1" = review ] || exit 2\nshift\n'
        f'PYTHONPATH="{src_root}${{PYTHONPATH:+:$PYTHONPATH}}" '
        f'exec "{sys.executable}" -m agentkit.review "$@"\n',
        encoding="utf-8",
    )
    git_wrapper = bin_dir / "git"
    git_wrapper.write_text(
        render_git_wrapper(host_config=host_config), encoding="utf-8"
    )
    for script in (agentkit_script, git_wrapper):
        script.chmod(0o755)
    real_git_dir = Path(shutil.which("git") or "/usr/bin/git").parent
    return git_wrapper, f"{bin_dir}{os.pathsep}{real_git_dir}:/usr/bin:/bin"


class UnixHTTPConnection(http.client.HTTPConnection):
    """Minimal HTTP/1.1 client over a Unix socket."""

    def __init__(self, socket_path: Path, host: str = "api.github.com") -> None:
        super().__init__(host, timeout=10.0)
        self._socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


@contextlib.contextmanager
def proxy_socket() -> Generator[Path, None, None]:
    """Give a socket path that is short enough for a Unix socket."""
    with tempfile.TemporaryDirectory(prefix="ar-px-", dir="/tmp") as folder:
        yield Path(folder) / "proxy.sock"


@contextlib.contextmanager
def serving(server: PrivacyProxyServer) -> Generator[None, None, None]:
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def ask(
    socket_path: Path,
    method: str,
    path: str,
    *,
    host: str = "api.github.com",
    **options: Any,
) -> tuple[http.client.HTTPResponse, bytes]:
    """Send one request to a proxy that is serving; return the reply and its body."""
    conn = UnixHTTPConnection(socket_path, host)
    with contextlib.closing(conn):
        conn.request(method, path, **options)
        resp = conn.getresponse()
        return resp, resp.read()


def ask_once(
    host_config: Path,
    method: str,
    path: str,
    *,
    host: str = "api.github.com",
    body: bytes | Iterator[bytes] | None = None,
    headers: Mapping[str, str] | None = None,
    **server_options: Any,
) -> tuple[http.client.HTTPResponse, bytes]:
    """Start a proxy, send it one request, and stop it."""
    with (
        proxy_socket() as socket_path,
        PrivacyProxyServer(
            socket_path, host_config=host_config, **server_options
        ) as server,
        serving(server),
    ):
        return ask(
            socket_path, method, path, host=host, body=body, headers=headers or {}
        )
