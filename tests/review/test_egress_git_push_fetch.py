"""Regression tests for --no-tags in git-push-gate published-commit fetching."""

from __future__ import annotations

import contextlib
import http.server
import os
import subprocess
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from egress_support import (
    GATE_ALL_REMOTES,
    check_push,
    commit,
    git,
    init_bare,
    leak_runner,
)

from agentkit.review._egress import git_push_commits


def _git_http_backend() -> Path:
    exec_path = subprocess.run(
        ["git", "--exec-path"], check=True, capture_output=True, text=True
    ).stdout.strip()
    backend = Path(exec_path) / "git-http-backend"
    if not backend.is_file():
        pytest.skip("git-http-backend not available")
    return backend


@contextlib.contextmanager
def _smart_http_server(
    project_root: Path,
) -> Generator[tuple[str, list[tuple[str, str]]], None, None]:
    """Serve bare repositories under project_root over Smart HTTP and record requests."""
    backend = str(_git_http_backend())
    requests: list[tuple[str, str]] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _handle(self) -> None:
            parsed = urlsplit(self.path)
            with lock:
                requests.append((self.command, self.path))
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "REQUEST_METHOD": self.command,
                "PATH_INFO": parsed.path,
                "QUERY_STRING": parsed.query,
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(len(body)),
                "GIT_PROJECT_ROOT": str(project_root),
                "GIT_HTTP_EXPORT_ALL": "1",
            }
            if proto := self.headers.get("Git-Protocol"):
                env["HTTP_GIT_PROTOCOL"] = proto
            proc = subprocess.run(
                [backend], input=body, capture_output=True, env=env, check=False
            )
            sep = b"\r\n\r\n" if b"\r\n\r\n" in proc.stdout else b"\n\n"
            raw_headers, _, payload = proc.stdout.partition(sep)
            status = 200
            headers: list[tuple[str, str]] = []
            for line in raw_headers.decode("iso-8859-1").splitlines():
                name, _, value = line.partition(":")
                if name.lower() == "status":
                    status = int(value.strip().split()[0])
                elif name:
                    headers.append((name.strip(), value.strip()))
            self.send_response(status)
            for name, value in headers:
                if name.lower() != "content-length":
                    self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        do_GET = _handle
        do_POST = _handle

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _init_http_pair(root: Path, base_url: str) -> tuple[Path, Path, str]:
    bare = init_bare(root / "remote.git")
    git(bare, "config", "http.receivepack", "true")
    url = f"{base_url}/remote.git"
    work = root / "work"
    subprocess.run(
        ["git", "init", "-b", "main", str(work)], check=True, capture_output=True
    )
    git(work, "config", "user.name", "Test")
    git(work, "config", "user.email", "test@example.com")
    git(work, "remote", "add", "origin", url)
    return bare, work, url


def test_fetch_options_include_no_tags() -> None:
    assert "--no-tags" in git_push_commits._FETCH_OPTIONS


def test_read_published_commits_skips_redundant_tag_follow_requests_over_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _smart_http_server(tmp_path) as (base_url, requests):
        bare, work, url = _init_http_pair(tmp_path, base_url)
        published_sha = commit(work, "base.txt", "base\n", "published base")
        git(work, "tag", "v0.1-light")
        git(work, "tag", "-a", "v1.0-annotated", "-m", "annotated release")
        annotated_tag_sha = git(work, "rev-parse", "refs/tags/v1.0-annotated")
        git(
            work,
            "push",
            "origin",
            "main",
            "refs/tags/v0.1-light",
            "refs/tags/v1.0-annotated",
        )
        unpublished_sha = commit(work, "next.txt", "next\n", "unpublished commit")

        # All tips local: --no-tags avoids the redundant tag-follow HTTP round-trips.
        scratch_no_tags = tmp_path / "scratch-no-tags"
        scratch_no_tags.mkdir()
        requests.clear()
        published = git_push_commits.read_published_commits(
            work,
            remote_url=url,
            real_git="git",
            global_opts=(),
            cwd=work,
            scratch_root=scratch_no_tags,
        )
        no_tags_count = len(requests)
        assert annotated_tag_sha in published.tips
        assert published_sha in published.tips
        commits, boundary = git_push_commits._unpublished_commits(
            published, unpublished_sha
        )
        assert commits == [unpublished_sha]
        assert boundary == [published_sha]

        # Without --no-tags, git fetch issues extra tag-follow HTTP requests.
        without_no_tags = tuple(
            opt for opt in git_push_commits._FETCH_OPTIONS if opt != "--no-tags"
        )
        monkeypatch.setattr(git_push_commits, "_FETCH_OPTIONS", without_no_tags)
        scratch_baseline = tmp_path / "scratch-baseline"
        scratch_baseline.mkdir()
        requests.clear()
        baseline = git_push_commits.read_published_commits(
            work,
            remote_url=url,
            real_git="git",
            global_opts=(),
            cwd=work,
            scratch_root=scratch_baseline,
        )
        baseline_count = len(requests)
        assert baseline.tips == published.tips
        assert 1 <= no_tags_count <= 2
        assert baseline_count > no_tags_count

        # Restore --no-tags and verify GitHub-like missing refs/pull/N/merge + remote-only annotated tag.
        monkeypatch.undo()
        other = tmp_path / "other"
        subprocess.run(
            ["git", "clone", "-b", "main", str(bare), str(other)],
            check=True,
            capture_output=True,
        )
        git(other, "config", "user.name", "Other")
        git(other, "config", "user.email", "other@example.com")
        pr_merge_sha = commit(other, "pr.txt", "pr\n", "remote pull merge")
        git(other, "push", str(bare), f"{pr_merge_sha}:refs/pull/1/merge")
        tag_commit_sha = commit(other, "rel.txt", "rel\n", "remote tagged commit")
        git(other, "tag", "-a", "v2.0-remote", "-m", "remote annotated tag")
        remote_tag_sha = git(other, "rev-parse", "refs/tags/v2.0-remote")
        git(other, "push", str(bare), "refs/tags/v2.0-remote")

        scratch_missing_no_tags = tmp_path / "scratch-missing-no-tags"
        scratch_missing_no_tags.mkdir()
        requests.clear()
        with_missing = git_push_commits.read_published_commits(
            work,
            remote_url=url,
            real_git="git",
            global_opts=(),
            cwd=work,
            scratch_root=scratch_missing_no_tags,
        )
        missing_no_tags_count = len(requests)
        assert pr_merge_sha in with_missing.tips
        assert remote_tag_sha in with_missing.tips
        # Remote-only annotated tag and its target commit were fetched into scratch.
        assert (
            git(with_missing.repo, "rev-parse", f"{remote_tag_sha}^{{commit}}")
            == tag_commit_sha
        )
        commits_missing, _ = git_push_commits._unpublished_commits(
            with_missing, unpublished_sha
        )
        assert commits_missing == [unpublished_sha]

        monkeypatch.setattr(git_push_commits, "_FETCH_OPTIONS", without_no_tags)
        scratch_missing_baseline = tmp_path / "scratch-missing-baseline"
        scratch_missing_baseline.mkdir()
        requests.clear()
        git_push_commits.read_published_commits(
            work,
            remote_url=url,
            real_git="git",
            global_opts=(),
            cwd=work,
            scratch_root=scratch_missing_baseline,
        )
        missing_baseline_count = len(requests)
        assert missing_no_tags_count < missing_baseline_count


def test_push_gate_excludes_commit_published_only_by_annotated_tag(
    tmp_path: Path, host_config_writer: Any
) -> None:
    with _smart_http_server(tmp_path) as (base_url, _requests):
        _bare, work, _url = _init_http_pair(tmp_path, base_url)
        commit(work, "base.txt", "base\n", "base")
        git(work, "push", "origin", "main")

        # Publish a commit solely via an annotated tag (no remote branch points to it).
        git(work, "checkout", "-b", "tagged-branch")
        commit(
            work,
            "tagged.txt",
            "SECRET_LEAK already published by annotated tag\n",
            "already published SECRET_LEAK",
        )
        git(work, "tag", "-a", "v2.0", "-m", "annotated tag on secret commit")
        git(work, "push", "origin", "refs/tags/v2.0")

        # Add a clean local commit on top and push the branch through the gate.
        commit(work, "clean.txt", "clean follow-up\n", "clean follow-up")
        host_toml = host_config_writer.privacy(
            runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
        )
        prompts: list[str] = []
        rc, err = check_push(
            host_toml, leak_runner(prompts), work, "origin", "tagged-branch"
        )
        assert rc == 0, err
        assert len(prompts) == 1
        assert "SECRET_LEAK" not in prompts[0]
        assert "clean follow-up" in prompts[0]
