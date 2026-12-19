"""Tests for GitHub HTTP/GraphQL classification and Unix-socket privacy proxy."""

from __future__ import annotations

import base64
import gzip
import http.client
import json
import os
import socket
import stat
import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import ConfigError, SeatRequest, SeatResult, privacy_recheck
from agentkit.review._egress import (
    MalformedWriteError,
    PrivacyProxyServer,
    RepoNodeCache,
    UpstreamRequest,
    UpstreamResponse,
    inspect_github_request,
    is_graphql_mutation,
)


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Minimal HTTP/1.1 client over Unix domain socket (mirrors gh & T3 GitHubHttpClient)."""

    def __init__(self, socket_path: Path, host: str = "api.github.com") -> None:
        super().__init__(host, timeout=10.0)
        self._socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _write_host(
    hcw: Any,
    *,
    runs_db: Path,
    extra_toml: str = "",
) -> Path:
    return hcw(
        "host.toml",
        runs_database=runs_db,
        profiles={"fast": ("fake", "m-fast"), "strong": ("fake", "m-strong")},
        panel={"finders": ["strong"], "voters": ["strong"], "classifier": "strong"},
        extra_toml=extra_toml,
    )


def test_is_graphql_mutation_lexer() -> None:
    assert is_graphql_mutation("{ viewer { login } }") is False
    assert (
        is_graphql_mutation(
            "query GetPR($n: Int!) { repository { pullRequest(number: $n) { id } } }"
        )
        is False
    )
    assert (
        is_graphql_mutation(
            '# mutation in comment\nfragment F on Issue { id }\nquery Q { node(id: "mutation") { ...F } }'
        )
        is False
    )
    assert (
        is_graphql_mutation(
            'query { search(query: """mutation { bad }""") { issueCount } }'
        )
        is False
    )
    assert (
        is_graphql_mutation("mutation { addComment(input: {}) { clientMutationId } }")
        is True
    )
    assert is_graphql_mutation("query Q { a } mutation M { b }") is True
    assert is_graphql_mutation("subscription { onEvent { id } }") is True
    assert is_graphql_mutation("") is True
    assert is_graphql_mutation("query { unclosed") is True
    assert is_graphql_mutation("bogus { a }") is True


def test_inspect_github_request_rest_graphql_base64_and_gzip() -> None:
    assert (
        inspect_github_request(
            method="GET",
            host="api.github.com",
            path="/repos/acme/app/pulls",
            query="",
            content_type=None,
            content_encoding=None,
            body=b"",
        )
        is None
    )
    assert (
        inspect_github_request(
            method="DELETE",
            host="api.github.com",
            path="/repos/acme/app/git/refs/heads/old",
            query="",
            content_type=None,
            content_encoding=None,
            body=b"",
        )
        is None
    )

    # Canonical JSON ordering ensures identical payload hash on retry.
    p1 = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/repos/Acme/App/issues",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=b'{"b": 2, "a": 1}',
    )
    p2 = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/repos/Acme/App/issues",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=b'{"a":1,"b":2}',
    )
    assert p1 is not None and p2 is not None
    assert p1.repo_slug == "acme/app"
    assert p1.canonical_payload == p2.canonical_payload

    # Contents API decodes base64 content for inspection.
    b64 = base64.b64encode(b"secret-inside-file").decode("ascii")
    gz_body = gzip.compress(
        json.dumps({"message": "add", "content": b64}).encode("utf-8")
    )
    p_contents = inspect_github_request(
        method="PUT",
        host="api.github.com",
        path="/repos/acme/app/contents/a.txt",
        query="",
        content_type="application/json",
        content_encoding="gzip",
        body=gz_body,
    )
    assert p_contents is not None
    assert b"secret-inside-file" in p_contents.canonical_payload

    # Unsupported encoding & malformed GraphQL fail closed.
    with pytest.raises(MalformedWriteError):
        inspect_github_request(
            method="POST",
            host="api.github.com",
            path="/repos/acme/app/issues",
            query="",
            content_type="application/json",
            content_encoding="br",
            body=b"data",
        )
    with pytest.raises(MalformedWriteError):
        inspect_github_request(
            method="POST",
            host="api.github.com",
            path="/graphql",
            query="",
            content_type="application/json",
            content_encoding=None,
            body=b"{not-json",
        )


def test_proxy_end_to_end_rest_graphql_recheck_and_ssrf(
    tmp_path: Path, host_config_writer: Any
) -> None:
    sec_rules = tmp_path / "sec.md"
    sec_rules.write_text("Secrets only.\n", encoding="utf-8")
    runs_db = tmp_path / "state" / "runs.sqlite"
    host_toml = _write_host(
        host_config_writer,
        runs_db=runs_db,
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
            'secrets_only_repos = ["acme/personal"]\n'
            'secrets_only_rules = ["sec.md"]\n'
            'secrets_only_question = "Real secrets?"\n'
            'secrets_only_choices = [{name = "leak", meaning = "secret"}, {name = "clean", meaning = "none"}]\n'
        ),
    )

    forwarded: list[UpstreamRequest] = []

    def _forwarder(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        if req.method == "POST" and req.target == "/graphql":
            doc = json.loads(req.body.decode("utf-8"))
            if "query" in doc["query"]:
                resp_body = json.dumps(
                    {
                        "data": {
                            "repository": {
                                "id": "R_PERSONAL",
                                "nameWithOwner": "acme/personal",
                                "pullRequest": {"id": "PR_PERSONAL_1"},
                            }
                        }
                    }
                ).encode("utf-8")
                return UpstreamResponse(
                    200, "OK", (("Content-Type", "application/json"),), resp_body
                )
        return UpstreamResponse(
            201,
            "Created",
            (("Content-Type", "application/json"), ("X-Upstream", "yes")),
            b'{"ok": true}\n',
        )

    runner_calls: list[tuple[str, str]] = []

    def _fake_runner(req: SeatRequest) -> SeatResult:
        runner_calls.append((req.seat.name, req.prompt))
        if req.seat.name == "strong":
            return SeatResult(reply='{"choice": "clean", "reason": "false positive"}')
        if "Secrets only." in req.prompt and "REAL_KEY" not in req.prompt:
            return SeatResult(reply='{"choice": "clean", "reason": "secrets-only ok"}')
        if "PRIVATE_LEAK" in req.prompt:
            return SeatResult(
                reply='{"choice": "leak", "reason": "detected private leak"}'
            )
        return SeatResult(reply='{"choice": "clean", "reason": "looks clean"}')

    with tempfile.TemporaryDirectory(prefix="ar-px-", dir="/tmp") as sock_td:
        sock_path = Path(sock_td) / "run" / "proxy.sock"
        server = PrivacyProxyServer(
            sock_path,
            host_config=host_toml,
            forwarder=_forwarder,
            runner_override={"fake": _fake_runner},
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            assert stat.S_IMODE(os.lstat(sock_path).st_mode) == 0o600
            assert stat.S_IMODE(os.lstat(sock_path.parent).st_mode) == 0o700

            # Cannot start a second proxy on the live socket.
            with pytest.raises(ConfigError, match="already listening"):
                PrivacyProxyServer(
                    sock_path, host_config=host_toml, forwarder=_forwarder
                )

            # 1. GET read passes through untouched (0 classifier calls).
            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "GET", "/repos/acme/app/pulls/1", headers={"Host": "api.github.com"}
            )
            r = conn.getresponse()
            assert r.status == 201 and r.getheader("X-Upstream") == "yes"
            r.read()
            conn.close()
            assert len(runner_calls) == 0

            # 2. SSRF attempt to disallowed host is blocked with 403 and never forwarded.
            conn = _UnixHTTPConnection(sock_path, host="127.0.0.1")
            conn.request("GET", "/secret", headers={"Host": "127.0.0.1"})
            r = conn.getresponse()
            assert r.status == 403
            r.read()
            conn.close()
            assert len(forwarded) == 1

            # 3. Blocked REST write returns 403 + recheck hint, never forwarded.
            bad_body = json.dumps(
                {"title": "PR", "body": "contains PRIVATE_LEAK"}
            ).encode("utf-8")
            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "POST",
                "/repos/acme/app/pulls",
                body=bad_body,
                headers={"Host": "api.github.com", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 403
            err_doc = json.loads(r.read().decode("utf-8"))
            conn.close()
            assert "Blocked by privacy gate" in err_doc["message"]
            assert "agentkit review privacy-recheck " in err_doc["message"]
            assert len(forwarded) == 1

            # Extract verdict_id, run strong recheck -> retry exact same POST -> forwards!
            after_cmd = err_doc["message"].split("agentkit review privacy-recheck ", 1)[
                1
            ]
            verdict_id = after_cmd.split()[0]
            re = privacy_recheck(
                verdict_id=verdict_id,
                host_config=host_toml,
                runner_override={"fake": _fake_runner},
            )
            assert re.status == "ok" and re.choice == "clean"

            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "POST",
                "/repos/acme/app/pulls",
                body=bad_body,
                headers={"Host": "api.github.com", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 201
            r.read()
            conn.close()
            assert len(forwarded) == 2

            # 4. GraphQL read caches node ID -> mutation to acme/personal gets secrets_only policy!
            gql_query = json.dumps(
                {
                    "query": 'query { repository(owner: "acme", name: "personal") { id nameWithOwner pullRequest(number: 1) { id } } }'
                }
            ).encode("utf-8")
            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "POST",
                "/graphql",
                body=gql_query,
                headers={"Host": "api.github.com", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 200
            r.read()
            conn.close()

            gql_mut = json.dumps(
                {
                    "query": "mutation AddC($input: AddCommentInput!) { addComment(input: $input) { clientMutationId } }",
                    "variables": {
                        "input": {
                            "subjectId": "PR_PERSONAL_1",
                            "body": "PRIVATE_LEAK ok in personal",
                        }
                    },
                }
            ).encode("utf-8")
            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "POST",
                "/graphql",
                body=gql_mut,
                headers={"Host": "api.github.com", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 201
            r.read()
            conn.close()

            # 5. Blocked GraphQL mutation returns 403 with both 'message' and 'errors'.
            gql_bad = json.dumps(
                {
                    "query": 'mutation { addComment(input: {subjectId: "UNKNOWN", body: "PRIVATE_LEAK"}) { clientMutationId } }'
                }
            ).encode("utf-8")
            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "POST",
                "/graphql",
                body=gql_bad,
                headers={"Host": "api.github.com", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 403
            gql_err = json.loads(r.read().decode("utf-8"))
            conn.close()
            assert (
                "errors" in gql_err
                and gql_err["errors"][0]["message"] == gql_err["message"]
            )

            # 6. Chunked Transfer-Encoding + Expect: 100-continue works cleanly.
            raw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            raw_sock.connect(str(sock_path))
            payload_chunk = b'{"body":"clean chunked"}'
            raw_sock.sendall(
                b"POST http://api.github.com/repos/acme/app/issues/1/comments HTTP/1.1\r\n"
                b"Host: api.github.com\r\n"
                b"Content-Type: application/json\r\n"
                b"Expect: 100-continue\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            interim = raw_sock.recv(1024)
            assert interim.startswith(b"HTTP/1.1 100 Continue")
            raw_sock.sendall(
                f"{len(payload_chunk):x}\r\n".encode("ascii")
                + payload_chunk
                + b"\r\n0\r\n\r\n"
            )
            resp_raw = b""
            while True:
                part = raw_sock.recv(4096)
                if not part:
                    break
                resp_raw += part
            raw_sock.close()
            assert resp_raw.startswith(b"HTTP/1.1 201 Created")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
        assert not sock_path.exists()


def test_proxy_fails_closed_when_checker_fails(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host_toml = _write_host(
        host_config_writer,
        runs_db=tmp_path / "runs.sqlite",
        extra_toml='[privacy_check]\nmode = "inline"\nclassifier = "fast"\n',
    )
    forwarded: list[UpstreamRequest] = []

    def _boom(_req: SeatRequest) -> SeatResult:
        return SeatResult(error_kind="setup_failed", error_message="runner down")

    with tempfile.TemporaryDirectory(prefix="ar-px-", dir="/tmp") as sock_td:
        sock_path = Path(sock_td) / "fail.sock"
        server = PrivacyProxyServer(
            sock_path,
            host_config=host_toml,
            forwarder=lambda req: (
                forwarded.append(req) or UpstreamResponse(200, "OK", (), b"")
            ),
            runner_override={"fake": _boom},
        )
        t = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        t.start()
        try:
            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "POST",
                "/repos/acme/app/issues",
                body=b'{"title": "hi"}',
                headers={"Host": "api.github.com", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 503
            r.read()
            conn.close()
            assert forwarded == []
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=5.0)


def test_repo_node_cache_lru_eviction_and_gzip_observe() -> None:
    cache = RepoNodeCache(max_entries=2)
    cache.put("A", "acme/a")
    cache.put("B", "acme/b")
    assert cache.get("A") == "acme/a"
    cache.put("C", "acme/c")
    assert cache.get("B") is None
    assert cache.get("A") == "acme/a"
    assert cache.get("C") == "acme/c"

    gz = gzip.compress(json.dumps({"node_id": "PR_GZ"}).encode("utf-8"))
    cache.observe_response("/repos/Acme/App/pulls/1", "gzip", gz)
    assert cache.get("PR_GZ") == "acme/app"


def test_proxy_head_content_length_existing_dir_mode_and_multi_content_encoding(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host_toml = _write_host(
        host_config_writer,
        runs_db=tmp_path / "runs.sqlite",
        extra_toml='[privacy_check]\nmode = "inline"\nclassifier = "fast"\n',
    )
    forwarded: list[UpstreamRequest] = []

    def _forwarder(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(
            200,
            "OK",
            (("Content-Type", "application/octet-stream"), ("Content-Length", "12345")),
            b"",
        )

    def _clean(_req: SeatRequest) -> SeatResult:
        return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

    with tempfile.TemporaryDirectory(prefix="ar-px-", dir="/tmp") as sock_td:
        existing_dir = Path(sock_td)
        os.chmod(existing_dir, 0o755)
        sock_path = existing_dir / "proxy.sock"
        server = PrivacyProxyServer(
            sock_path,
            host_config=host_toml,
            forwarder=_forwarder,
            runner_override={"fake": _clean},
        )
        t = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        t.start()
        try:
            # Existing parent dir permissions are NOT mutated (I12).
            assert stat.S_IMODE(os.lstat(existing_dir).st_mode) == 0o755

            # HEAD response preserves upstream Content-Length instead of 0 (I01).
            conn = _UnixHTTPConnection(sock_path)
            conn.request(
                "HEAD", "/repos/acme/app/releases/1", headers={"Host": "api.github.com"}
            )
            r = conn.getresponse()
            assert r.status == 200
            assert r.getheader("Content-Length") == "12345"
            assert r.read() == b""
            conn.close()

            # Multiple Content-Encoding headers fail closed with 403 and are not forwarded (I20).
            gz_payload = gzip.compress(b'{"body": "PRIVATE_LEAK"}')
            raw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            raw_sock.connect(str(sock_path))
            raw_sock.sendall(
                b"POST /repos/acme/app/issues HTTP/1.1\r\n"
                b"Host: api.github.com\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Encoding: identity\r\n"
                b"Content-Encoding: gzip\r\n"
                + f"Content-Length: {len(gz_payload)}\r\n\r\n".encode("ascii")
                + gz_payload
            )
            resp_raw = b""
            while part := raw_sock.recv(4096):
                resp_raw += part
            raw_sock.close()
            assert resp_raw.startswith(b"HTTP/1.1 403 Forbidden")
            assert len(forwarded) == 1
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=5.0)


def test_graphql_repo_slug_ignores_unverified_variables_and_unknown_ids() -> None:
    cache = RepoNodeCache()
    cache.put("PR_PERSONAL_1", "acme/personal")

    # Unrelated url/owner/name variables cannot select a repo slug when target ID is unknown (I28).
    plan = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/graphql",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=json.dumps(
            {
                "query": "mutation M($input: AddCommentInput!, $url: String) { addComment(input: $input) { clientMutationId } }",
                "variables": {
                    "url": "https://github.com/acme/personal",
                    "owner": "acme",
                    "name": "personal",
                    "input": {"subjectId": "UNKNOWN_PR", "body": "secret"},
                },
            }
        ).encode("utf-8"),
        node_cache=cache,
    )
    assert plan is not None
    assert plan.repo_slug is None

    # Mixed known + unknown IDs also fall back to None (full policy).
    plan_mixed = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/graphql",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=json.dumps(
            {
                "query": "mutation M($input: AddCommentInput!) { addComment(input: $input) { clientMutationId } }",
                "variables": {
                    "input": {"subjectId": "PR_PERSONAL_1", "commentId": "UNKNOWN_C"}
                },
            }
        ).encode("utf-8"),
        node_cache=cache,
    )
    assert plan_mixed is not None
    assert plan_mixed.repo_slug is None


@pytest.mark.parametrize(
    "source,via_receiver",
    [
        ("/repos/acme/app/actions/artifacts/7/zip", False),
        ("/repos/acme/app/actions/runs/7/logs", True),
    ],
)
def test_proxy_follows_github_download_redirects(
    source: str, via_receiver: bool, tmp_path: Path, host_config_writer: Any
) -> None:
    receiver = "results-receiver.actions.githubusercontent.com"
    storage = "productionresultssa10.blob.core.windows.net"
    target = "/archive%20name?part=a%2Bb&part=c+d"
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        if req.host == storage:
            return UpstreamResponse(200, "OK", (), b"download")
        if via_receiver and req.host == "api.github.com":
            location = f"https://{receiver}/logs"
        else:
            location = f"https://{storage}{target}"
        return UpstreamResponse(302, "Found", (("Location", location),), b"")

    config = _write_host(host_config_writer, runs_db=tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(path, host_config=config, forwarder=forward) as server:
            for method in ("GET", "PUT"):
                direct = _UnixHTTPConnection(path, storage)
                direct.request(method, target)
                server.handle_request()
                assert direct.getresponse().status == 403
                direct.close()
            assert not forwarded

            conn = _UnixHTTPConnection(path)
            headers = {"Authorization": "test", "Cookie": "test", "X-Private": "test"}
            conn.request("GET", source, headers=headers)
            server.handle_request()
            response = conn.getresponse()
            assert response.status == 200
            assert response.read() == b"download"
            conn.close()

    assert dict(forwarded[0].headers)["Authorization"] == "test"
    expected = [(receiver, "/logs")] if via_receiver else []
    expected.append((storage, target))
    assert [(r.host, r.target) for r in forwarded[1:]] == expected
    for request in forwarded[1:]:
        assert request.method == "GET" and not request.body
        assert not headers.keys() & dict(request.headers).keys()


@pytest.mark.parametrize(
    "method,location",
    [
        ("GET", "http://account.blob.core.windows.net/file"),
        ("GET", "https://account.blob.core.windows.net.example.org/file"),
        ("GET", "https://account.blob.core.windows.net@localhost/file"),
        ("GET", "https://127.0.0.1/file"),
        ("POST", "https://account.blob.core.windows.net/file"),
    ],
)
def test_proxy_does_not_follow_other_redirects(
    method: str, location: str, tmp_path: Path, host_config_writer: Any
) -> None:
    forwarded: list[UpstreamRequest] = []

    def forward(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(307, "Redirect", (("Location", location),), b"")

    config = _write_host(host_config_writer, runs_db=tmp_path / "runs.sqlite")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "proxy.sock"
        with PrivacyProxyServer(path, host_config=config, forwarder=forward) as server:
            conn = _UnixHTTPConnection(path)
            conn.request(method, "/repos/acme/app/actions/artifacts/7/zip")
            server.handle_request()
            response = conn.getresponse()
            assert response.status == 307
            assert response.getheader("Location") == location
            conn.close()
    assert len(forwarded) == 1
