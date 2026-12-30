"""Tests for GitHub HTTP/GraphQL classification and Unix-socket privacy proxy."""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import socket
import stat
import tempfile
from pathlib import Path
from typing import Any

import pytest
from egress_support import INLINE_CHECK, ask, serving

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
from agentkit.review._egress.http_wire import BadHttpRequest, read_request_body

_JSON = {"Content-Type": "application/json"}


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
    host_toml = host_config_writer.privacy(
        runs_database=runs_db,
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
            assert isinstance(req.body, bytes)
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
        with serving(server):
            assert stat.S_IMODE(os.lstat(sock_path).st_mode) == 0o600
            assert stat.S_IMODE(os.lstat(sock_path.parent).st_mode) == 0o700

            # Cannot start a second proxy on the live socket.
            with pytest.raises(ConfigError, match="already listening"):
                PrivacyProxyServer(
                    sock_path, host_config=host_toml, forwarder=_forwarder
                )

            # 1. GET read passes through untouched (0 classifier calls).
            r, _ = ask(sock_path, "GET", "/repos/acme/app/pulls/1")
            assert r.status == 201 and r.getheader("X-Upstream") == "yes"
            assert len(runner_calls) == 0

            # 2. SSRF attempt to disallowed host is blocked with 403 and never forwarded.
            r, _ = ask(sock_path, "GET", "/secret", host="127.0.0.1")
            assert r.status == 403
            assert len(forwarded) == 1

            # 3. Blocked REST write returns 403 + recheck hint, never forwarded.
            bad_body = json.dumps(
                {"title": "PR", "body": "contains PRIVATE_LEAK"}
            ).encode("utf-8")
            r, body = ask(
                sock_path, "POST", "/repos/acme/app/pulls", body=bad_body, headers=_JSON
            )
            assert r.status == 403
            err_doc = json.loads(body.decode("utf-8"))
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

            r, _ = ask(
                sock_path, "POST", "/repos/acme/app/pulls", body=bad_body, headers=_JSON
            )
            assert r.status == 201
            assert len(forwarded) == 2

            # 4. GraphQL read caches node ID -> mutation to acme/personal gets secrets_only policy!
            gql_query = json.dumps(
                {
                    "query": 'query { repository(owner: "acme", name: "personal") { id nameWithOwner pullRequest(number: 1) { id } } }'
                }
            ).encode("utf-8")
            r, _ = ask(sock_path, "POST", "/graphql", body=gql_query, headers=_JSON)
            assert r.status == 200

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
            r, _ = ask(sock_path, "POST", "/graphql", body=gql_mut, headers=_JSON)
            assert r.status == 201

            # 5. Blocked GraphQL mutation returns 403 with both 'message' and 'errors'.
            gql_bad = json.dumps(
                {
                    "query": 'mutation { addComment(input: {subjectId: "UNKNOWN", body: "PRIVATE_LEAK"}) { clientMutationId } }'
                }
            ).encode("utf-8")
            r, body = ask(sock_path, "POST", "/graphql", body=gql_bad, headers=_JSON)
            assert r.status == 403
            gql_err = json.loads(body.decode("utf-8"))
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
        assert not sock_path.exists()


def test_proxy_fails_closed_when_checker_fails(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=INLINE_CHECK,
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
        with serving(server):
            r, _ = ask(
                sock_path,
                "POST",
                "/repos/acme/app/issues",
                body=b'{"title": "hi"}',
                headers=_JSON,
            )
            assert r.status == 503
            assert forwarded == []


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
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=INLINE_CHECK,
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
        with serving(server):
            # Existing parent dir permissions are NOT mutated (I12).
            assert stat.S_IMODE(os.lstat(existing_dir).st_mode) == 0o755

            # HEAD response preserves upstream Content-Length instead of 0 (I01).
            r, body = ask(sock_path, "HEAD", "/repos/acme/app/releases/1")
            assert r.status == 200
            assert r.getheader("Content-Length") == "12345"
            assert body == b""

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


def test_chunked_request_rejects_trailer_eof_and_lf_only_chunk_terminator() -> None:
    def read_chunked(raw: bytes) -> object:
        return read_request_body(
            io.BytesIO(raw),
            io.BytesIO(),
            [("Transfer-Encoding", "chunked")],
            max_memory_bytes=1024,
            max_body_bytes=1024,
        )

    assert read_chunked(b"2\r\nhi\r\n0\r\nX-Trailer: ok\r\n\r\n") == b"hi"

    for bad_body in (
        b"2\r\nhi\r\n0\r\n",
        b"2\r\nhi\r\n0\r\nX-Trailer: ok\r\n",
        b"2\r\nhi\r\n0\r\nX-Trailer: truncated",
        b"2\r\nhi\n0\r\n\r\n",
        b"2\r\nhi\n",
    ):
        with pytest.raises(BadHttpRequest) as exc_info:
            read_chunked(bad_body)
        assert exc_info.value.status == 400


_CREATE_PR_QUERY = (
    "mutation PullRequestCreate($input: CreatePullRequestInput!) { "
    "createPullRequest(input: $input) { pullRequest { id url } } }"
)


def test_inspect_pr_head_owner_redaction_graphql_and_rest() -> None:
    gql_plan = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/graphql",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=json.dumps(
            {
                "query": _CREATE_PR_QUERY,
                "variables": {
                    "input": {
                        "baseRefName": "main",
                        "body": "Clean body",
                        "headRefName": "Alice:contrib/drivers",
                        "repositoryId": "R_1",
                        "title": "Add drivers",
                    }
                },
            }
        ).encode("utf-8"),
    )
    assert gql_plan is not None
    assert gql_plan.pr_head_owner == "alice"
    assert gql_plan.pr_head_redacted_payload is not None
    raw_doc = json.loads(gql_plan.canonical_payload.decode("utf-8"))
    redacted_doc = json.loads(gql_plan.pr_head_redacted_payload.decode("utf-8"))
    assert (
        raw_doc["body"]["variables"]["input"]["headRefName"] == "Alice:contrib/drivers"
    )
    assert (
        redacted_doc["body"]["variables"]["input"]["headRefName"] == "contrib/drivers"
    )
    assert redacted_doc["body"]["variables"]["input"]["body"] == "Clean body"
    assert redacted_doc["body"]["variables"]["input"]["title"] == "Add drivers"

    aliased_plan = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/graphql",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=json.dumps(
            {
                "query": (
                    "fragment PrOut on PullRequest { id url } "
                    "mutation ($pr: CreatePullRequestInput!) { "
                    "p: createPullRequest(input: $pr) { pullRequest { ...PrOut } } }"
                ),
                "variables": {"pr": {"headRefName": "Alice:feat/v2"}},
            }
        ).encode("utf-8"),
    )
    assert aliased_plan is not None
    assert aliased_plan.pr_head_owner == "alice"
    assert aliased_plan.pr_head_redacted_payload is not None
    assert (
        json.loads(aliased_plan.pr_head_redacted_payload.decode("utf-8"))["body"][
            "variables"
        ]["pr"]["headRefName"]
        == "feat/v2"
    )

    rest_plan = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/repos/upstream/project/pulls",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=json.dumps(
            {
                "base": "main",
                "body": "Clean REST body",
                "head": "Alice:contrib/drivers",
                "title": "REST PR",
            }
        ).encode("utf-8"),
    )
    assert rest_plan is not None
    assert rest_plan.pr_head_owner == "alice"
    assert rest_plan.pr_head_redacted_payload is not None
    assert (
        json.loads(rest_plan.canonical_payload.decode("utf-8"))["body"]["head"]
        == "Alice:contrib/drivers"
    )
    assert (
        json.loads(rest_plan.pr_head_redacted_payload.decode("utf-8"))["body"]["head"]
        == "contrib/drivers"
    )

    rejected_gql_bodies = (
        {
            "query": (
                "mutation ($input: CreatePullRequestInput!, $c: AddCommentInput!) { "
                "createPullRequest(input: $input) { pullRequest { id } } "
                "addComment(input: $c) { clientMutationId } }"
            ),
            "variables": {"input": {"headRefName": "alice:contrib/drivers"}},
        },
        {
            "query": (
                "mutation ($input: AddCommentInput!) { "
                "addComment(input: $input) { clientMutationId } }"
            ),
            "variables": {"input": {"headRefName": "alice:contrib/drivers"}},
        },
        {
            "query": (
                "mutation ($input: CreatePullRequestInput!) { "
                "createPullRequest(input: $input) { pullRequest(ref: $input) { id } } }"
            ),
            "variables": {"input": {"headRefName": "alice:contrib/drivers"}},
        },
        {
            "query": (
                "fragment F on PullRequest { id(arg: $input) } "
                "mutation ($input: CreatePullRequestInput!) { "
                "createPullRequest(input: $input) { pullRequest { ...F } } }"
            ),
            "variables": {"input": {"headRefName": "alice:contrib/drivers"}},
        },
        {
            "query": (
                "query Q { viewer { login } } "
                "mutation ($input: CreatePullRequestInput!) { "
                "createPullRequest(input: $input) { pullRequest { id } } }"
            ),
            "variables": {"input": {"headRefName": "alice:contrib/drivers"}},
        },
        {
            "query": _CREATE_PR_QUERY,
            "variables": {"input": {"headRefName": "contrib/drivers"}},
        },
        {
            "query": _CREATE_PR_QUERY,
            "variables": {"input": {"headRefName": "alice:bad branch"}},
        },
        {
            "query": _CREATE_PR_QUERY,
            "variables": {"input": {"headRefName": "alice:extra:colon"}},
        },
        {
            "query": _CREATE_PR_QUERY,
            "variables": {"input": {"headRefName": "alice:../secret"}},
        },
        {
            "query": _CREATE_PR_QUERY,
            "variables": {"input": {"headRefName": "-alice:main"}},
        },
        {
            "query": _CREATE_PR_QUERY,
            "variables": {"input": {"headRefName": "alice--1:main"}},
        },
    )
    for bad_gql in rejected_gql_bodies:
        plan = inspect_github_request(
            method="POST",
            host="api.github.com",
            path="/graphql",
            query="",
            content_type="application/json",
            content_encoding=None,
            body=json.dumps(bad_gql).encode("utf-8"),
        )
        assert plan is not None
        assert plan.pr_head_owner is None
        assert plan.pr_head_redacted_payload is None

    comment_plan = inspect_github_request(
        method="POST",
        host="api.github.com",
        path="/repos/upstream/project/pulls/12/comments",
        query="",
        content_type="application/json",
        content_encoding=None,
        body=json.dumps({"head": "alice:contrib/drivers", "body": "note"}).encode(
            "utf-8"
        ),
    )
    assert comment_plan is not None
    assert comment_plan.pr_head_owner is None
    assert comment_plan.pr_head_redacted_payload is None


def test_proxy_allowed_pr_head_owners_end_to_end(
    tmp_path: Path, host_config_writer: Any
) -> None:
    runs_db = tmp_path / "runs.sqlite"
    base_rules = (
        INLINE_CHECK
        + "[[privacy_check.regex_rules]]\n"
        + 'name = "host-account"\n'
        + 'pattern = "(?i)\\\\bprivateacct\\\\b|\\\\balice\\\\b(?!/)"\n'
    )
    host_without = host_config_writer.privacy(
        runs_database=runs_db,
        extra_toml=base_rules,
    )

    seen_prompts: list[str] = []

    def fake_runner(req: SeatRequest) -> SeatResult:
        seen_prompts.append(req.prompt)
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    forwarded: list[UpstreamRequest] = []

    def forwarder(req: UpstreamRequest) -> UpstreamResponse:
        forwarded.append(req)
        return UpstreamResponse(
            200, "OK", (("Content-Type", "application/json"),), b'{"ok":true}'
        )

    clean_gql = json.dumps(
        {
            "query": _CREATE_PR_QUERY,
            "variables": {
                "input": {
                    "baseRefName": "main",
                    "body": "Clean PR description",
                    "headRefName": "alice:contrib/drivers",
                    "repositoryId": "R_1",
                    "title": "Add drivers",
                }
            },
        }
    ).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="ak-pr-head-1-") as sock_dir:
        sock_path = Path(sock_dir) / "gh.sock"
        srv = PrivacyProxyServer(
            sock_path,
            host_config=host_without,
            forwarder=forwarder,
            runner_override={"fake": fake_runner},
        )
        with serving(srv):
            r, body = ask(sock_path, "POST", "/graphql", body=clean_gql, headers=_JSON)
            assert r.status == 403
            assert "file:host-account" in body.decode()
            assert seen_prompts == []
            assert forwarded == []

    host_with = host_config_writer.privacy(
        runs_database=runs_db,
        extra_toml=(
            '[privacy_check]\nproxy_allowed_pr_head_owners = ["Alice"]\n'
            + base_rules.removeprefix("[privacy_check]\n")
        ),
    )

    with tempfile.TemporaryDirectory(prefix="ak-pr-head-2-") as sock_dir:
        sock_path = Path(sock_dir) / "gh.sock"
        srv = PrivacyProxyServer(
            sock_path,
            host_config=host_with,
            forwarder=forwarder,
            runner_override={"fake": fake_runner},
        )
        with serving(srv):
            r, _ = ask(sock_path, "POST", "/graphql", body=clean_gql, headers=_JSON)
            assert r.status == 200
            assert len(seen_prompts) == 1
            assert '"headRefName": "contrib/drivers"' in seen_prompts[0]
            assert "alice:contrib/drivers" not in seen_prompts[0]
            assert len(forwarded) == 1
            assert isinstance(forwarded[0].body, bytes)
            assert b"alice:contrib/drivers" in forwarded[0].body

            clean_rest = json.dumps(
                {
                    "base": "main",
                    "body": "Clean REST description",
                    "head": "alice:contrib/drivers",
                    "title": "Add drivers",
                }
            ).encode("utf-8")
            r, _ = ask(
                sock_path,
                "POST",
                "/repos/upstream/project/pulls",
                body=clean_rest,
                headers=_JSON,
            )
            assert r.status == 200
            assert len(seen_prompts) == 2
            assert '"head": "contrib/drivers"' in seen_prompts[1]
            assert len(forwarded) == 2
            assert isinstance(forwarded[1].body, bytes)
            assert b"alice:contrib/drivers" in forwarded[1].body

            blocked_cases: list[tuple[str, bytes, str]] = [
                (
                    "/graphql",
                    json.dumps(
                        {
                            "query": _CREATE_PR_QUERY,
                            "variables": {
                                "input": {
                                    "body": "Clean body",
                                    "headRefName": "alice:fix-privateacct",
                                    "title": "Add drivers",
                                }
                            },
                        }
                    ).encode("utf-8"),
                    "file:host-account",
                ),
                (
                    "/graphql",
                    json.dumps(
                        {
                            "query": _CREATE_PR_QUERY,
                            "variables": {
                                "input": {
                                    "body": "Clean body",
                                    "headRefName": "alice:alice-branch",
                                    "title": "Add drivers",
                                }
                            },
                        }
                    ).encode("utf-8"),
                    "file:host-account",
                ),
                (
                    "/graphql",
                    json.dumps(
                        {
                            "query": _CREATE_PR_QUERY,
                            "variables": {
                                "input": {
                                    "body": 'leak alice:secret or "headRefName": "alice:contrib/drivers"',
                                    "headRefName": "alice:contrib/drivers",
                                    "title": "Add drivers",
                                }
                            },
                        }
                    ).encode("utf-8"),
                    "file:host-account",
                ),
                (
                    "/graphql",
                    json.dumps(
                        {
                            "query": _CREATE_PR_QUERY,
                            "variables": {
                                "input": {
                                    "body": "Clean body",
                                    "headRefName": "alice:contrib/drivers",
                                    "title": "alice:contrib/drivers",
                                }
                            },
                        }
                    ).encode("utf-8"),
                    "file:host-account",
                ),
                (
                    "/graphql",
                    json.dumps(
                        {
                            "query": _CREATE_PR_QUERY,
                            "variables": {
                                "input": {
                                    "body": "Clean body",
                                    "headRefName": "privateacct:contrib/drivers",
                                    "title": "Add drivers",
                                }
                            },
                        }
                    ).encode("utf-8"),
                    "file:host-account",
                ),
            ]
            for path, payload, expected_rule in blocked_cases:
                r, body = ask(sock_path, "POST", path, body=payload, headers=_JSON)
                assert r.status == 403
                assert expected_rule in body.decode()
            assert len(seen_prompts) == 2
            assert len(forwarded) == 2

            host_config_writer.privacy(runs_database=runs_db, extra_toml=base_rules)
            r, body = ask(sock_path, "POST", "/graphql", body=clean_gql, headers=_JSON)
            assert r.status == 403
            assert "file:host-account" in body.decode()
            assert len(forwarded) == 2
