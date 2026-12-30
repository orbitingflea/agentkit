"""GitHub HTTP/GraphQL write classification, node-id repo resolution, and canonical payloads."""

from __future__ import annotations

import base64
import gzip
import io
import json
import re
import threading
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import parse_qsl, unquote

from agentkit.review._egress.graphql import (
    is_graphql_mutation,
    single_create_pr_input_var,
)
from agentkit.review._git import parse_github_owner, parse_repo_slug

_READ_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS"})
_REST_REPO_RE = re.compile(r"^/repos/([^/]+)/([^/]+)(?:/|$)")
_REST_PR_CREATE_RE = re.compile(r"^/repos/([^/]+)/([^/]+)/pulls/?$")
_BAD_BRANCH_CHARS = frozenset(":~^?*[\\")
_GITHUB_HTML_URL_RE = re.compile(
    r"^https://github\.com/([^/]+)/([^/]+?)(?:\.git)?(?:/.*)?$", re.IGNORECASE
)
_GQL_ID_KEYS: frozenset[str] = frozenset(
    {
        "repositoryId",
        "subjectId",
        "pullRequestId",
        "issueId",
        "pullRequestReviewId",
        "commentId",
        "threadId",
        "id",
    }
)
_OBSERVE_RESPONSE_CAP = 2 * 1024 * 1024
_DEFAULT_NODE_CACHE_SIZE = 4096


class MalformedWriteError(ValueError):
    """Raised when an outbound write cannot be safely parsed or decoded (fail-closed)."""


@dataclass(frozen=True, slots=True)
class InspectionPlan:
    """Canonicalized outbound GitHub write ready for privacy-check."""

    repo_slug: str | None
    canonical_payload: bytes
    pr_head_owner: str | None = None
    pr_head_redacted_payload: bytes | None = None


def extract_rest_repo_slug(path: str) -> str | None:
    """Extract lowercase owner/repo from a GitHub REST /repos/{owner}/{repo} path."""
    match = _REST_REPO_RE.match(path)
    if match is None:
        return None
    owner = unquote(match.group(1))
    repo = unquote(match.group(2))
    try:
        return parse_repo_slug(f"{owner}/{repo}")
    except ValueError:
        return None


def _slug_from_github_url(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    match = _GITHUB_HTML_URL_RE.match(raw)
    if match is None:
        return None
    try:
        return parse_repo_slug(f"{match.group(1)}/{match.group(2)}")
    except ValueError:
        return None


def _slug_from_mapping(obj: Mapping[str, object]) -> str | None:
    nwo = obj.get("nameWithOwner")
    if isinstance(nwo, str):
        try:
            return parse_repo_slug(nwo)
        except ValueError:
            pass
    owner_obj = obj.get("owner")
    owner: str | None = None
    if isinstance(owner_obj, str):
        owner = owner_obj
    elif isinstance(owner_obj, Mapping) and isinstance(owner_obj.get("login"), str):
        owner = str(owner_obj["login"])
    name_raw = obj.get("repo") or obj.get("name")
    if owner and isinstance(name_raw, str):
        try:
            return parse_repo_slug(f"{owner}/{name_raw}")
        except ValueError:
            pass
    return _slug_from_github_url(obj.get("url") or obj.get("html_url"))


class RepoNodeCache:
    """Bounded thread-safe LRU map of GitHub GraphQL/REST node IDs to owner/repo slugs."""

    def __init__(self, max_entries: int = _DEFAULT_NODE_CACHE_SIZE) -> None:
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._data: OrderedDict[str, str] = OrderedDict()

    def put(self, node_id: str, repo_slug: str) -> None:
        if not node_id or not repo_slug:
            return
        with self._lock:
            self._data[node_id] = repo_slug
            self._data.move_to_end(node_id)
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)

    def get(self, node_id: str) -> str | None:
        with self._lock:
            slug = self._data.get(node_id)
            if slug is not None:
                self._data.move_to_end(node_id)
            return slug

    def observe_response(
        self, path: str, content_encoding: str | None, body: bytes
    ) -> None:
        """Best-effort index node IDs from a GitHub read response JSON body."""
        if not body or len(body) > _OBSERVE_RESPONSE_CAP:
            return
        try:
            raw = decode_body(body, content_encoding, _OBSERVE_RESPONSE_CAP)
            doc = json.loads(raw.decode("utf-8"))
        except (MalformedWriteError, UnicodeDecodeError, ValueError, RecursionError):
            return
        root_slug = extract_rest_repo_slug(path)
        entries: list[tuple[str, str]] = []
        self._walk_json(doc, root_slug, entries, depth=0)
        for nid, slug in entries:
            self.put(nid, slug)

    def _walk_json(
        self,
        node: object,
        inherited_slug: str | None,
        out: list[tuple[str, str]],
        *,
        depth: int,
    ) -> None:
        if depth > 24:
            return
        if isinstance(node, list):
            for item in node:
                self._walk_json(item, inherited_slug, out, depth=depth + 1)
            return
        if not isinstance(node, dict):
            return
        slug = _slug_from_mapping(node) or inherited_slug
        if slug is not None:
            for key in ("id", "node_id"):
                val = node.get(key)
                if isinstance(val, str) and val and len(val) <= 128:
                    out.append((val, slug))
        for val in node.values():
            if isinstance(val, (dict, list)):
                self._walk_json(val, slug, out, depth=depth + 1)


def _is_valid_git_branch(branch: str) -> bool:
    if (
        not branch
        or branch == "@"
        or branch.startswith(("/", "."))
        or branch.endswith(("/", "."))
        or ".." in branch
        or "//" in branch
        or "@{" in branch
    ):
        return False
    for ch in branch:
        if ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() or ch in _BAD_BRANCH_CHARS:
            return False
    for segment in branch.split("/"):
        if not segment or segment.startswith(".") or segment.endswith(".lock"):
            return False
    return True


def _parse_pr_head_ref(raw: object) -> tuple[str, str] | None:
    if not isinstance(raw, str) or ":" not in raw:
        return None
    raw_owner, _, branch = raw.partition(":")
    try:
        owner = parse_github_owner(raw_owner)
    except ValueError:
        return None
    if not _is_valid_git_branch(branch):
        return None
    return owner, branch


def _redact_pr_head_owner(
    *,
    method: str,
    path: str,
    is_graphql: bool,
    body_field: object,
) -> tuple[str, object] | None:
    if not isinstance(body_field, dict):
        return None
    if is_graphql:
        query = body_field.get("query")
        variables = body_field.get("variables")
        if not isinstance(query, str) or not isinstance(variables, dict):
            return None
        var_name = single_create_pr_input_var(query)
        if var_name is None:
            return None
        inp = variables.get(var_name)
        if not isinstance(inp, dict):
            return None
        parsed = _parse_pr_head_ref(inp.get("headRefName"))
        if parsed is None:
            return None
        owner, branch = parsed
        new_inp = dict(inp)
        new_inp["headRefName"] = branch
        new_vars = dict(variables)
        new_vars[var_name] = new_inp
        new_body = dict(body_field)
        new_body["variables"] = new_vars
        return owner, new_body

    if method == "POST" and _REST_PR_CREATE_RE.fullmatch(path) is not None:
        parsed = _parse_pr_head_ref(body_field.get("head"))
        if parsed is None:
            return None
        owner, branch = parsed
        new_body = dict(body_field)
        new_body["head"] = branch
        return owner, new_body

    return None


def decode_body(body: bytes, content_encoding: str | None, max_bytes: int) -> bytes:
    """Decode identity/gzip/deflate body with an uncompressed size cap; fail closed otherwise."""
    enc = (content_encoding or "").strip().lower()
    if not enc or enc == "identity":
        if len(body) > max_bytes:
            raise MalformedWriteError(f"request body exceeds {max_bytes} bytes")
        return body
    if enc in ("gzip", "x-gzip"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as gz:
                out = gz.read(max_bytes + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise MalformedWriteError(f"invalid gzip body: {exc}") from exc
        if len(out) > max_bytes:
            raise MalformedWriteError(f"decoded gzip body exceeds {max_bytes} bytes")
        return out
    if enc == "deflate":
        try:
            dec = zlib.decompressobj()
            out = dec.decompress(body, max_bytes + 1)
            if dec.unconsumed_tail or len(out) > max_bytes:
                raise MalformedWriteError(
                    f"decoded deflate body exceeds {max_bytes} bytes"
                )
            out += dec.flush(max_bytes + 1 - len(out))
            if len(out) > max_bytes:
                raise MalformedWriteError(
                    f"decoded deflate body exceeds {max_bytes} bytes"
                )
            return out
        except zlib.error as exc:
            raise MalformedWriteError(f"invalid deflate body: {exc}") from exc
    raise MalformedWriteError(f"unsupported Content-Encoding {enc!r}")


def _resolve_graphql_repo_slug(
    variables: object, node_cache: RepoNodeCache | None
) -> str | None:
    if not isinstance(variables, Mapping) or node_cache is None:
        return None
    containers: list[Mapping[str, object]] = [variables]
    inp = variables.get("input")
    if isinstance(inp, Mapping):
        containers.append(inp)
    slugs: set[str] = set()
    for box in containers:
        for key in _GQL_ID_KEYS:
            val = box.get(key)
            if isinstance(val, str) and val:
                found = node_cache.get(val)
                if found is None:
                    return None
                slugs.add(found)
    return next(iter(slugs)) if len(slugs) == 1 else None


def _enrich_base64_contents(path: str, parsed: object, max_bytes: int) -> object:
    if not isinstance(parsed, dict):
        return parsed
    raw_content = parsed.get("content")
    if not isinstance(raw_content, str):
        return parsed
    encoding = parsed.get("encoding")
    is_contents_api = "/contents/" in path or path.endswith("/git/blobs")
    if not is_contents_api and encoding != "base64":
        return parsed
    if encoding is not None and encoding != "base64":
        return parsed
    try:
        decoded = base64.b64decode(raw_content.encode("ascii"), validate=False)
    except ValueError:
        return parsed
    if len(decoded) > max_bytes:
        raise MalformedWriteError(f"decoded base64 content exceeds {max_bytes} bytes")
    enriched = dict(parsed)
    enriched["_decoded_content"] = decoded.decode("utf-8", "replace")
    return enriched


def canonical_plan(
    *,
    method: str,
    host: str,
    path: str,
    query: str,
    repo_slug: str | None,
    content: Mapping[str, object],
    pr_head_owner: str | None = None,
    pr_head_redacted_content: Mapping[str, object] | None = None,
) -> InspectionPlan:
    """Build the plan for one write from its request line and inspected content."""

    def _serialize(body_map: Mapping[str, object]) -> bytes:
        payload_obj: dict[str, object] = {
            **body_map,
            "host": host.lower(),
            "method": method,
            "path": path,
        }
        if query:
            payload_obj["query"] = sorted(parse_qsl(query, keep_blank_values=True))
        return (
            json.dumps(payload_obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")

    return InspectionPlan(
        repo_slug=repo_slug,
        canonical_payload=_serialize(content),
        pr_head_owner=pr_head_owner,
        pr_head_redacted_payload=(
            _serialize(pr_head_redacted_content)
            if pr_head_redacted_content is not None
            else None
        ),
    )


def inspect_github_request(
    *,
    method: str,
    host: str,
    path: str,
    query: str,
    content_type: str | None,
    content_encoding: str | None,
    body: bytes,
    node_cache: RepoNodeCache | None = None,
    max_bytes: int = 8 * 1024 * 1024,
) -> InspectionPlan | None:
    """Return an InspectionPlan for outbound GitHub writes, or None for pass-through reads."""
    upper_method = method.upper()
    if upper_method in _READ_METHODS:
        return None

    clean_path = path or "/"
    is_graphql = upper_method == "POST" and clean_path.rstrip("/") == "/graphql"
    if not is_graphql and not body and not query:
        return None

    decoded = decode_body(body, content_encoding, max_bytes)
    repo_slug = extract_rest_repo_slug(clean_path)

    body_field: object
    if is_graphql:
        try:
            gql_doc = json.loads(decoded.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise MalformedWriteError(f"invalid GraphQL JSON body: {exc}") from exc
        if not isinstance(gql_doc, dict) or not isinstance(gql_doc.get("query"), str):
            raise MalformedWriteError(
                "GraphQL request must be a JSON object with string 'query'"
            )
        if not is_graphql_mutation(gql_doc["query"]):
            return None
        repo_slug = _resolve_graphql_repo_slug(gql_doc.get("variables"), node_cache)
        body_field = gql_doc
    else:
        ctype = (content_type or "").split(";", 1)[0].strip().lower()
        parsed_json: object | None = None
        if decoded and (
            ctype.endswith("+json") or ctype == "application/json" or not ctype
        ):
            try:
                parsed_json = json.loads(decoded.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                parsed_json = None
        if parsed_json is not None:
            body_field = _enrich_base64_contents(clean_path, parsed_json, max_bytes)
        else:
            body_field = decoded.decode("utf-8", "replace")

    pr_head = _redact_pr_head_owner(
        method=upper_method,
        path=clean_path,
        is_graphql=is_graphql,
        body_field=body_field,
    )
    return canonical_plan(
        method=upper_method,
        host=host,
        path=clean_path,
        query=query,
        repo_slug=repo_slug,
        content={"body": body_field},
        pr_head_owner=pr_head[0] if pr_head is not None else None,
        pr_head_redacted_content={"body": pr_head[1]} if pr_head is not None else None,
    )


def format_block_response(message: str, *, is_graphql: bool) -> bytes:
    """Serialize a GitHub-compatible JSON error body for gh CLI and T3 GitHubHttpClient."""
    payload: dict[str, object] = {"message": message}
    if is_graphql:
        payload["errors"] = [{"message": message}]
    return (json.dumps(payload, ensure_ascii=True) + "\n").encode("ascii")
