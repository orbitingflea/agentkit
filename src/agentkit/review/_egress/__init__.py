"""Transparent GitHub HTTP egress proxy and git push privacy gate."""

from __future__ import annotations

from agentkit.review._egress.git_push import (
    ParsedPushCommand,
    PushRefUpdate,
    classify_git_remote,
    parse_git_push_args,
    run_git_push_gate,
)
from agentkit.review._egress.git_push_checks import (
    PUSH_ACK_ENV,
    compute_push_ack_token,
    parse_push_ack_tokens,
    run_push_gate_checks,
)
from agentkit.review._egress.git_wrapper import GIT_WRAPPER_SCRIPT, render_git_wrapper
from agentkit.review._egress.github_http import (
    InspectionPlan,
    MalformedWriteError,
    RepoNodeCache,
    extract_rest_repo_slug,
    format_block_response,
    inspect_github_request,
    is_graphql_mutation,
)
from agentkit.review._egress.proxy import (
    PrivacyProxyServer,
    UpstreamForwarder,
    UpstreamRequest,
    UpstreamResponse,
    serve_privacy_proxy,
)

__all__ = [
    "GIT_WRAPPER_SCRIPT",
    "PUSH_ACK_ENV",
    "InspectionPlan",
    "MalformedWriteError",
    "ParsedPushCommand",
    "PrivacyProxyServer",
    "PushRefUpdate",
    "RepoNodeCache",
    "UpstreamForwarder",
    "UpstreamRequest",
    "UpstreamResponse",
    "classify_git_remote",
    "compute_push_ack_token",
    "extract_rest_repo_slug",
    "format_block_response",
    "inspect_github_request",
    "is_graphql_mutation",
    "parse_git_push_args",
    "parse_push_ack_tokens",
    "render_git_wrapper",
    "run_git_push_gate",
    "run_push_gate_checks",
    "serve_privacy_proxy",
]
