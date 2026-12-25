"""Transparent GitHub HTTP egress proxy and git push privacy gate."""

from __future__ import annotations

from agentkit.review._egress.git_push import run_git_push_gate
from agentkit.review._egress.git_push_args import (
    classify_git_remote,
    parse_git_push_args,
)
from agentkit.review._egress.git_push_checks import PUSH_REBUTTAL_ENV
from agentkit.review._egress.git_wrapper import render_git_wrapper
from agentkit.review._egress.github_http import (
    MalformedWriteError,
    RepoNodeCache,
    inspect_github_request,
    is_graphql_mutation,
)
from agentkit.review._egress.http_wire import UpstreamRequest, UpstreamResponse
from agentkit.review._egress.proxy import PrivacyProxyServer, serve_privacy_proxy

__all__ = [
    "PUSH_REBUTTAL_ENV",
    "MalformedWriteError",
    "PrivacyProxyServer",
    "RepoNodeCache",
    "UpstreamRequest",
    "UpstreamResponse",
    "classify_git_remote",
    "inspect_github_request",
    "is_graphql_mutation",
    "parse_git_push_args",
    "render_git_wrapper",
    "run_git_push_gate",
    "serve_privacy_proxy",
]
