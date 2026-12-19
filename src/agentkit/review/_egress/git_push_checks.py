"""Host-configured classifier checks and diff-hash-bound ACK handling for git-push-gate."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, TextIO

from agentkit.review import AgentKitReviewError, GitTarget, RunnerFn
from agentkit.review._config import PushGateCheck
from agentkit.review._git import merge_base, run_git
from agentkit.review._workflow.run import execute_classify

PUSH_ACK_ENV = "AGENTKIT_REVIEW_PUSH_ACK"
_DIFF_ARGS = (
    "--binary",
    "--full-index",
    "--no-renames",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)


def compute_git_diff_bytes(
    repo_path: Path, base_commit: str, head_commit: str
) -> bytes:
    """Return canonical git diff bytes for merge_base(base_commit, head_commit)..head_commit."""
    diff_base = merge_base(repo_path, base_commit, head_commit)
    return run_git(
        repo_path,
        "diff-tree",
        "-r",
        "-p",
        *_DIFF_ARGS,
        diff_base,
        head_commit,
    ).stdout


def compute_push_ack_token(classifier: str, diff_bytes: bytes) -> str:
    """Return a deterministic diff-hash-bound ACK token for one push-gate classifier."""
    h = hashlib.sha256(b"agentkit-review-push-ack/1\n")
    h.update(classifier.encode("utf-8"))
    h.update(b"\0")
    h.update(diff_bytes)
    return h.hexdigest()[:16]


def parse_push_ack_tokens(raw: str | None) -> frozenset[str]:
    """Parse comma- or whitespace-separated ACK tokens from AGENTKIT_REVIEW_PUSH_ACK."""
    return frozenset((raw or "").replace(",", " ").split())


class BranchCheck(NamedTuple):
    ref: str
    target: GitTarget
    check: PushGateCheck
    token: str | None


def branch_checks(
    ref: str, target: GitTarget, checks: Sequence[PushGateCheck]
) -> list[BranchCheck]:
    diff = compute_git_diff_bytes(target.repo, target.base, target.head)
    if not diff:
        return []
    return [
        BranchCheck(
            ref,
            target,
            check,
            compute_push_ack_token(check.classifier, diff) if check.allow_ack else None,
        )
        for check in checks
    ]


def run_push_gate_checks(
    *,
    checks: Sequence[BranchCheck],
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
    err_out: TextIO,
) -> bool:
    """Run host-only [[push_gate.checks]] classifiers over full branch GitTarget diffs."""
    acknowledged = parse_push_ack_tokens(os.environ.get(PUSH_ACK_ENV)).intersection(
        item.token for item in checks if item.token is not None
    )
    for ref, target, check, token in checks:
        if token in acknowledged:
            continue
        error = (
            f"error: git push blocked by push gate check {check.classifier!r} for {ref}"
        )
        try:
            result = execute_classify(
                check.classifier,
                target,
                host_config=host_config,
                attachments={},
                runner_override=runner_override,
                host_only=True,
            )
        except (
            AgentKitReviewError,
            OSError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            print(
                f"{error} (checker failed): {type(exc).__name__}: {exc}", file=err_out
            )
            return False

        if result.status != "ok" or result.choice is None:
            detail = result.reason or result.status
            print(f"{error} (checker {result.status}): {detail}", file=err_out)
            return False

        if result.choice in check.block_choices:
            print(f"{error} ({result.choice}): {result.reason}", file=err_out)
            if token is not None:
                if result.reminder:
                    print(result.reminder, file=err_out)
                retry = ",".join(sorted(acknowledged | {token}))
                print(
                    f"To push this exact diff anyway, rerun with: {PUSH_ACK_ENV}={retry}",
                    file=err_out,
                )
            return False
    return True
