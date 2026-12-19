"""Host-configured classifier checks for git-push-gate; a rejection sticks to its diff and gets one rebuttal."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Formatter
from typing import Literal, NamedTuple, TextIO

from agentkit._markdown import render
from agentkit.review import AgentKitReviewError, GitTarget, RunnerFn
from agentkit.review._config import HostConfig, PushGateCheck
from agentkit.review._git import merge_base, run_git
from agentkit.review._runner import initial_scrubber
from agentkit.review._store import (
    PrivacyVerdict,
    now_utc_iso,
    read_privacy_verdict,
    save_privacy_verdict,
)
from agentkit.review._workflow.run import execute_classify

PUSH_REBUTTAL_ENV = "AGENTKIT_REVIEW_PUSH_REBUTTAL"


def compute_git_diff_bytes(
    repo_path: Path, base_commit: str, head_commit: str
) -> bytes:
    """Return raw change records for merge_base(base_commit, head_commit)..head_commit."""
    diff_base = merge_base(repo_path, base_commit, head_commit)
    return run_git(
        repo_path,
        "diff-tree",
        "-r",
        "-z",
        "--raw",
        "--no-abbrev",
        "--no-renames",
        diff_base,
        head_commit,
    ).stdout


def push_verdict_key(classifier: str, diff_bytes: bytes) -> str:
    """Return the ledger key of one push-gate classifier over one code change."""
    h = hashlib.sha256(b"agentkit-review-push-verdict/1\n")
    h.update(classifier.encode("utf-8"))
    h.update(b"\0")
    h.update(diff_bytes)
    return h.hexdigest()


def rebuttal_pattern(template: str) -> re.Pattern[str]:
    """Compile a rebuttal template: `{slot}` takes any text, `{slot:a|b}` one listed option."""
    parts: list[str] = []
    for literal, slot, options, _ in Formatter().parse(" ".join(template.split())):
        parts.append(re.escape(literal))
        if slot is not None:
            parts.append(
                f"(?:{'|'.join(map(re.escape, options.split('|')))})"
                if options
                else ".+?"
            )
    return re.compile("".join(parts))


class BranchCheck(NamedTuple):
    ref: str
    target: GitTarget
    check: PushGateCheck
    key: str


def branch_checks(
    ref: str, target: GitTarget, checks: Sequence[PushGateCheck]
) -> list[BranchCheck]:
    diff = compute_git_diff_bytes(target.repo, target.base, target.head)
    if not diff:
        return []
    return [
        BranchCheck(ref, target, check, push_verdict_key(check.classifier, diff))
        for check in checks
    ]


def _print_block(
    error: str,
    check: PushGateCheck,
    host: HostConfig,
    choice: str,
    reason: str,
    *,
    recheck: bool,
    err_out: TextIO,
) -> None:
    print(f"{error} ({choice}): {reason}", file=err_out)
    if recheck:
        print(
            "The rebuttal was rejected. Change the code before pushing again.",
            file=err_out,
        )
    elif check.rebuttal_template:
        reminder = next(
            (
                c.reminder
                for c in host.classifiers[check.classifier].choices
                if c.name == choice
            ),
            None,
        )
        if reminder:
            print(reminder, file=err_out)
        print(
            f"To rebut once, rerun the push with {PUSH_REBUTTAL_ENV} set to "
            f"this sentence with every {{slot}} filled: {check.rebuttal_template}",
            file=err_out,
        )


def _save_verdict(
    db: Path,
    key: str,
    classifier: str,
    stage: Literal["fast", "recheck"],
    choice: str,
    reason: str,
    run_id: str,
    host: HostConfig,
) -> PrivacyVerdict:
    now = now_utc_iso()
    return save_privacy_verdict(
        db,
        PrivacyVerdict(
            payload_hash=key,
            rules_digest=classifier,
            repo_slug="",
            verdict_id=uuid.uuid4().hex[:16],
            stage=stage,
            choice=choice,
            reason=reason,
            run_id=run_id,
            created_at=now,
            updated_at=now,
        ),
        initial_scrubber(host.harnesses),
    )


def _run_one_check(
    item: BranchCheck,
    *,
    error: str,
    rebuttal: str,
    host: HostConfig,
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
    err_out: TextIO,
) -> bool:
    _, target, check, key = item

    def _classify(addendum: str | None = None) -> tuple[str, str, str] | None:
        result = execute_classify(
            check.classifier,
            target,
            host_config=host_config,
            attachments={},
            runner_override=runner_override,
            host_only=True,
            addendum=addendum,
        )
        if result.status != "ok" or result.choice is None:
            detail = result.reason or result.status
            print(f"{error} (checker {result.status}): {detail}", file=err_out)
            return None
        return result.choice, result.reason, result.run_id

    db = host.runs_database
    if db is None:
        outcome = _classify()
        if outcome is None:
            return False
        choice, reason, _ = outcome
        if choice in check.block_choices:
            _print_block(
                error, check, host, choice, reason, recheck=False, err_out=err_out
            )
            return False
        return True

    verdict = read_privacy_verdict(db, key, check.classifier, "")
    if verdict is None:
        outcome = _classify()
        if outcome is None:
            return False
        choice, reason, run_id = outcome
        if choice not in check.block_choices:
            return True
        verdict = _save_verdict(
            db, key, check.classifier, "fast", choice, reason, run_id, host
        )
    elif verdict.stage == "fast" and check.rebuttal_template and rebuttal:
        if not rebuttal_pattern(check.rebuttal_template).fullmatch(rebuttal):
            print(
                f"{error}: the rebuttal does not match the template: "
                f"{check.rebuttal_template}",
                file=err_out,
            )
            return False
        addendum = render(
            "review/rebuttal", objection=verdict.reason, rebuttal=rebuttal
        )
        outcome = _classify(addendum)
        if outcome is None:
            return False
        choice, reason, run_id = outcome
        verdict = _save_verdict(
            db, key, check.classifier, "recheck", choice, reason, run_id, host
        )

    if verdict.choice not in check.block_choices:
        return True
    _print_block(
        error,
        check,
        host,
        verdict.choice,
        verdict.reason,
        recheck=verdict.stage == "recheck",
        err_out=err_out,
    )
    return False


def run_push_gate_checks(
    *,
    checks: Sequence[BranchCheck],
    host: HostConfig,
    host_config: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
    err_out: TextIO,
) -> bool:
    """Run host-only [[push_gate.checks]] classifiers over full branch GitTarget diffs."""
    rebuttal = " ".join(os.environ.get(PUSH_REBUTTAL_ENV, "").split())
    for item in checks:
        error = (
            f"error: git push blocked by push gate check "
            f"{item.check.classifier!r} for {item.ref}"
        )
        try:
            if not _run_one_check(
                item,
                error=error,
                rebuttal=rebuttal,
                host=host,
                host_config=host_config,
                runner_override=runner_override,
                err_out=err_out,
            ):
                return False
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
    return True
