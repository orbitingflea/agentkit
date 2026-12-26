"""End-to-end checks for review gate policies and concurrent privacy decisions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from egress_support import (
    GATE_ALL_REMOTES,
    check_push,
    commit,
    git,
    init_pair,
    leak_runner,
)

from agentkit.agent import SecretScrubber
from agentkit.review import (
    PathTarget,
    SeatRequest,
    SeatResult,
    classify,
    privacy_check,
    privacy_recheck,
)
from agentkit.review._egress import PUSH_REBUTTAL_ENV
from agentkit.review._egress.git_push_args import parse_git_push_args, prepare_push_args
from agentkit.review._store import read_privacy_verdict_by_id, save_privacy_verdict
from agentkit.review._workflow import privacy
from agentkit.review._workflow.privacy_snapshot import load_recheck_snapshot


@pytest.mark.parametrize("end", ["--", "--end-of-options"])
def test_push_positionals_are_never_options(end: str) -> None:
    args = [end, "--dry-run", "--help", "--no-verify"]
    parsed = parse_git_push_args(["push", *args])
    assert not parsed.is_dry_run and not parsed.is_help
    assert prepare_push_args(args, force_dry_run=True) == (
        ["--dry-run", "--verify", *args],
        False,
    )
    assert parse_git_push_args(["push", "--push-option", end, "-n"]).is_dry_run


def test_end_of_options_allows_verified_push(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = init_pair(tmp_path)
    head = commit(work, "file", "text", "base")
    host = host_config_writer.privacy(extra_toml=GATE_ALL_REMOTES)
    prompts: list[str] = []
    assert check_push(
        host,
        leak_runner(prompts),
        work,
        "--end-of-options",
        "origin",
        "main",
        execute=True,
    ) == (0, "")
    assert prompts and git(bare, "rev-parse", "main") == head


def test_push_ties_block_and_rule_edits_keep_the_same_rebuttal(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PUSH_REBUTTAL_ENV, raising=False)
    _, work = init_pair(tmp_path)
    commit(work, "file", "text", "base")
    git(work, "push", "origin", "main")
    commit(work, "file", "new", "edit")
    rules = tmp_path / "rules.md"
    rules.write_text("first", encoding="utf-8")
    host = host_config_writer(
        runs_database=tmp_path / "runs.sqlite",
        profiles={name: ("fake", name) for name in ("fast", "a", "b")},
        panel={"finders": ["a"], "voters": ["b"], "classifiers": ["a", "b"]},
        extra_toml=GATE_ALL_REMOTES
        + (
            '[classifiers.test]\nquestion = "OK?"\nrules = ["rules.md"]\n'
            'choices = [{name="ok", meaning="allow"}, {name="clean", meaning="block"}]\n'
            '[[push_gate.checks]]\nclassifier = "test"\nblock_choices = ["clean"]\nrebuttal_template = "checked {reason}"\n'
        ),
    )
    calls: list[str] = []

    def run(req: SeatRequest) -> SeatResult:
        if req.seat.name == "fast":
            return SeatResult(reply='{"choice":"clean","reason":"ok"}')
        calls.append(req.prompt)
        choice = (
            "ok" if req.seat.name == "a" or "## Rebuttal" in req.prompt else "clean"
        )
        return SeatResult(reply=json.dumps({"choice": choice, "reason": "vote"}))

    for _ in range(2):
        rc, err = check_push(host, run, work, "origin", "main")
        assert rc == 1 and "(clean)" in err
    assert len(calls) == 2
    monkeypatch.setenv(PUSH_REBUTTAL_ENV, "checked source")
    assert check_push(host, run, work, "origin", "main") == (0, "")
    assert len(calls) == 4
    monkeypatch.delenv(PUSH_REBUTTAL_ENV)
    assert check_push(host, run, work, "origin", "main") == (0, "")
    assert len(calls) == 4
    rules.write_text("second", encoding="utf-8")
    assert check_push(host, run, work, "origin", "main") == (0, "")
    assert len(calls) == 4
    result = classify(
        "test",
        PathTarget(work / "file"),
        host_config=host,
        runner_override={"fake": run},
    )
    assert result.choice == "ok"


def test_recovered_slot_does_not_escalate_other_failures(
    tmp_path: Path, host_config_writer: Any
) -> None:
    doc = tmp_path / "doc"
    doc.write_text("content", encoding="utf-8")
    host = host_config_writer.privacy(
        retries=(),
        extra_toml=(
            '[privacy_check]\nmode = "inline"\nclassifiers = [["fast", "alt"], "strong"]\n'
            'recheck_classifier = "alt"\n'
        ),
    )

    def run(req: SeatRequest) -> SeatResult:
        if req.seat.name == "alt":
            return SeatResult(reply='{"choice":"clean","reason":"fallback"}')
        return SeatResult(
            error_kind="input_too_large" if req.seat.name == "fast" else "timed_out",
            error_message="failed",
        )

    result = privacy_check(
        PathTarget(doc), host_config=host, runner_override={"fake": run}
    )
    assert result.status == "partial" and len(result.call_ids) == 3
    assert {f.seat for f in result.step_failures} == {"fast", "strong"}


def test_privacy_ties_and_runtime_escalation_race(
    tmp_path: Path, host_config_writer: Any
) -> None:
    doc = tmp_path / "doc"
    doc.write_text("content", encoding="utf-8")
    db = tmp_path / "runs.sqlite"
    host = host_config_writer.privacy(
        runs_database=db,
        retries=(),
        extra_toml=(
            '[privacy_check]\nmode = "inline"\nclassifiers = ["fast", "alt"]\n'
            'recheck_classifier = "strong"\n'
            'choices = [{name="clean", meaning="allow"}, {name="leak", meaning="block"}]\n'
        ),
    )
    clean = SeatResult(reply='{"choice":"clean","reason":"ok"}')
    leak = SeatResult(reply='{"choice":"leak","reason":"blocked"}')
    target = PathTarget(doc)
    blocked_ids: list[str] = []

    def race(req: SeatRequest) -> SeatResult:
        if req.seat.name == "fast":
            return SeatResult(error_kind="input_too_large", error_message="too long")
        if req.seat.name == "strong":
            blocked = privacy_check(
                target,
                host_config=host,
                runner_override={
                    "fake": lambda r: clean if r.seat.name == "fast" else leak
                },
            )
            assert blocked.choice == "leak" and blocked.verdict_id
            assert load_recheck_snapshot(db, blocked.verdict_id) is not None
            blocked_ids.append(blocked.verdict_id)
        return clean

    result = privacy_check(target, host_config=host, runner_override={"fake": race})
    assert result.choice == "clean" and result.verdict_stage == "recheck"
    assert blocked_ids == [result.verdict_id]
    assert load_recheck_snapshot(db, blocked_ids[0]) is None


def test_cached_fast_pass_scrubs_reminders_and_yields_to_recheck(
    tmp_path: Path, host_config_writer: Any
) -> None:
    doc = tmp_path / "doc"
    doc.write_text("content", encoding="utf-8")
    db = tmp_path / "runs.sqlite"
    secret = "sk-harness-secret-token-987654321"
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"token": secret}), encoding="utf-8")
    host = host_config_writer.privacy(
        runs_database=db,
        extra_toml=(
            f'[harnesses.claude]\nauth_files = ["{auth}"]\n'
            '[privacy_check]\nclassifier = "fast"\nrecheck_classifier = "strong"\n'
            f'choices = [{{name="clean", meaning="allow", reminder="check {secret}"}}, {{name="leak", meaning="block"}}]\n'
        ),
    )
    result = privacy_check(
        PathTarget(doc),
        host_config=host,
        runner_override={
            "fake": lambda _: SeatResult(reply='{"choice":"clean","reason":"ok"}')
        },
    )
    assert result.verdict_id
    original = read_privacy_verdict_by_id(db, result.verdict_id)
    assert original is not None
    cached = privacy_recheck(verdict_id=result.verdict_id, host_config=host)
    assert cached.reminder and secret not in cached.reminder
    late = replace(original, stage="recheck", choice="leak", run_id="late")
    assert save_privacy_verdict(db, late, SecretScrubber()) == late
    assert save_privacy_verdict(db, original, SecretScrubber()) == late


def test_recheck_can_finish_while_fast_snapshot_is_being_written(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = tmp_path / "doc"
    doc.write_text("content", encoding="utf-8")
    db = tmp_path / "runs.sqlite"
    host = host_config_writer.privacy(
        runs_database=db,
        extra_toml='[privacy_check]\nclassifier = "fast"\nrecheck_classifier = "strong"\n',
    )
    target = PathTarget(doc)
    save = privacy.save_recheck_snapshot

    def finish_before_snapshot(*args: Any) -> None:
        privacy_recheck(
            target, host_config=host, runner_override={"fake": leak_runner()}
        )
        save(*args)

    monkeypatch.setattr(privacy, "save_recheck_snapshot", finish_before_snapshot)
    result = privacy_check(
        target,
        host_config=host,
        runner_override={
            "fake": lambda _: SeatResult(reply='{"choice":"leak","reason":"blocked"}')
        },
    )
    assert result.verdict_stage == "recheck" and result.choice == "clean"
    assert result.verdict_id and load_recheck_snapshot(db, result.verdict_id) is None


def test_push_recheck_blocks_despite_overlapping_fast_pass(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = init_pair(tmp_path)
    base = commit(work, "file", "public", "base")
    git(work, "push", "origin", "main")
    commit(work, "file", "private", "edit")
    host = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        retries=(),
        extra_toml=GATE_ALL_REMOTES + 'recheck_classifier = "strong"\n',
    )
    calls: list[str] = []

    def race(req: SeatRequest) -> SeatResult:
        calls.append(req.seat.name)
        if req.seat.name == "fast":
            return SeatResult(error_kind="input_too_large", error_message="too long")
        assert check_push(host, leak_runner(), work, "origin", "main") == (0, "")
        return SeatResult(reply='{"choice":"leak","reason":"private edit"}')

    for _ in range(2):
        rc, err = check_push(host, race, work, "origin", "main", execute=True)
        assert rc == 1 and "private edit" in err
        assert git(bare, "rev-parse", "main") == base
    assert calls == ["fast", "strong"]
