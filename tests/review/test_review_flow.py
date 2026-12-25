"""Tests for find-dedupe-vote workflow, verdict quantiles, labels, and reminders."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from run_reader import read_run

from agentkit.review import (
    ConfigError,
    PathTarget,
    RefusalError,
    ReviewResult,
    RunnerFn,
    SeatRequest,
    SeatResult,
    classify,
    review,
)
from agentkit.review._cli import EXIT_OK, exit_code_for
from agentkit.review._workflow import _serialize_outcome
from agentkit.review._workflow.flows import _combine_verdicts

_ORDER = ("not_real", "pre_existing", "nit", "important")
_NR, _PE, _NI, _IM = _ORDER
_UN = "unsure"


def _seat_a_runner(
    scripted_runner: Any, issues: list[dict[str, str]], vote: Any = None
) -> Any:
    stages: dict[str, Any] = {
        "find": lambda req: {"issues": issues if req.seat.name == "a" else []},
        "dedupe": {"duplicates": []},
    }
    if vote is not None:
        stages["vote"] = vote
    return scripted_runner(by_stage=stages)


def _votes_for(
    scripted_runner: Any,
    prompt: str,
    verdict_fn: Callable[[dict[str, Any]], str],
    reason: str = "r",
) -> list[dict[str, str]]:
    return [
        {"id": obj["id"], "verdict": verdict_fn(obj), "reason": reason}
        for obj in scripted_runner.finding_lines(prompt)
    ]


def _saved_config_paths(runs_db: Path, run_id: str) -> set[str]:
    saved = read_run(runs_db, run_id)
    assert saved is not None
    return {d.path for d in saved.config_files}


def test_find_dedupe_vote_end_to_end_extra_rules_and_archived_files(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    runs_db = tmp_path / "state" / "runs.sqlite"
    extra, priv = tmp_path / "private_check.md", tmp_path / "priv_only.md"
    extra.write_text("SECRET_PATTERN_RULE\n", encoding="utf-8")
    priv.write_text("PRIVACY_ONLY_RULE\n", encoding="utf-8")
    host_toml = host_config_writer.sample(
        runs_database=runs_db, extra_rules=[extra], privacy_rules=[priv]
    )

    def _no_suggestion(prompt: str) -> None:
        assert '"suggestion"' not in prompt and "ignored extra field" not in prompt

    def find_reply(req: SeatRequest) -> dict[str, object]:
        assert "SECRET_PATTERN_RULE" in req.prompt
        assert "PRIVACY_ONLY_RULE" not in req.prompt and "`/code`" in req.prompt
        assert '"section"' not in req.prompt and '"suggestion"' not in req.prompt
        assert "Describe only the problem, and do not suggest a fix." in req.prompt
        issue = {"location": "hello.py:2", "problem": f"changed by {req.seat.name}"}
        if req.seat.name == "b":
            issue["suggestion"] = "ignored extra field"
        return {"issues": [issue]}

    def dedupe_reply(req: SeatRequest) -> dict[str, object]:
        _no_suggestion(req.prompt)
        return {"duplicates": [{"keep": "I01", "drop": ["I02"]}]}

    def vote_reply(req: SeatRequest) -> dict[str, object]:
        _no_suggestion(req.prompt)
        v = "nit" if req.seat.name == "a" else "important"
        return {"votes": [{"id": "I01", "verdict": v, "reason": "r"}]}

    target = git_repo.target()
    rev_runner = scripted_runner(
        by_stage={"find": find_reply, "dedupe": dedupe_reply, "vote": vote_reply}
    )
    res = review(target, host_config=host_toml, runner_override=rev_runner.override())
    assert res.status == "ok" and len(res.findings) == 1
    assert res.findings[0].verdict == "nit" and res.findings[0].blocking is False
    assert len(res.findings[0].duplicates) == 1
    findings_json = _serialize_outcome(res)["findings"]
    assert (
        isinstance(findings_json, list) and "duplicate_details" not in findings_json[0]
    )
    from agentkit.review._workflow.run import execute_review

    cached = execute_review(
        git_repo.target(),
        host_config=host_toml,
        attachments={},
        runner_override=rev_runner.override(),
        reuse_cached_ok=True,
    )
    assert cached.run_id == res.run_id
    assert cached.findings[0].duplicates == res.findings[0].duplicates
    assert isinstance(findings_json, list)
    assert "section" not in findings_json[0] and "suggestion" not in findings_json[0]

    rev_paths = _saved_config_paths(runs_db, res.run_id)
    assert {"rules.md", str(extra.resolve())} <= rev_paths
    assert {"risk.md", str(priv.resolve())}.isdisjoint(rev_paths)

    cls_runner = scripted_runner({"choice": "merge", "reason": "ok"})
    cls_res = classify(
        "risk", target, host_config=host_toml, runner_override=cls_runner.override()
    )
    assert cls_runner.prompts and "SECRET_PATTERN_RULE" not in cls_runner.prompts[0]
    assert "RISK_RULE_TEXT" in cls_runner.prompts[0]
    cls_paths = _saved_config_paths(runs_db, cls_res.run_id)
    assert "risk.md" in cls_paths
    assert {"rules.md", str(extra.resolve()), str(priv.resolve())}.isdisjoint(cls_paths)


def test_quantile_one_dropped_findings_and_blocking_exit_zero(
    git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample(
        git_repo.SAMPLE_PROJECT.replace("vote_quantile = 0", "vote_quantile = 1")
    )

    def vote_reply(req: SeatRequest) -> str:
        votes = _votes_for(
            scripted_runner,
            req.prompt,
            lambda o: (
                "drop"
                if o["problem"] == "noise"
                else ("nit" if req.seat.name == "a" else "important")
            ),
        )
        return f'Here {{prose}}:\n```json\n{json.dumps({"votes": votes})}\n```'

    runner = _seat_a_runner(
        scripted_runner,
        [
            {"location": "hello.py:1", "problem": "real issue"},
            {"location": "hello.py:2", "problem": "noise"},
        ],
        vote_reply,
    )
    res = review(
        git_repo.target(),
        host_config=host_config_writer.sample(),
        runner_override=runner.override(),
    )
    assert res.status == "ok" and len(res.findings) == 1 and len(res.dropped) == 1
    assert res.findings[0].verdict == "important" and res.findings[0].blocking is True
    assert res.dropped[0].verdict == "drop" and exit_code_for(res) == EXIT_OK


@pytest.mark.parametrize(
    ("panel_q", "project_q", "fail_c", "expected"),
    [
        (0.5, None, False, "nit"),
        (None, None, False, "nit"),
        (1, None, False, "important"),
        (0.5, 0, False, "drop"),
        (0, 0.5, False, "nit"),
        (0.5, None, True, "drop"),
    ],
)
def test_vote_quantile_resolution(
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
    panel_q: float | None,
    project_q: float | None,
    fail_c: bool,
    expected: str,
) -> None:
    line = "" if project_q is None else f"vote_quantile = {project_q}"
    git_repo.seed_sample(git_repo.SAMPLE_PROJECT.replace("vote_quantile = 0", line))
    panel: dict[str, object] = {**host_config_writer.PANEL, "voters": ["a", "b", "c"]}
    if panel_q is not None:
        panel["vote_quantile"] = panel_q
    host_toml = host_config_writer.sample(
        profiles=host_config_writer.PROFILES_3, panel=panel
    )
    pick = {"a": "drop", "b": "nit", "c": "important"}

    def vote_reply(req: SeatRequest) -> SeatResult | dict[str, object]:
        if fail_c and req.seat.name == "c":
            return SeatResult(error_kind="cli_exit_nonzero", error_message="boom")
        return {
            "votes": _votes_for(
                scripted_runner, req.prompt, lambda _o: pick[req.seat.name]
            )
        }

    runner = _seat_a_runner(
        scripted_runner, [{"location": "hello.py:1", "problem": "p"}], vote_reply
    )
    res = review(
        git_repo.target(), host_config=host_toml, runner_override=runner.override()
    )
    (jf,) = (*res.findings, *res.dropped)
    assert jf.verdict == expected and res.status == ("partial" if fail_c else "ok")
    assert sorted(v.seat for v in jf.votes) == (
        ["a", "b"] if fail_c else ["a", "b", "c"]
    )


@pytest.mark.parametrize(
    ("ballots", "expected"),
    [
        ([_NI], [_NI] * 5),
        ([_IM, _NR], [_NR, _NR, _NR, _NR, _IM]),
        ([_IM, _PE, _NR], [_NR, _NR, _PE, _PE, _IM]),
        ([_NI, _IM, _NR, _PE], [_NR, _NR, _PE, _NI, _IM]),
        ([_IM, _NR, _NI, _PE, _NI], [_NR, _PE, _NI, _NI, _IM]),
    ],
)
def test_combine_verdicts_picks_floor_quantile_index(
    ballots: list[str], expected: list[str]
) -> None:
    qs = (0, 0.25, 0.5, 0.75, 1)
    assert [_combine_verdicts(ballots, _ORDER, _UN, q) for q in qs] == expected


@pytest.mark.parametrize(
    ("ballots", "expected"),
    [
        ([_NR, _IM, _UN], _NR),
        ([_IM, _UN, _UN], _IM),
        ([_PE, _NI, _UN], _PE),
        ([_UN, _UN, _UN], _UN),
    ],
)
def test_combine_verdicts_ignores_abstain_ballots(
    ballots: list[str], expected: str
) -> None:
    assert _combine_verdicts(ballots, _ORDER, _UN, 0.5) == expected


def test_combine_verdicts_index_is_exact_for_decimal_quantiles() -> None:
    # 0.58 * 50 is 28.999999999999996 in floats; the exact index is 29.
    assert _combine_verdicts([_NI] * 29 + [_IM] * 22, _ORDER, None, 0.58) == _IM


def _default_label_case(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, runner: RunnerFn
) -> tuple[ReviewResult, Path]:
    git_repo.seed_sample('[code_review]\nrules = ["rules.md"]\n')
    runs_db = tmp_path / "state" / "runs.sqlite"
    host_toml = host_config_writer.sample(
        runs_database=runs_db,
        profiles=host_config_writer.PROFILES_3,
        panel={**host_config_writer.PANEL, "voters": ["a", "b", "c"]},
    )
    res = review(
        git_repo.target(), host_config=host_toml, runner_override={"fake": runner}
    )
    return res, runs_db


def test_default_labels_route_abstain_and_mask_vote_reasons(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    secret = "vote_reason_secret_0123456789"
    picks = {
        "tie": {"a": _NR, "b": _IM, "c": _UN},
        "lone": {"a": _IM, "b": _UN, "c": _UN},
        "old": {"a": _PE, "b": _NI, "c": _UN},
        "unclear": {"a": _UN, "b": _UN, "c": _UN},
    }

    def vote_reply(req: SeatRequest) -> SeatResult:
        assert "non-empty `reason`" in req.prompt
        for label in (*_ORDER, _UN):
            assert f"\n- `{label}`: " in req.prompt
        votes = _votes_for(
            scripted_runner,
            req.prompt,
            lambda o: picks[o["problem"]][req.seat.name],
            reason=f"saw {secret}" if req.seat.name == "c" else "because",
        )
        return SeatResult(reply=json.dumps({"votes": votes}), secrets=(secret,))

    runner = _seat_a_runner(
        scripted_runner,
        [
            {"location": f"hello.py:{i}", "problem": name}
            for i, name in enumerate(picks, start=1)
        ],
        vote_reply,
    )
    res, runs_db = _default_label_case(tmp_path, git_repo, host_config_writer, runner)
    assert res.status == "ok"
    got = {
        jf.finding.problem: (jf.verdict, jf.blocking, kept)
        for kept, group in ((True, res.findings), (False, res.dropped))
        for jf in group
    }
    assert got == {
        "tie": (_NR, False, False),
        "lone": (_IM, True, True),
        "old": (_PE, False, True),
        "unclear": (_UN, False, False),
    }
    saved = read_run(runs_db, res.run_id)
    assert saved is not None
    for raw in (_serialize_outcome(res), saved.outcome):
        doc: Any = json.loads(json.dumps(raw))
        assert secret not in json.dumps(doc)
        (jf,) = doc["findings"][:1]
        assert set(jf) >= {"verdict", "blocking", "duplicates", "votes"}
        reasons = {v["seat"]: v["reason"] for v in jf["votes"]}
        assert reasons["c"] == "saw " + "*" * len(secret)
        assert sorted(d["verdict"] for d in doc["dropped"]) == [_NR, _UN]


def test_blank_vote_reason_is_retried_then_fails_the_seat(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    vote_prompts: dict[str, list[str]] = {"a": [], "b": [], "c": []}

    def vote_reply(req: SeatRequest) -> dict[str, object]:
        vote_prompts[req.seat.name].append(req.prompt)
        blank = req.seat.name == "c" or (req.seat.name == "a" and req.attempt == 1)
        vote = {"id": "I01", "verdict": "nit"}
        if not blank:
            vote["reason"] = "real problem"
        elif req.seat.name == "a":
            vote["reason"] = "   "
        return {"votes": [vote]}

    runner = _seat_a_runner(
        scripted_runner, [{"location": "hello.py:1", "problem": "p"}], vote_reply
    )
    res, _ = _default_label_case(tmp_path, git_repo, host_config_writer, runner)
    assert res.status == "partial"
    assert [(f.stage, f.seat) for f in res.step_failures] == [("vote", "c")]
    assert "reason" in res.step_failures[0].error
    (jf,) = res.findings
    assert [(v.seat, v.reason) for v in jf.votes] == [
        ("a", "real problem"),
        ("b", "real problem"),
    ]
    assert len(vote_prompts["a"]) == 2 and "votes[0].reason" in vote_prompts["a"][1]
    assert len(vote_prompts["c"]) == 3


@pytest.mark.parametrize(
    ("outcome_kind", "host_lines", "proj_lines", "expected"),
    [
        ("zero", "", "", None),
        ("blocking", "", "", None),
        ("zero", 'pass_reminder = "host pass"\n', "", "host pass"),
        ("nit", 'pass_reminder = "host pass"\n', "", "host pass"),
        ("blocking", 'fail_reminder = "host fail"\n', "", "host fail"),
        (
            "blocking",
            'fail_reminder = "host fail"\n',
            'fail_reminder = "repo fail"\n',
            "repo fail",
        ),
        ("zero", 'pass_reminder = "host pass"\n', 'pass_reminder = ""\n', None),
        ("blocking", 'fail_reminder = ""\n', "", None),
        (
            "partial",
            'pass_reminder = "host pass"\nfail_reminder = "host fail"\n',
            "",
            None,
        ),
        ("failed", 'fail_reminder = "host fail"\n', "", None),
    ],
)
def test_code_review_reminder_selection_and_serialization(
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
    outcome_kind: str,
    host_lines: str,
    proj_lines: str,
    expected: str | None,
) -> None:
    proj = (
        git_repo.SAMPLE_PROJECT.replace(
            "[code_review]\n", "[code_review]\n" + proj_lines, 1
        )
        if proj_lines
        else git_repo.SAMPLE_PROJECT
    )
    git_repo.seed_sample(proj)
    host_toml = host_config_writer.sample()
    if host_lines:
        host_toml.write_text(
            host_lines + host_toml.read_text(encoding="utf-8"), encoding="utf-8"
        )

    def find_reply(req: SeatRequest) -> SeatResult | dict[str, object]:
        if outcome_kind == "failed" or (
            outcome_kind == "partial" and req.seat.name == "b"
        ):
            return SeatResult(error_kind="cli_exit_nonzero", error_message="boom")
        if outcome_kind in ("zero", "partial") or req.seat.name != "a":
            return {"issues": []}
        return {"issues": [{"location": "hello.py:1", "problem": "p"}]}

    verdict = "important" if outcome_kind == "blocking" else "nit"
    runner = scripted_runner(
        by_stage={
            "find": find_reply,
            "dedupe": {"duplicates": []},
            "vote": {"votes": [{"id": "I01", "verdict": verdict, "reason": "r"}]},
        }
    )
    res = review(
        git_repo.target(), host_config=host_toml, runner_override=runner.override()
    )
    assert res.reminder == expected
    out = _serialize_outcome(res)
    if expected is None:
        assert "reminder" not in out
    else:
        assert out["reminder"] == expected


def test_oversized_derived_prompts_become_step_failures_and_archive(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    runs_db = tmp_path / "runs.sqlite"
    host_toml = host_config_writer.sample(
        runs_database=runs_db,
        retries=(),
        panel={"finders": ["a", "b"], "dedupers": ["a", "b"], "voters": ["a", "b"]},
    )
    target = git_repo.target()

    def _run_overflow(
        count: int, fill: str, n_calls: int, expected: list[tuple[str, str]]
    ) -> None:
        issues = [
            {"location": f"hello.py:{i}", "problem": f"p{i} " + (fill * 3700)}
            for i in range(1, count + 1)
        ]
        res = review(
            target,
            host_config=host_toml,
            runner_override=_seat_a_runner(scripted_runner, issues).override(),
        )
        assert res.status == "failed" and len(res.call_ids) == n_calls
        assert [(f.stage, f.seat) for f in res.step_failures] == expected
        assert all("102400" in f.error for f in res.step_failures)
        saved = read_run(runs_db, res.run_id)
        assert saved is not None and saved.call_ids == res.call_ids

    # 30 valid findings (~3.8 KB each) push both dedupe and vote prompts past 100 KB.
    _run_overflow(
        30, "x", 2, [("dedupe", "a"), ("dedupe", "b"), ("vote", "a"), ("vote", "b")]
    )

    # Rules (~60 KB) + 12 findings (~45 KB): find and dedupe fit, only vote overflows.
    git_repo.checkout("main")
    git_repo.commit("large rules", files={"rules.md": "R" * 60_000 + "\n"})
    _run_overflow(12, "y", 3, [("vote", "a"), ("vote", "b")])

    # Initial prompt overflow before the first model call still raises ConfigError.
    git_repo.commit("huge rules", files={"rules.md": "Z" * 105_000 + "\n"})
    never = scripted_runner({"issues": []})
    with pytest.raises(ConfigError, match="102400"):
        review(target, host_config=host_toml, runner_override=never.override())
    assert never.requests == []


def test_two_layer_host_code_review_defaults_and_project_overlay(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.commit("base", files={"hello.py": "x = 1\n", "REVIEW.md": "REPO_RMD\n"})
    git_repo.branch("feat")
    git_repo.commit("change", files={"hello.py": "x = 2\n"})

    host_rule = tmp_path / "host_cr.md"
    host_rule.write_text("HOST_DEFAULT_RULE\n", encoding="utf-8")
    host_no_cr = host_config_writer.sample("host_no_cr.toml")
    with pytest.raises(RefusalError, match="neither host.toml nor project config"):
        review(
            git_repo.target(),
            host_config=host_no_cr,
            runner_override=scripted_runner({"issues": []}).override(),
        )

    runs_db = tmp_path / "runs.sqlite"
    host_cr = host_config_writer.sample(
        "host_cr.toml",
        runs_database=runs_db,
        extra_toml=(
            "[code_review]\n"
            f'rules = ["{host_rule}"]\n'
            'verdicts = ["not_real", "nit", "important", "critical"]\n'
            'drop_verdict = "not_real"\nblocking = ["important"]\n'
            'fail_reminder = "HOST_CR_FAIL"\n'
            'pass_reminder = "HOST_CR_PASS"\n'
        ),
    )
    runner = _seat_a_runner(
        scripted_runner,
        [{"location": "hello.py:1", "problem": "p"}],
        {"votes": [{"id": "I01", "verdict": "important", "reason": "bad"}]},
    )
    res = review(
        git_repo.target(), host_config=host_cr, runner_override=runner.override()
    )
    assert res.status == "ok" and res.reminder == "HOST_CR_FAIL"
    assert any("HOST_DEFAULT_RULE" in p and "REPO_RMD" in p for p in runner.prompts)
    assert str(host_rule.resolve()) in _saved_config_paths(runs_db, res.run_id)

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.txt").write_text("hi\n", encoding="utf-8")
    plain_runner = scripted_runner(by_stage={"find": {"issues": []}})
    plain_res = review(
        PathTarget(path=plain),
        host_config=host_cr,
        runner_override=plain_runner.override(),
    )
    assert plain_res.status == "ok" and plain_res.reminder == "HOST_CR_PASS"

    git_repo.checkout("main")
    git_repo.commit(
        "add overlay",
        files={
            "repo_rule.md": "REPO_OVERLAY_RULE\n",
            "agentkit.review.toml": (
                '[code_review]\nrules = ["repo_rule.md"]\nblocking = ["critical"]\n'
            ),
        },
    )
    overlay_runner = _seat_a_runner(
        scripted_runner,
        [{"location": "hello.py:1", "problem": "p"}],
        {"votes": [{"id": "I01", "verdict": "critical", "reason": "bad"}]},
    )
    overlay_res = review(
        git_repo.target(),
        host_config=host_cr,
        runner_override=overlay_runner.override(),
    )
    assert overlay_res.status == "ok" and overlay_res.reminder == "HOST_CR_FAIL"
    assert any(
        "REPO_OVERLAY_RULE" in p and "HOST_DEFAULT_RULE" not in p
        for p in overlay_runner.prompts
    )
