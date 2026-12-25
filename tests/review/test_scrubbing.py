"""Tests for secret scrubbing across errors, replies, retries, findings, and archives."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from run_reader import read_run

from agentkit.agent import SecretScrubber, read_call
from agentkit.review import SeatRequest, SeatResult, classify, review
from agentkit.review._cli import EXIT_FAILED, main
from agentkit.review._workflow.seats import SeatRunner


def _json_result(payload: dict[str, object], *secrets: str) -> SeatResult:
    return SeatResult(reply=json.dumps(payload), secrets=secrets)


def _cls(target: Any, host: Path, runner: Any) -> Any:
    return classify("risk", target, host_config=host, runner_override=runner.override())


def _rev(target: Any, host: Path, runner: Any) -> Any:
    return review(target, host_config=host, runner_override=runner.override())


def _assert_cli_scrubs_error(
    capsys: pytest.CaptureFixture[str],
    host_config_writer: Any,
    repo: Path,
    cmd: list[str],
    *,
    name: str,
    error_kind: str,
    secret: str,
    extra_toml: str = "",
) -> None:
    plug = host_config_writer.write_plugin(
        f"{name}.py",
        f"def call(req): return SeatResult(error_kind={error_kind!r}, "
        f"error_message='leak {secret}', secrets=({secret!r},))",
    )
    host = host_config_writer.sample(
        f"{name}.toml", runners={"fake": (plug, "call")}, extra_toml=extra_toml
    )
    capsys.readouterr()
    rc = main(
        [
            *cmd,
            "--repo",
            str(repo),
            "--base",
            "main",
            "--head",
            "feat",
            "--host",
            str(host),
        ]
    )
    assert rc == EXIT_FAILED and secret not in capsys.readouterr().out


def test_error_secret_scrubbing_in_api_and_cli_output(
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    repo = git_repo.seed_sample()
    target, host_toml = git_repo.target(), host_config_writer.sample()
    secret = "tok_secret_value_12345"
    leak = scripted_runner(
        SeatResult(
            error_kind="cli_exit_nonzero",
            error_message=f"auth failed for {secret}",
            secrets=(secret,),
        )
    )

    cls_res = _cls(target, host_toml, leak)
    assert cls_res.status == "failed" and secret not in cls_res.reason
    assert all(secret not in sf.error for sf in cls_res.step_failures)

    rev_res = _rev(target, host_toml, leak)
    assert rev_res.status == "failed"
    assert all(secret not in sf.error for sf in rev_res.step_failures)

    _assert_cli_scrubs_error(
        capsys,
        host_config_writer,
        repo,
        ["classify", "risk"],
        name="leak_plug",
        error_kind="cli_exit_nonzero",
        secret=secret,
    )


def test_best_effort_secret_scrubbing_across_errors_replies_and_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    repo, target = git_repo.seed_sample(), git_repo.target()
    runs_db = tmp_path / "state" / "runs.sqlite"
    calls_db = tmp_path / "state" / "calls.sqlite"
    sec_res, sec_env = "tok_secret_value_12345", "env_secret_value_67890"
    monkeypatch.setenv("AGENTKIT_REVIEW_TEST_SECRET", sec_env)
    harness_toml = '[harnesses.claude]\nsecret_env = ["AGENTKIT_REVIEW_TEST_SECRET"]\n'
    host_sec = host_config_writer.sample(
        "host_sec.toml",
        runs_database=runs_db,
        calls_database=calls_db,
        extra_toml=harness_toml,
    )

    esc_sec = 'tok"secret\\9999'
    bad_choice = _cls(
        target,
        host_sec,
        scripted_runner(_json_result({"choice": esc_sec, "reason": "r"}, esc_sec)),
    )
    assert bad_choice.status == "failed" and "secret" not in bad_choice.reason

    retry_r = scripted_runner(
        [
            SeatResult(reply=("a" * 3990) + sec_res, secrets=(sec_res,)),
            _json_result({"choice": "merge", "reason": f"ok {sec_res}"}, sec_res),
        ]
    )
    ok_cls = _cls(target, host_sec, retry_r)
    assert ok_cls.status == "ok" and sec_res not in ok_cls.reason
    assert len(retry_r.prompts) == 2 and "tok_secret" not in retry_r.prompts[1]
    second_call = read_call(ok_cls.call_ids[1], ledger_path=calls_db)
    assert second_call is not None and "tok_secret" not in (second_call.prompt or "")

    seen: list[str] = []
    late_sec = "late_voter_secret_98765"

    def dedupe_cap(req: SeatRequest) -> dict[str, object]:
        seen.append(req.prompt)
        return {"duplicates": [{"keep": "I01", "drop": ["I02"]}]}

    def vote_cap(req: SeatRequest) -> SeatResult:
        seen.append(req.prompt)
        if req.seat.name == "a":
            v = {"id": "I01", "verdict": "nit", "reason": f"r {sec_res} {late_sec}"}
            return _json_result({"votes": [v]})
        return _json_result(
            {"votes": [{"id": "I01", "verdict": "nit", "reason": "clean"}]}, late_sec
        )

    issue = {"location": f"hello.py:1 {sec_res}", "problem": f"saw {sec_env}"}
    ok_rev = _rev(
        target,
        host_sec,
        scripted_runner(
            by_stage={
                "find": _json_result({"issues": [issue]}, sec_res),
                "dedupe": dedupe_cap,
                "vote": vote_cap,
            }
        ),
    )
    assert ok_rev.status == "ok"
    assert all(sec_res not in p and sec_env not in p for p in seen)
    jf = ok_rev.findings[0]
    assert sec_res not in jf.finding.location and sec_env not in jf.finding.problem
    assert all(sec_res not in v.reason and late_sec not in v.reason for v in jf.votes)

    multi_host = host_config_writer.sample(
        "host_multi.toml",
        runs_database=runs_db,
        calls_database=calls_db,
        panel={
            "finders": ["a", "b"],
            "deduper": "a",
            "voters": ["a", "b"],
            "classifiers": ["a", "b"],
        },
        limits={"max_parallel": 1, "staging_dir": "/tmp"},
        extra_toml=harness_toml,
    )
    late_cls_sec = "late_cls_secret_54321"
    multi_cls = _cls(
        target,
        multi_host,
        scripted_runner(
            by_seat={
                "a": {"choice": "merge", "reason": f"saw {late_cls_sec}"},
                "b": _json_result({"choice": "merge", "reason": "ok"}, late_cls_sec),
            }
        ),
    )
    assert multi_cls.status == "ok" and late_cls_sec not in multi_cls.reason

    partial_rev = _rev(
        target,
        multi_host,
        scripted_runner(
            by_stage={
                "find": lambda req: (
                    SeatResult(
                        error_kind="runner_error", error_message=f"boom {late_cls_sec}"
                    )
                    if req.seat.name == "a"
                    else SeatResult(reply='{"issues": []}', secrets=(late_cls_sec,))
                )
            }
        ),
    )
    assert partial_rev.status == "partial" and partial_rev.step_failures
    assert all(late_cls_sec not in sf.error for sf in partial_rev.step_failures)

    # JSON-escaped secrets with trailing/leading backslashes remain valid JSON in runs.sqlite.
    trail_sec = "tok_secret_trail\\"
    saved_res = _cls(
        target,
        host_sec,
        scripted_runner(
            _json_result({"choice": "merge", "reason": f"val {trail_sec}"}, trail_sec)
        ),
    )
    assert saved_res.status == "ok" and trail_sec not in saved_res.reason
    assert read_run(runs_db, saved_res.run_id) is not None

    scrubber = SecretScrubber([trail_sec, "\\lead_tok_1234", '"quote_tok_1234'])
    payload = json.dumps(
        {"a": trail_sec, "b": "\\lead_tok_1234", "c": '"quote_tok_1234'}
    )
    for scrubbed in (
        scrubber.scrub_text(payload),
        scrubber.scrub_bytes(payload.encode("utf-8")).decode(),
    ):
        assert all(set(v) == {"*"} for v in json.loads(scrubbed).values())

    _assert_cli_scrubs_error(
        capsys,
        host_config_writer,
        repo,
        ["code-review"],
        name="leak_runner",
        error_kind="model_busy",
        secret=sec_res,
        extra_toml=harness_toml,
    )


def test_retry_feedback_masks_a_secret_a_sibling_registers_during_the_wait(
    monkeypatch: pytest.MonkeyPatch, git_repo: Any, host_config_writer: Any
) -> None:
    git_repo.seed_sample()
    host = host_config_writer.sample("host_wait.toml", retries=(0.0,))
    secret = "sibling_secret_0123456789"
    a_ready_for_retry, b_secret_added = threading.Event(), threading.Event()
    a_prompts: list[str] = []
    no_issues = json.dumps({"issues": []})
    real_masked, real_add = SeatRunner._masked_prompt, SecretScrubber.add

    def sync_masked(
        self: Any, base_prompt: str, last_reply: str | None, last_error: str
    ) -> str:
        if last_reply is not None:
            a_ready_for_retry.set()
            assert b_secret_added.wait(10)
        return real_masked(self, base_prompt, last_reply, last_error)

    def sync_add(self: SecretScrubber, values: Any) -> None:
        items = list(values)
        real_add(self, items)
        if secret in items:
            b_secret_added.set()

    monkeypatch.setattr(SeatRunner, "_masked_prompt", sync_masked)
    monkeypatch.setattr(SecretScrubber, "add", sync_add)

    def runner(req: SeatRequest) -> SeatResult:
        if "Report only problems" not in req.prompt:
            return SeatResult(reply="{}")
        if req.seat.name == "a":
            a_prompts.append(req.prompt)
            return SeatResult(
                reply=f"not json {secret}" if req.attempt == 1 else no_issues
            )
        assert a_ready_for_retry.wait(10)
        return SeatResult(reply=no_issues, secrets=(secret,))

    review(git_repo.target(), host_config=host, runner_override={"fake": runner})
    assert len(a_prompts) == 2
    assert "Previous reply rejected" in a_prompts[1] and secret not in a_prompts[1]


def test_findings_mask_secrets_registered_by_the_deduper_and_earlier_voters(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    git_repo.seed_sample()
    calls_db = tmp_path / "state" / "calls.sqlite"
    host = host_config_writer.sample(
        "host_serial.toml",
        calls_database=calls_db,
        limits={"max_parallel": 1, "staging_dir": "/tmp"},
    )
    early_sec, dedupe_sec, vote_sec = (
        "early_tok_12345",
        "deduper_secret_98765",
        "voter_secret_abcdef123",
    )
    vote_prompts: list[str] = []

    def find_reply(req: SeatRequest) -> SeatResult:
        issue = {
            "location": "hello.py:1",
            "problem": f"p {early_sec} {dedupe_sec} {vote_sec}",
        }
        return _json_result(
            {"issues": [issue, {**issue, "location": "hello.py:2"}]},
            *((early_sec,) if req.seat.name == "a" else ()),
        )

    def vote_reply(req: SeatRequest) -> SeatResult:
        vote_prompts.append(req.prompt)
        votes = [
            {"id": i, "verdict": "nit", "reason": "r"}
            for i in ("I01", "I02", "I03", "I04")
            if f'"{i}"' in req.prompt
        ]
        return _json_result(
            {"votes": votes}, *((vote_sec,) if len(vote_prompts) == 1 else ())
        )

    res = _rev(
        git_repo.target(),
        host,
        scripted_runner(
            by_stage={
                "find": find_reply,
                "dedupe": _json_result(
                    {"duplicates": [{"keep": "I01", "drop": ["I02"]}]}, dedupe_sec
                ),
                "vote": vote_reply,
            }
        ),
    )
    assert res.status == "ok" and len(vote_prompts) == 2
    assert all(early_sec not in p and dedupe_sec not in p for p in vote_prompts)
    assert vote_sec not in vote_prompts[1]
    texts = [
        text
        for jf in (*res.findings, *res.dropped)
        for f in (jf.finding, *jf.duplicates)
        for text in (f.location, f.problem)
    ]
    assert texts and all(
        s not in t for t in texts for s in (early_sec, dedupe_sec, vote_sec)
    )
    archived = [read_call(cid, ledger_path=calls_db) for cid in res.call_ids]
    assert all(c is not None for c in archived)
    dedupe_and_vote = [
        c
        for c in archived
        if c is not None and c.tags.get("stage") in ("dedupe", "vote")
    ]
    assert len(dedupe_and_vote) == 3
    assert all(
        early_sec not in (c.prompt or "") and dedupe_sec not in (c.prompt or "")
        for c in dedupe_and_vote
    )
    vote_calls = [c for c in dedupe_and_vote if c.tags.get("stage") == "vote"]
    assert vote_sec not in (vote_calls[1].prompt or "")


def test_initial_scrubber_masks_all_harness_auth_files_before_first_call(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    claude_tok = "sk-claude-oauth-token-0123456789"
    codex_tok = "sk-codex-oauth-token-9876543210"
    claude_auth, codex_auth = tmp_path / "claude.json", tmp_path / "codex.env"
    claude_auth.write_text(json.dumps({"oauth": claude_tok}), encoding="utf-8")
    codex_auth.write_text(f"TOKEN={codex_tok}\n", encoding="utf-8")

    git_repo.seed_sample()
    git_repo.commit(
        f"touch {claude_tok}", files={"hello.py": "def f():\n    return 3\n"}
    )
    runs_db = tmp_path / "state" / "runs.sqlite"
    calls_db = tmp_path / "state" / "calls.sqlite"
    host = host_config_writer.sample(
        "host_auth.toml",
        runs_database=runs_db,
        calls_database=calls_db,
        extra_toml=(
            f"[harnesses.claude]\nauth_files = [{json.dumps(str(claude_auth))}]\n"
            f"[harnesses.codex]\nauth_files = [{json.dumps(str(codex_auth))}]\n"
        ),
    )
    runner = scripted_runner(
        {"choice": "merge", "reason": f"saw {claude_tok} and {codex_tok}"}
    )
    res = _cls(git_repo.target(), host, runner)
    assert res.status == "ok" and runner.prompts and "touch " in runner.prompts[0]
    assert claude_tok not in runner.prompts[0]
    assert claude_tok not in res.reason and codex_tok not in res.reason
    for db in (runs_db, calls_db):
        raw = db.read_bytes()
        assert claude_tok.encode() not in raw and codex_tok.encode() not in raw
