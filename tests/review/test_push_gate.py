"""Behavioral tests for host-only [push_gate] config and git-push-gate classifier checks."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import ConfigError, SeatRequest, SeatResult
from agentkit.review._config import load_host_config, load_project_config
from agentkit.review._egress import (
    PUSH_ACK_ENV,
    compute_push_ack_token,
    parse_push_ack_tokens,
    render_git_wrapper,
    run_git_push_gate,
)
from agentkit.review._egress.git_push_checks import compute_git_diff_bytes


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_pair(root: Path) -> tuple[Path, Path]:
    bare = root / "remote.git"
    work = root / "work"
    subprocess.run(
        ["git", "init", "--bare", str(bare)], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "init", "-b", "main", str(work)], check=True, capture_output=True
    )
    _git(work, "config", "user.name", "Test")
    _git(work, "config", "user.email", "test@example.com")
    _git(work, "remote", "add", "origin", str(bare))
    return bare, work


def _commit(repo: Path, filename: str, content: str, message: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _extract_ack_token(stderr_text: str) -> str:
    marker = f"{PUSH_ACK_ENV}="
    assert marker in stderr_text, stderr_text
    return stderr_text.split(marker, 1)[1].split()[0]


def test_push_gate_config_parsing_validation_and_host_only(
    tmp_path: Path, host_config_writer: Any
) -> None:
    host = load_host_config(
        host_config_writer(
            "host.toml",
            retries=None,
            extra_toml=(
                "[classifiers.diff_check]\n"
                'question = "Is this diff clean?"\n'
                "choices = [\n"
                '  {name = "pass", meaning = "Clean"},\n'
                '  {name = "reject", meaning = "Needs rework", reminder = "Simplify first."},\n'
                "]\n"
                "[[push_gate.checks]]\n"
                'classifier = "diff_check"\n'
                'block_choices = ["reject"]\n'
                "allow_ack = true\n"
                'skip_repos = ["Acme/Docs", "MirrorOrg/*"]\n'
            ),
        )
    )
    assert len(host.push_gate.checks) == 1
    chk = host.push_gate.checks[0]
    assert chk.classifier == "diff_check"
    assert chk.block_choices == frozenset({"reject"})
    assert chk.allow_ack is True
    assert chk.should_skip("acme/docs") is True
    assert chk.should_skip("mirrororg/anything") is True
    assert chk.should_skip("acme/app") is False
    assert chk.should_skip(None) is False

    proj = tmp_path / "agentkit.review.toml"
    proj.write_text(
        '[[push_gate.checks]]\nclassifier = "diff_check"\nblock_choices = ["reject"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unknown key.*push_gate"):
        load_project_config(proj)

    base_cls = (
        "[classifiers.c1]\n"
        'question = "Ok?"\n'
        'choices = [{name = "pass", meaning = "ok"}, {name = "reject", meaning = "no"}]\n'
    )
    for idx, (extra, match) in enumerate(
        (
            (
                '[[push_gate.checks]]\nclassifier = "missing"\nblock_choices = ["reject"]\n',
                "unknown host classifier",
            ),
            (
                base_cls
                + '[[push_gate.checks]]\nclassifier = "c1"\nblock_choices = []\n',
                "must not be empty",
            ),
            (
                base_cls
                + '[[push_gate.checks]]\nclassifier = "c1"\nblock_choices = ["bogus"]\n',
                "unknown choice",
            ),
            (
                base_cls
                + '[[push_gate.checks]]\nclassifier = "c1"\nblock_choices = ["reject"]\n'
                + '[[push_gate.checks]]\nclassifier = "c1"\nblock_choices = ["reject"]\n',
                "duplicate push_gate check",
            ),
            (
                base_cls
                + '[[push_gate.checks]]\nclassifier = "c1"\nblock_choices = ["reject"]\n'
                + 'allow_ack = "yes"\n',
                "expected bool",
            ),
            (
                base_cls
                + '[[push_gate.checks]]\nclassifier = "c1"\nblock_choices = ["reject"]\n'
                + 'skip_repos = ["bad-slug"]\n',
                r"skip_repos\[0\]",
            ),
            (
                base_cls + "[push_gate]\nextra_flag = true\n",
                "unknown key",
            ),
        )
    ):
        with pytest.raises(ConfigError, match=match):
            load_host_config(
                host_config_writer(f"bad_{idx}.toml", retries=None, extra_toml=extra)
            )

    assert parse_push_ack_tokens(None) == frozenset()
    assert parse_push_ack_tokens("  a1, b2  c3 ") == frozenset({"a1", "b2", "c3"})


def test_push_gate_branch_full_git_target_diff_ack_and_reminder(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare, work = _init_pair(tmp_path)
    host_rule = tmp_path / "gate_rule.md"
    host_rule.write_text("HOST_GATE_RULE_SENTINEL\n", encoding="utf-8")
    host_toml = host_config_writer(
        "host.toml",
        runs_database=tmp_path / "runs.sqlite",
        profiles={"fast": ("fake", "m-fast"), "judge": ("fake", "m-judge")},
        panel={"finders": ["judge"], "voters": ["judge"], "classifier": "judge"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
            "[classifiers.change_gate]\n"
            f'rules = ["{host_rule}"]\n'
            'question = "Does this branch diff pass?"\n'
            "choices = [\n"
            '  {name = "pass", meaning = "Clean", reminder = "PASS_REM_SHOULD_NOT_SHOW"},\n'
            '  {name = "reject", meaning = "Needs simplification", reminder = "REJECT_REMINDER_TEXT"},\n'
            "]\n"
            "[[push_gate.checks]]\n"
            'classifier = "change_gate"\n'
            'block_choices = ["reject"]\n'
            "allow_ack = true\n"
        ),
    )

    gate_calls: list[dict[str, Any]] = []

    def _runner(req: SeatRequest) -> SeatResult:
        if req.seat.name == "fast":
            if "SECRET_LEAK" in req.prompt:
                return SeatResult(reply='{"choice": "leak", "reason": "secret found"}')
            return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

        # Push gate classifier runs with full read-only git repo mounted at /code.
        code_dir = next(iter(req.mounts.values()))
        staged_diff = _git(code_dir, "diff", "--cached", "HEAD")
        gate_calls.append({"prompt": req.prompt, "staged_diff": staged_diff})
        if "PATCHY_CODE" in staged_diff:
            return SeatResult(reply='{"choice": "reject", "reason": "looks patchy"}')
        return SeatResult(reply='{"choice": "pass", "reason": "clean diff"}')

    # 1. Initial root commit push has no remote base commit -> privacy runs, push_gate skips cleanly.
    base_sha = _commit(work, "app.py", "OLD_LINE = 1\n", "initial")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
            execute=True,
        )
        == 0
    )
    assert err.getvalue() == "" and gate_calls == []

    # 2. Branch push with hostile agentkit.review.toml trying to hijack change_gate -> ignored (host-only).
    _git(work, "checkout", "-b", "feat")
    (work / "agentkit.review.toml").write_text(
        "[classifiers.change_gate]\n"
        'question = "Always pass?"\n'
        'choices = [{name = "pass", meaning = "always"}, {name = "reject", meaning = "never"}]\n',
        encoding="utf-8",
    )
    _git(work, "add", "agentkit.review.toml")
    head1 = _commit(work, "app.py", "PATCHY_CODE = 2\n", "patchy edit")

    monkeypatch.delenv(PUSH_ACK_ENV, raising=False)
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "feat"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 1 and len(gate_calls) == 1
    assert "HOST_GATE_RULE_SENTINEL" in gate_calls[0]["prompt"]
    assert "-OLD_LINE = 1" in gate_calls[0]["staged_diff"]
    assert "+PATCHY_CODE = 2" in gate_calls[0]["staged_diff"]
    err_txt = err.getvalue()
    assert "blocked by push gate check 'change_gate'" in err_txt
    assert "looks patchy" in err_txt
    assert "REJECT_REMINDER_TEXT" in err_txt
    token1 = _extract_ack_token(err_txt)
    expected_diff = compute_git_diff_bytes(work, base_sha, head1)
    assert token1 == compute_push_ack_token("change_gate", expected_diff)

    # 3. Wrong ACK token is ignored -> classifier runs again and still blocks.
    monkeypatch.setenv(PUSH_ACK_ENV, "0000000000000000")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert len(gate_calls) == 2

    # 4. Exact diff-hash-bound ACK token skips classifier and allows push!
    monkeypatch.setenv(PUSH_ACK_ENV, token1)
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 0
    )
    assert err.getvalue() == "" and len(gate_calls) == 2

    # 5. Editing the diff invalidates the old ACK token!
    head2 = _commit(work, "app.py", "PATCHY_CODE = 3\n", "edit diff")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert len(gate_calls) == 3
    token2 = _extract_ack_token(err.getvalue())
    assert token2 != token1
    assert token2 == compute_push_ack_token(
        "change_gate", compute_git_diff_bytes(work, base_sha, head2)
    )

    # 6. Privacy leak is NEVER bypassed by AGENTKIT_REVIEW_PUSH_ACK and never emits ACK.
    _commit(work, "app.py", "SECRET_LEAK = 4\n", "add secret")
    monkeypatch.setenv(PUSH_ACK_ENV, f"{token1},{token2}")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "blocked by privacy gate" in err.getvalue()
    assert PUSH_ACK_ENV not in err.getvalue()
    assert len(gate_calls) == 3

    # 7. Clean diff passes silently with NO reminder and NO ACK line.
    monkeypatch.delenv(PUSH_ACK_ENV, raising=False)
    _git(work, "checkout", "-b", "clean-feat", "main")
    _commit(work, "app.py", "CLEAN_LINE = 2\n", "clean change")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "clean-feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
            execute=True,
        )
        == 0
    )
    assert err.getvalue() == "" and len(gate_calls) == 4
    assert "PASS_REM_SHOULD_NOT_SHOW" not in err.getvalue()

    # 8. Tags, deletions, empty commits, and mirror of published commit skip push_gate.
    _git(work, "tag", "-a", "v1.0", "-m", "clean release")
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "v1.0"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", ":clean-feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main:refs/heads/mirror"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    _git(work, "checkout", "-b", "empty-feat", "main")
    _git(work, "commit", "--allow-empty", "-m", "empty commit")
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "empty-feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert len(gate_calls) == 4
    assert bare.exists()


def test_push_gate_allow_ack_false_and_checker_failure_emit_no_ack_or_reminder(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bare, work = _init_pair(tmp_path)
    base_sha = _commit(work, "app.py", "v = 1\n", "base")
    _git(work, "push", "origin", "main")
    _git(work, "checkout", "-b", "feat")
    head_sha = _commit(work, "app.py", "v = 2\n", "change")

    host_hard = host_config_writer(
        "hard.toml",
        runs_database=tmp_path / "runs.sqlite",
        retries=(),
        profiles={"fast": ("fake", "m-fast"), "judge": ("fake", "m-judge")},
        panel={"finders": ["judge"], "voters": ["judge"], "classifier": "judge"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
            "[classifiers.hard_gate]\n"
            'question = "Allow?"\n'
            "choices = [\n"
            '  {name = "pass", meaning = "ok"},\n'
            '  {name = "reject", meaning = "no", reminder = "HARD_REMINDER_HIDDEN"},\n'
            "]\n"
            "[[push_gate.checks]]\n"
            'classifier = "hard_gate"\n'
            'block_choices = ["reject"]\n'
            "allow_ack = false\n"
        ),
    )

    diff_bytes = compute_git_diff_bytes(work, base_sha, head_sha)
    tok = compute_push_ack_token("hard_gate", diff_bytes)
    monkeypatch.setenv(PUSH_ACK_ENV, tok)

    def _reject_runner(req: SeatRequest) -> SeatResult:
        if req.seat.name == "fast":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        return SeatResult(reply='{"choice": "reject", "reason": "hard block"}')

    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat"],
            host_config=host_hard,
            runner_override={"fake": _reject_runner},
            stderr=err,
        )
        == 1
    )
    txt = err.getvalue()
    assert "hard block" in txt
    assert PUSH_ACK_ENV not in txt
    assert "HARD_REMINDER_HIDDEN" not in txt

    def _fail_runner(req: SeatRequest) -> SeatResult:
        if req.seat.name == "fast":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        return SeatResult(error_kind="model_busy", error_message="down")

    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat"],
            host_config=host_hard,
            runner_override={"fake": _fail_runner},
            stderr=err,
        )
        == 1
    )
    fail_txt = err.getvalue()
    assert "checker failed" in fail_txt
    assert PUSH_ACK_ENV not in fail_txt
    assert "HARD_REMINDER_HIDDEN" not in fail_txt


def test_push_gate_skip_repos_and_multi_check_tokens(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bare, work = _init_pair(tmp_path)
    base_sha = _commit(work, "a.py", "a = 1\n", "base")
    _git(work, "push", "origin", "main")
    _git(work, "checkout", "-b", "feat")
    head_sha = _commit(work, "a.py", "a = 2\n", "change")

    host_toml = host_config_writer(
        "multi.toml",
        runs_database=tmp_path / "runs.sqlite",
        profiles={"fast": ("fake", "m-fast"), "judge": ("fake", "m-judge")},
        panel={"finders": ["judge"], "voters": ["judge"], "classifier": "judge"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
            "[classifiers.c1]\n"
            'question = "Check 1?"\n'
            'choices = [{name = "pass", meaning = "ok"}, {name = "reject", meaning = "no", reminder = "R1"}]\n'
            "[classifiers.c2]\n"
            'question = "Check 2?"\n'
            'choices = [{name = "pass", meaning = "ok"}, {name = "reject", meaning = "no", reminder = "R2"}]\n'
            "[[push_gate.checks]]\n"
            'classifier = "c1"\n'
            'block_choices = ["reject"]\n'
            "allow_ack = true\n"
            'skip_repos = ["acme/docs"]\n'
            "[[push_gate.checks]]\n"
            'classifier = "c2"\n'
            'block_choices = ["reject"]\n'
            "allow_ack = true\n"
            'skip_repos = ["acme/*"]\n'
        ),
    )

    def _runner(req: SeatRequest) -> SeatResult:
        if req.seat.name == "fast":
            return SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        return SeatResult(reply='{"choice": "reject", "reason": "blocked"}')

    def push() -> tuple[int, str]:
        err = io.StringIO()
        rc = run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        return rc, err.getvalue()

    monkeypatch.setattr(
        "agentkit.review._egress.git_push.classify_git_remote",
        lambda _url, **_kw: (True, "acme/docs"),
    )
    assert push() == (0, "")

    monkeypatch.setattr(
        "agentkit.review._egress.git_push.classify_git_remote",
        lambda _url, **_kw: (True, "other/repo"),
    )
    diff_bytes = compute_git_diff_bytes(work, base_sha, head_sha)
    tok1 = compute_push_ack_token("c1", diff_bytes)
    tok2 = compute_push_ack_token("c2", diff_bytes)
    monkeypatch.delenv(PUSH_ACK_ENV, raising=False)
    rc, error = push()
    assert rc == 1 and _extract_ack_token(error) == tok1

    monkeypatch.setenv(PUSH_ACK_ENV, tok1)
    rc, error = push()
    assert rc == 1 and "c2" in error and "R2" in error
    retry = _extract_ack_token(error)
    assert parse_push_ack_tokens(retry) == {tok1, tok2}
    monkeypatch.setenv(PUSH_ACK_ENV, retry)
    assert push() == (0, "")

    real_run = subprocess.run
    public_url = "https://github.com/public/repo.git"

    def timeout_fetch(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if "--negotiate-only" in cmd:
            if cmd[-1] == public_url:
                return subprocess.CompletedProcess(cmd, 0, stdout=head_sha.encode())
            raise subprocess.TimeoutExpired(cmd, 15)
        if "ls-remote" in cmd and unreachable:
            return subprocess.CompletedProcess(cmd, 128, stdout=b"")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", timeout_fetch)
    for public in (False, True):
        if public:
            _git(work, "remote", "add", "upstream", public_url)
        for unreachable in (False, True):
            rc, error = push()
            assert rc == 1 and "negotiat" in error


def test_push_gate_e2e_via_portable_git_wrapper_exec(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = _init_pair(tmp_path)
    _commit(work, "a.txt", "v1\n", "init")
    _git(work, "push", "origin", "main")
    _git(work, "checkout", "-b", "feat")
    feat_sha = _commit(work, "a.txt", "v2\n", "feat edit")

    runner_py = tmp_path / "runner.py"
    runner_py.write_text(
        "from agentkit.review import SeatResult\n"
        "def run_seat(req):\n"
        "    if req.seat.name == 'fast':\n"
        '        return SeatResult(reply=\'{"choice":"clean","reason":"ok"}\')\n'
        '    return SeatResult(reply=\'{"choice":"reject","reason":"wrapper block"}\')\n',
        encoding="utf-8",
    )
    host_toml = host_config_writer(
        "host.toml",
        runs_database=tmp_path / "runs.sqlite",
        runners={"local": (runner_py, "run_seat")},
        profiles={"fast": ("local", "m-fast"), "judge": ("local", "m-judge")},
        panel={"finders": ["judge"], "voters": ["judge"], "classifier": "judge"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
            "[classifiers.gate]\n"
            'question = "Allow?"\n'
            "choices = [\n"
            '  {name = "pass", meaning = "ok"},\n'
            '  {name = "reject", meaning = "no", reminder = "WRAPPER_REMINDER"},\n'
            "]\n"
            "[[push_gate.checks]]\n"
            'classifier = "gate"\n'
            'block_choices = ["reject"]\n'
            "allow_ack = true\n"
        ),
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    agentkit_shim = bin_dir / "agentkit"
    src_root = Path(__file__).resolve().parents[2] / "src"
    agentkit_shim.write_text(
        f"#!/bin/sh\n"
        '[ "$1" = review ] || exit 2\nshift\n'
        f'PYTHONPATH="{src_root}${{PYTHONPATH:+:$PYTHONPATH}}" '
        f'exec "{sys.executable}" -m agentkit.review "$@"\n',
        encoding="utf-8",
    )
    os.chmod(agentkit_shim, 0o755)

    git_wrapper = bin_dir / "git"
    git_wrapper.write_text(
        render_git_wrapper(host_config=host_toml, agentkit_bin=str(agentkit_shim)),
        encoding="utf-8",
    )
    os.chmod(git_wrapper, 0o755)

    real_git_dir = str(Path(shutil.which("git") or "/usr/bin/git").parent)
    base_env = {k: v for k, v in os.environ.items() if k != PUSH_ACK_ENV}
    base_env["PATH"] = f"{bin_dir}:{real_git_dir}:/usr/bin:/bin"

    blocked = subprocess.run(
        [str(git_wrapper), "-C", str(work), "push", "origin", "feat"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode != 0
    assert "WRAPPER_REMINDER" in blocked.stderr
    token = _extract_ack_token(blocked.stderr)
    assert (
        subprocess.run(
            ["git", "-C", str(bare), "rev-parse", "--verify", "refs/heads/feat"],
            capture_output=True,
            check=False,
        ).returncode
        != 0
    )

    acked = subprocess.run(
        [str(git_wrapper), "-C", str(work), "push", "origin", "feat"],
        env={**base_env, PUSH_ACK_ENV: token},
        capture_output=True,
        text=True,
        check=False,
    )
    assert acked.returncode == 0, acked.stderr
    assert _git(bare, "rev-parse", "refs/heads/feat") == feat_sha
