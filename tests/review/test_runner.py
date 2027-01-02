"""Tests for agentkit-review <-> agentkit runner bridge, custom runners, mounts, and bwrap sandbox."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from fakes import write_exe as _write_exec
from workspace_support import freeze_workspace

from agentkit.agent import SecretScrubber, TokenUsage, read_call, save_call
from agentkit.review import (
    CODE_MOUNT,
    MAX_PROMPT_BYTES,
    ConfigError,
    RunnerSpec,
    SeatProfile,
    classify,
    privacy_check,
    review,
)
from agentkit.review._runner import (
    BuiltinHarnessOptions,
    check_prompt_size,
    initial_scrubber,
    run_attempt,
)


def _write_fake_memrun(fake_bin: Path) -> Path:
    return _write_exec(
        fake_bin / "memrun",
        '#!/bin/sh\nstats=""\n'
        'while [ "$#" -gt 0 ]; do\n  case "$1" in\n'
        '    --stats-file) stats="$2"; shift 2 ;;\n'
        "    --) shift; break ;;\n    *) shift ;;\n  esac\ndone\n"
        '[ -n "$stats" ] && printf \'{"peak_memory_mb":1,"oom_killed":false}\\n\' >"$stats"\n'
        'exec "$@"\n',
    )


def test_prompt_size_cap_is_100kb_utf8() -> None:
    assert len(check_prompt_size("a" * MAX_PROMPT_BYTES)) == MAX_PROMPT_BYTES
    for oversized in ("a" * (MAX_PROMPT_BYTES + 1), "中" * 35_000):
        with pytest.raises(ConfigError, match="102400"):
            check_prompt_size(oversized)


def _run_code(
    code: Path,
    seat: SeatProfile,
    *,
    custom: dict[str, RunnerSpec],
    cwd: PurePosixPath = CODE_MOUNT,
    scratch: Path,
    prompt: str = "hi",
    override: Any = None,
    tags: dict[str, str] | None = None,
    scrubber: SecretScrubber | None = None,
) -> Any:
    return run_attempt(
        seat=seat,
        attempt=1,
        mounts={CODE_MOUNT: code},
        cwd=cwd,
        prompt=prompt,
        timeout_seconds=10.0,
        memory_limit_mb=512,
        scratch_dir=scratch,
        custom_runners=custom,
        runner_override=override,
        tags=tags,
        scrubber=scrubber,
    )


def test_custom_runner_loaded_via_spec_from_file_location_and_recorded(
    tmp_path: Path, host_config_writer: Any
) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "x.txt").write_text("hi\n", encoding="utf-8")
    plugin = host_config_writer.write_plugin(
        "my_runner.py",
        "def run(req):\n"
        "    assert str(req.cwd) == '/code'\n"
        "    assert (req.mounts[req.cwd] / 'x.txt').read_text() == 'hi\\n'\n"
        "    return SeatResult(reply='ok tok_secret_123456', "
        "transcript=b'raw tok_secret_123456', secrets=('tok_secret_123456',))",
    )
    calls_db, scrubber = tmp_path / "calls.sqlite", SecretScrubber()
    res = _run_code(
        code_dir,
        SeatProfile("s", "custom", "m1", "high"),
        custom={"custom": RunnerSpec(file=plugin, func="run")},
        scratch=tmp_path,
        prompt="hello",
        tags={"run_id": "r1", "stage": "find", "seat": "s", "attempt": "1"},
        scrubber=scrubber,
    )
    assert res.ledger_error is None and res.record.ok
    assert res.record.runner == "custom" and res.record.source == "agentkit-review"
    assert "tok_secret_123456" not in (res.record.reply or "")
    assert "tok_secret_123456" not in scrubber.scrub_text("tok_secret_123456")

    save_call(res.record, ledger_path=calls_db, scrubber=scrubber)
    saved = read_call(res.record.call_id, ledger_path=calls_db)
    assert saved is not None and saved.tags["run_id"] == "r1"
    assert b"tok_secret_123456" not in calls_db.read_bytes()


def test_custom_runner_errors_runner_override_and_bad_cwd(
    tmp_path: Path, host_config_writer: Any, scripted_runner: Any
) -> None:
    code = tmp_path / "code"
    code.mkdir()
    crasher = host_config_writer.write_plugin(
        "crash.py",
        "def boom(req): raise RuntimeError('kaboom')\n"
        "def bad_type(req): return 'not a SeatResult'\n"
        "def empty_err(req): return SeatResult(error_kind='empty_reply', error_message='blank')\n"
        "def neither(req): return SeatResult()",
    )
    missing = tmp_path / "missing_scratch"
    seat = SeatProfile("s", "crash", "m", "high")
    for func, expected_kind, expected_msg in (
        ("boom", "runner_error", "kaboom"),
        ("bad_type", "runner_error", "SeatResult"),
        ("empty_err", "invalid_output", "blank"),
        ("neither", "invalid_output", ""),
    ):
        r = _run_code(
            code, seat, custom={"crash": RunnerSpec(crasher, func)}, scratch=missing
        )
        assert r.record.error_kind == expected_kind
        if expected_msg:
            assert expected_msg in r.record.error_message

    override_claude = scripted_runner(["override-ok"])
    r5 = _run_code(
        code,
        SeatProfile("opus", "claude", "claude-opus-5-5", "high"),
        custom={},
        scratch=missing,
        override=override_claude.override("claude"),
    )
    assert r5.record.ok and r5.record.reply == "override-ok"
    assert [req.call_id for req in override_claude.requests] == [r5.record.call_id]

    with pytest.raises(ConfigError, match="neither /work nor inside a mount"):
        _run_code(
            code,
            seat,
            custom={"crash": RunnerSpec(crasher, "boom")},
            cwd=PurePosixPath("/outside"),
            scratch=tmp_path,
        )


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap unavailable")
def test_builtin_bwrap_sandbox_runs_git_diff_records_usage_and_scrubs_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    git_repo.commit("base", files={"a.py": "x = 1\n"})
    git_repo.branch("feat")
    git_repo.commit("change", files={"a.py": "x = 2\n"})

    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    auth_secret = "sk-codex-oauth-0123456789abcdef"
    auth_file = home / ".codex" / "auth.json"
    auth_file.write_text(json.dumps({"token": auth_secret}), encoding="utf-8")
    env_secret = "env_secret_token_987654321"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AGENTKIT_REVIEW_CODEX_SECRET", env_secret)

    release_bin = tmp_path / "pkg" / "releases" / "1.0" / "bin"
    shim_bin = tmp_path / "local" / "bin"
    shim_bin.mkdir(parents=True)
    _write_exec(
        release_bin / "codex",
        "#!/bin/sh\ncat >/dev/null\n"
        '[ -z "$(ls -A)" ] && [ "$(pwd)" = /work ] && empty=yes || empty=no\n'
        "! touch /code/bad 2>/dev/null && ro=yes || ro=no\n"
        f"[ -e {shlex.quote(str(shim_bin))} ] && shim=seen || shim=hidden\n"
        "diff_hit=$(git -C /code diff --cached HEAD | grep -c '+x = 2')\n"
        "att=$(cat /attachments/note)\n"
        'auth_copy=$(cat "$HOME/.codex/auth.json")\n'
        'printf \'{"type":"thread.started","thread_id":"thr-123"}\\n\'\n'
        'printf \'{"type":"item.completed","item":{"type":"agent_message","text":"%s %s %s %s %s %s"}}\\n\' '
        '"$empty" "$ro" "$shim" "$diff_hit" "$att" "$AGENTKIT_REVIEW_CODEX_SECRET"\n'
        'printf \'{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":20,"output_tokens":15}}\\n\'\n'
        'printf "leaked %s\\n" "$auth_copy" >&2\n',
    )
    (tmp_path / "pkg" / "current").symlink_to(release_bin.parent)
    (shim_bin / "codex").symlink_to(tmp_path / "pkg" / "current" / "bin" / "codex")
    monkeypatch.setenv("PATH", f"{shim_bin}:/usr/bin:/bin")

    calls_db = tmp_path / "calls.sqlite"
    scrubber = SecretScrubber()
    tags = {
        "run_id": "run-1",
        "command": "code-review",
        "stage": "find",
        "seat": "sol",
        "attempt": "1",
    }
    with freeze_workspace(
        git_repo.target(), {"note": "ctx"}, staging_dir=tmp_path / "stage"
    ) as ws:
        res = run_attempt(
            seat=SeatProfile("sol", "codex", "gpt-6.2-sol", "high"),
            attempt=1,
            mounts=ws.mounts,
            cwd=CODE_MOUNT,
            prompt="review this",
            timeout_seconds=30.0,
            memory_limit_mb=0,
            scratch_dir=tmp_path / "scratch",
            custom_runners={},
            harness_options={
                "codex": BuiltinHarnessOptions(
                    secret_env=("AGENTKIT_REVIEW_CODEX_SECRET",),
                    auth_files=(auth_file,),
                )
            },
            tags=tags,
            scrubber=scrubber,
        )

    rec = res.record
    assert res.ledger_error is None and rec.ok, rec.error_message
    assert rec.home_isolated is True and rec.native_session_id == "thr-123"
    assert rec.usage == TokenUsage(
        input_tokens=80,
        cache_read_tokens=20,
        cache_write_tokens=None,
        output_tokens=15,
        context_tokens=None,
    )
    assert rec.reply is not None and rec.reply.startswith("yes yes hidden 1 ctx ")
    assert env_secret not in rec.reply
    assert auth_secret not in (rec.transcript or b"").decode("utf-8", "replace")
    assert auth_secret not in scrubber.scrub_text(auth_secret)

    save_call(rec, ledger_path=calls_db, scrubber=scrubber)
    saved = read_call(rec.call_id, ledger_path=calls_db)
    assert saved is not None and saved.source == "agentkit-review"
    assert (
        saved.home_isolated is True and saved.usage == rec.usage and saved.tags == tags
    )
    raw_db = calls_db.read_bytes()
    assert auth_secret.encode() not in raw_db and env_secret.encode() not in raw_db


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap unavailable")
def test_builtin_bwrap_setup_error_skips_retries_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    git_repo.commit(
        "base",
        files={
            "agentkit.review.toml": (
                '[classifiers.risk]\nquestion = "Ship?"\n'
                'choices = [{name = "yes", meaning = "ok"}, {name = "no", meaning = "hold"}]\n'
            ),
            "a.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    git_repo.commit("chg", files={"a.py": "x = 2\n"})

    fake_bin = tmp_path / "bin"
    _write_exec(
        fake_bin / "claude",
        "#!/bin/sh\ncat >/dev/null\n"
        'printf \'{"type":"result","subtype":"error","is_error":true,"result":"Not logged in"}\'\n'
        "exit 1\n",
    )
    _write_fake_memrun(fake_bin)
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")

    calls_db = tmp_path / "calls.sqlite"
    host = host_config_writer(
        calls_database=calls_db,
        limits={"memory_limit_mb": 4096, "staging_dir": "/tmp"},
        retries=(0.0, 0.0),
        profiles={"opus": ("claude", "claude-opus-5-5")},
        panel={"classifier": "opus"},
    )
    res = classify("risk", git_repo.target(), host_config=host)
    assert res.status == "failed" and len(res.call_ids) == 1
    saved = read_call(res.call_ids[0], ledger_path=calls_db)
    assert saved is not None and saved.error_kind == "setup_failed"
    assert "Not logged in" in saved.error_message


def test_initial_scrubber_loads_secret_env_and_auth_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_tok = "env_secret_value_12345"
    json_tok = "json-oauth-token-0123456789"
    kv_tok = "plain-kv-token-9876543210"
    monkeypatch.setenv("TEST_INIT_SECRET", env_tok)
    jfile, pfile, subdir = (
        tmp_path / "creds.json",
        tmp_path / "auth.txt",
        tmp_path / "d",
    )
    jfile.write_text(json.dumps({"nested": [json_tok]}), encoding="utf-8")
    pfile.write_text(f"API_KEY={kv_tok}\n", encoding="utf-8")
    subdir.mkdir()
    fifo = tmp_path / "auth.fifo"
    os.mkfifo(fifo)

    scrubber = initial_scrubber(
        {
            "claude": BuiltinHarnessOptions(
                secret_env=("TEST_INIT_SECRET", "MISSING_ENV"),
                auth_files=(
                    jfile,
                    tmp_path / "missing.json",
                    subdir,
                    fifo,
                    Path("~nonexistent_user_for_agentkit-review/a"),
                ),
            ),
            "codex": BuiltinHarnessOptions(auth_files=(jfile, pfile)),
        }
    )
    out = scrubber.scrub_text(f"{env_tok} {json_tok} {kv_tok}")
    assert all(tok not in out for tok in (env_tok, json_tok, kv_tok))


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap unavailable")
def test_review_and_privacy_seats_pass_short_lane_to_launch_hook_and_work_without_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    git_repo.commit(
        "base",
        files={
            "rules.md": "No bugs.\n",
            "agentkit.review.toml": '[code_review]\nrules = ["rules.md"]\n',
            "a.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    git_repo.commit("chg", files={"a.py": "x = 2\n"})

    fake_bin = tmp_path / "bin"
    _write_exec(
        fake_bin / "claude",
        "#!/bin/sh\n"
        'prompt="$(cat)"\n'
        'printf \'{"type":"system","subtype":"init","session_id":"s-1","mcp_servers":[{"name":"review","status":"connected"}]}\\n\'\n'
        'case "$prompt" in\n'
        '  *"Report only problems"*) printf \'{"type":"result","subtype":"success","is_error":false,"result":"{\\\\"issues\\\\": []}"}\\n\' ;;\n'
        '  *) printf \'{"type":"result","subtype":"success","is_error":false,"result":"{\\\\"choice\\\\": \\\\"clean\\\\", \\\\"reason\\\\": \\\\"ok\\\\"}"}\\n\' ;;\n'
        "esac\n",
    )
    _write_fake_memrun(fake_bin)
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")

    hook_log = tmp_path / "hook-events.jsonl"
    hook_script = _write_exec(
        tmp_path / "launch_hook.py",
        "import json, os, sys\n"
        "cmd = sys.argv[1]\n"
        "req = json.loads(sys.stdin.read())\n"
        "with open(os.environ['HOOK_LOG'], 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'cmd': cmd, 'req': req}) + '\\n')\n"
        "if cmd == 'prepare':\n"
        "    print(json.dumps({'v': 1, 'lease_id': 'lease-1', 'lease_epoch': 1}))\n",
    )
    monkeypatch.setenv("HOOK_LOG", str(hook_log))
    monkeypatch.setenv(
        "AGENTKIT_LAUNCH_HOOK",
        f"{shlex.quote(sys.executable)} {shlex.quote(str(hook_script))}",
    )
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)

    host = host_config_writer(
        limits={"memory_limit_mb": 4096, "staging_dir": "/tmp"},
        retries=(),
        profiles={"opus": ("claude", "claude-opus-5-5")},
        panel={
            "finders": ["opus"],
            "deduper": "opus",
            "voters": ["opus"],
            "classifier": "opus",
        },
        extra_toml="[privacy_check]\ninclude_builtin = true\n",
    )

    review_res = review(git_repo.target(), host_config=host)
    assert review_res.status == "ok", review_res.step_failures
    priv_res = privacy_check(git_repo.target(), host_config=host)
    assert priv_res.status == "ok" and priv_res.choice == "clean", (
        priv_res.step_failures
    )

    events = [
        json.loads(line)
        for line in hook_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prepares = [e["req"] for e in events if e["cmd"] == "prepare"]
    assert len(prepares) == 2
    assert [p["lane"] for p in prepares] == ["short", "short"]
    assert [p["mode"] for p in prepares] == ["sandbox", "sandbox"]

    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    priv_no_hook = privacy_check(git_repo.target(), host_config=host)
    assert priv_no_hook.status == "ok" and priv_no_hook.choice == "clean"
    events_after = [
        line
        for line in hook_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(events_after) == len(events)


def test_missing_ripgrep_returns_setup_failed_so_fallbacks_and_quorum_succeed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    git_repo.seed_sample()
    real_which = shutil.which

    def which_without_rg(cmd: str, *args: Any, **kwargs: Any) -> str | None:
        return None if cmd == "rg" else real_which(cmd, *args, **kwargs)

    monkeypatch.setattr("agentkit.review._inspect.shutil.which", which_without_rg)

    calls_db = tmp_path / "fallback-calls.sqlite"
    fallback_host = host_config_writer(
        "fallback.toml",
        calls_database=calls_db,
        retries=(0.0, 0.0),
        profiles={"builtin": ("claude", "m-claude"), "custom": ("fake", "m1")},
        panel={
            "finders": [["builtin", "custom"]],
            "deduper": "custom",
            "voters": [["builtin", "custom"]],
        },
    )
    fallback_runner = scripted_runner(
        by_stage={
            "find": {"issues": [{"location": "hello.py:1", "problem": "bug"}]},
            "vote": lambda req: {
                "votes": [
                    {
                        "id": item["id"],
                        "verdict": "nit",
                        "reason": "minor",
                    }
                    for item in scripted_runner.finding_lines(req.prompt)
                ]
            },
        }
    )
    fallback_res = review(
        git_repo.target(),
        host_config=fallback_host,
        runner_override=fallback_runner.override("fake"),
    )
    assert fallback_res.status == "ok"
    assert [f.finding.problem for f in fallback_res.findings] == ["bug"]
    assert [(f.stage, f.seat) for f in fallback_res.step_failures] == [
        ("find", "builtin"),
        ("vote", "builtin"),
    ]
    assert all(
        "setup_failed" in f.error and "ripgrep" in f.error
        for f in fallback_res.step_failures
    )
    builtin_records = [
        rec
        for cid in fallback_res.call_ids
        if (rec := read_call(cid, ledger_path=calls_db)) is not None
        and rec.tags["seat"] == "builtin"
    ]
    assert len(builtin_records) == 2
    assert all(rec.error_kind == "setup_failed" for rec in builtin_records)

    quorum_host = host_config_writer(
        "quorum.toml",
        retries=(0.0,),
        profiles={"builtin": ("claude", "m-claude"), "custom": ("fake", "m1")},
        panel={
            "finders": ["builtin", "custom"],
            "min_finders": 1,
            "deduper": "custom",
            "voters": ["builtin", "custom"],
            "min_voters": 1,
        },
    )
    quorum_runner = scripted_runner(by_stage={"find": {"issues": []}})
    quorum_res = review(
        git_repo.target(),
        host_config=quorum_host,
        runner_override=quorum_runner.override("fake"),
    )
    assert quorum_res.status == "ok"
    assert [(f.stage, f.seat) for f in quorum_res.step_failures] == [
        ("find", "builtin")
    ]
    assert "ripgrep" in quorum_res.step_failures[0].error

    with pytest.raises(ConfigError, match="memory_limit_mb"):
        run_attempt(
            seat=SeatProfile("builtin", "claude", "m-claude", "high"),
            attempt=1,
            mounts={CODE_MOUNT: git_repo.path},
            cwd=CODE_MOUNT,
            prompt="hi",
            timeout_seconds=10.0,
            memory_limit_mb=8,
            scratch_dir=tmp_path / "scratch",
            custom_runners={},
        )
