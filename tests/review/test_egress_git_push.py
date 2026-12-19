"""Tests for git-push-gate and the portable POSIX sh thin git wrapper."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import InputError, SeatRequest, SeatResult, privacy_recheck
from agentkit.review._cli import EXIT_OK, main
from agentkit.review._egress import (
    classify_git_remote,
    parse_git_push_args,
    render_git_wrapper,
    run_git_push_gate,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_pair(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "remote.git"
    work = tmp_path / "work"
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


def _init_detached(root: Path) -> tuple[Path, Path, Path]:
    bare, gdir, wt = root / "bare.git", root / "detached.git", root / "wt"
    wt.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "--bare", str(bare)], check=True, capture_output=True
    )
    base = ["git", f"--git-dir={gdir}", f"--work-tree={wt}"]
    subprocess.run([*base, "init", "-b", "main"], check=True, capture_output=True)
    for args in (
        ("config", "user.name", "Test"),
        ("config", "user.email", "t@e"),
        ("remote", "add", "origin", str(bare)),
    ):
        subprocess.run(["git", f"--git-dir={gdir}", *args], check=True)
    (wt / "ok.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run([*base, "add", "ok.txt"], check=True)
    subprocess.run([*base, "commit", "-m", "ok"], check=True, capture_output=True)
    return bare, gdir, wt


def _write_host(
    hcw: Any,
    *,
    runs_db: Path,
    extra_toml: str = "",
) -> Path:
    return hcw(
        "host.toml",
        runs_database=runs_db,
        profiles={"fast": ("fake", "m-fast"), "strong": ("fake", "m-strong")},
        panel={"finders": ["strong"], "voters": ["strong"], "classifier": "strong"},
        extra_toml=extra_toml,
    )


def test_parse_git_push_args_and_remote_classification() -> None:
    p = parse_git_push_args(
        ["-C", "/repo", "--no-pager", "push", "--no-verify", "origin", "main"]
    )
    assert p.global_opts == ("-C", "/repo", "--no-pager")
    assert p.push_args == ("--no-verify", "origin", "main")
    assert p.is_help is False and p.is_dry_run is False

    assert parse_git_push_args(["push", "--help"]).is_help is True
    assert (
        parse_git_push_args(["push", "--dry-run", "origin", "main"]).is_dry_run is True
    )
    assert (
        parse_git_push_args(["push", "-n", "--no-dry-run", "origin", "main"]).is_dry_run
        is False
    )
    # Option values resembling flags must not trigger dry-run or help (I31).
    for argv in (
        ["push", "-o", "-n", "origin", "main"],
        ["push", "-o", "--help", "origin", "main"],
        ["push", "-fo", "-n", "origin", "main"],
        ["push", "--push-option", "-n", "origin", "main"],
        ["push", "--repo", "--help", "main"],
        ["push", "--receive-pack", "-n", "origin", "main"],
        ["push", "--exec", "--dry-run", "origin", "main"],
        ["push", "--recurse-submodules", "-n", "origin", "main"],
    ):
        parsed = parse_git_push_args(argv)
        assert parsed.is_dry_run is False and parsed.is_help is False, argv
    assert parse_git_push_args(["push", "-fn", "origin", "main"]).is_dry_run is True

    with pytest.raises(InputError, match="push"):
        parse_git_push_args(["status"])

    assert classify_git_remote(
        "https://github.com/Acme/App.git", gated_hosts=("github.com",)
    ) == (True, "acme/app")
    assert classify_git_remote(
        "git@github.com:Acme/App.git", gated_hosts=("github.com",)
    ) == (True, "acme/app")
    assert classify_git_remote(
        "ssh://git@github.com:22/Acme/App.git", gated_hosts=("github.com",)
    ) == (True, "acme/app")
    assert classify_git_remote(
        "/tmp/bare.git", gated_hosts=("github.com",), gate_all_remotes=False
    ) == (False, None)
    assert classify_git_remote(
        "/tmp/bare.git", gated_hosts=("github.com",), gate_all_remotes=True
    ) == (True, None)


def test_git_push_gate_root_ff_body_branch_tag_noverify_and_recheck(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = _init_pair(tmp_path)
    runs_db = tmp_path / "state" / "runs.sqlite"
    host_toml = _write_host(
        host_config_writer,
        runs_db=runs_db,
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
            "gate_all_git_remotes = true\n"
        ),
    )

    calls: list[tuple[str, str]] = []

    def _runner(req: SeatRequest) -> SeatResult:
        calls.append((req.seat.name, req.prompt))
        if req.seat.name == "strong":
            return SeatResult(reply='{"choice": "clean", "reason": "verified ok"}')
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    # 1. Clean initial root commit push passes silently.
    (work / "a.txt").write_text("hello\n", encoding="utf-8")
    _git(work, "add", "a.txt")
    _git(work, "commit", "-m", "initial commit")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 0
    )
    assert err.getvalue() == ""
    assert len(calls) == 1
    _git(work, "push", "origin", "main")

    # 2. Up-to-date push runs zero LLM calls.
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert len(calls) == 1

    # 3. Leak hidden ONLY in commit message body (not subject!) is blocked even with --no-verify.
    (work / "a.txt").write_text("hello v2\n", encoding="utf-8")
    _git(work, "commit", "-am", "clean subject\n\nbody mentions SECRET_LEAK")
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "--no-verify", "origin", "main"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 1
    err_txt = err.getvalue()
    assert "blocked by privacy gate" in err_txt
    assert "agentkit review privacy-recheck " in err_txt
    assert len(calls) == 2

    # 4. Strong recheck approves exact commit -> retry git-push-gate hits cache and passes!
    verdict_id = err_txt.split("agentkit review privacy-recheck ", 1)[1].split()[0]
    re = privacy_recheck(
        verdict_id=verdict_id,
        host_config=host_toml,
        runner_override={"fake": _runner},
    )
    assert re.status == "ok" and re.choice == "clean"
    assert len(calls) == 3

    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert len(calls) == 3  # Cache hit!
    _git(work, "push", "origin", "main")

    # 5. Leak in branch ref name is blocked even when commit is already on remote.
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "HEAD:refs/heads/feat/SECRET_LEAK"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 1
    assert "SECRET_LEAK" in err.getvalue()

    # 6. Leak in annotated tag message is blocked.
    _git(work, "tag", "-a", "v1.0", "-m", "release SECRET_LEAK")
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "v1.0"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 1

    # 7. Branch deletion passes cleanly without blocking.
    _git(work, "checkout", "-b", "temp-branch")
    _git(work, "push", "origin", "temp-branch")
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", ":temp-branch"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )

    # 8. New feature branch branched from origin/main checks only unpushed commits.
    _git(work, "checkout", "-b", "feat-clean", "main")
    (work / "feat.txt").write_text("clean feature\n", encoding="utf-8")
    _git(work, "add", "feat.txt")
    _git(work, "commit", "-m", "add clean feature")
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "feat-clean"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    _git(work, "push", "origin", "feat-clean")

    # 9. Force-push of diverged branch inspects the new commit and blocks leaks.
    _git(work, "commit", "--amend", "-m", "amended with SECRET_LEAK")
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "--force", "origin", "feat-clean"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 1
    assert "SECRET_LEAK" in err.getvalue()

    # 10. Non-gated local remote passes through with zero classifier calls when gate_all_git_remotes=false.
    ungated_host = _write_host(
        host_config_writer,
        runs_db=tmp_path / "ungated.sqlite",
        extra_toml='[privacy_check]\nmode = "inline"\nclassifier = "fast"\n',
    )
    before = len(calls)
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "--force", "origin", "feat-clean"],
            host_config=ungated_host,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert len(calls) == before

    # Ensure bare remote still matches main.
    assert _git(bare, "rev-parse", "refs/heads/main") == _git(work, "rev-parse", "main")


def test_portable_git_wrapper_fast_path_and_end_to_end_push_gate(
    tmp_path: Path, host_config_writer: Any, capsys: Any
) -> None:
    bare, work = _init_pair(tmp_path)
    (work / "clean.txt").write_text("safe content\n", encoding="utf-8")
    _git(work, "add", "clean.txt")
    _git(work, "commit", "-m", "init clean")

    runner_py = tmp_path / "runner.py"
    runner_py.write_text(
        "from agentkit.review import SeatResult\n"
        "def run_seat(req):\n"
        "    if 'BLOCK_ME' in req.prompt:\n"
        '        return SeatResult(reply=\'{"choice":"leak","reason":"blocked"}\')\n'
        '    return SeatResult(reply=\'{"choice":"clean","reason":"ok"}\')\n',
        encoding="utf-8",
    )
    host_toml = host_config_writer(
        "host.toml",
        runs_database=tmp_path / "runs.sqlite",
        runners={"local": (runner_py, "run_seat")},
        profiles={"fast": ("local", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
        ),
    )

    # Verify CLI --print-wrapper outputs a valid POSIX sh script.
    rc = main(["git-push-gate", "--host", str(host_toml), "--print-wrapper"])
    assert rc == EXIT_OK
    printed = capsys.readouterr().out
    assert printed.startswith("#!/bin/sh\n")
    assert "git-push-gate" in printed

    # Install wrapper and a minimal `agentkit` shim in an isolated bin dir.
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
    env = {**os.environ, "PATH": f"{bin_dir}:{real_git_dir}:/usr/bin:/bin"}

    # 1. Non-push command executes directly without blocking.
    st = subprocess.run(
        [str(git_wrapper), "-C", str(work), "status", "--short"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert st.returncode == 0

    # 2. Clean git push succeeds through the wrapper and updates bare remote.
    ok_push = subprocess.run(
        [str(git_wrapper), "-C", str(work), "push", "origin", "main"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_push.returncode == 0, ok_push.stderr
    pushed_sha = _git(work, "rev-parse", "HEAD")
    assert _git(bare, "rev-parse", "refs/heads/main") == pushed_sha

    # 3. Leaked commit is blocked even with --no-verify, and remote stays at old SHA!
    (work / "leak.txt").write_text("contains BLOCK_ME\n", encoding="utf-8")
    _git(work, "add", "leak.txt")
    _git(work, "commit", "-m", "add leak")
    blocked_push = subprocess.run(
        [str(git_wrapper), "-C", str(work), "push", "--no-verify", "origin", "main"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked_push.returncode != 0
    assert "blocked by privacy gate" in blocked_push.stderr
    assert _git(bare, "rev-parse", "refs/heads/main") == pushed_sha

    # 4. Wrapper fails closed when agentkit binary is absent.
    broken_wrapper = bin_dir / "git-broken"
    broken_wrapper.write_text(
        render_git_wrapper(agentkit_bin="nonexistent-agentkit-xyz"),
        encoding="utf-8",
    )
    os.chmod(broken_wrapper, 0o755)
    fail_closed = subprocess.run(
        [str(broken_wrapper), "-C", str(work), "push", "origin", "main"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_closed.returncode != 0
    assert "not found" in fail_closed.stderr


def test_wrapper_resolves_relative_host_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel_host = Path("cfg/host.toml")
    rendered = render_git_wrapper(host_config=rel_host)
    assert str((tmp_path / rel_host).resolve()) in rendered
    assert " --host cfg/host.toml" not in rendered
    assert "--exec --" in rendered


def test_git_push_gate_edge_cases_pushurl_triangular_intermediate_merge_detached_toctou(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = _write_host(
        host_config_writer,
        runs_db=tmp_path / "runs.sqlite",
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
        ),
    )

    def _runner(req: SeatRequest) -> SeatResult:
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    # 1. Intermediate commit adds secret and next commit removes it -> MUST still block (I22).
    _bare1, work1 = _init_pair(tmp_path / "inter")
    (work1 / "a.txt").write_text("base\n", encoding="utf-8")
    _git(work1, "add", "a.txt")
    _git(work1, "commit", "-m", "base")
    _git(work1, "push", "origin", "main")
    (work1 / "secret.txt").write_text("SECRET_LEAK\n", encoding="utf-8")
    _git(work1, "add", "secret.txt")
    _git(work1, "commit", "-m", "oops")
    (work1 / "secret.txt").unlink()
    _git(work1, "add", "-A")
    _git(work1, "commit", "-m", "remove oops")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work1), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "SECRET_LEAK" in err.getvalue()

    # 2. Abbreviated --no-veri and GIT_CONFIG_COUNT cannot skip hook (I25).
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.hooksPath")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "/dev/null")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work1), "push", "--no-veri", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "SECRET_LEAK" in err.getvalue()
    monkeypatch.delenv("GIT_CONFIG_COUNT")
    monkeypatch.delenv("GIT_CONFIG_KEY_0")
    monkeypatch.delenv("GIT_CONFIG_VALUE_0")

    # 3. Merge commit conflict resolution / evil merge is inspected via --cc (I19).
    _bare_m, work_m = _init_pair(tmp_path / "merge")
    (work_m / "f.txt").write_text("base\n", encoding="utf-8")
    _git(work_m, "add", "f.txt")
    _git(work_m, "commit", "-m", "base")
    _git(work_m, "push", "origin", "main")
    _git(work_m, "checkout", "-b", "b1")
    (work_m / "f.txt").write_text("from b1\n", encoding="utf-8")
    _git(work_m, "commit", "-am", "b1")
    _git(work_m, "push", "origin", "b1")
    _git(work_m, "checkout", "main")
    (work_m / "f.txt").write_text("from main\n", encoding="utf-8")
    _git(work_m, "commit", "-am", "main change")
    _git(work_m, "push", "origin", "main")
    subprocess.run(
        ["git", "-C", str(work_m), "merge", "--no-commit", "b1"],
        capture_output=True,
        check=False,
    )
    (work_m / "f.txt").write_text("conflict SECRET_LEAK\n", encoding="utf-8")
    _git(work_m, "add", "f.txt")
    _git(work_m, "commit", "-m", "merge b1")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work_m), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "SECRET_LEAK" in err.getvalue()

    # 4. Triangular fetch URL != pushurl does NOT exclude unpushed commits on new branch (I16).
    _priv_bare, work_t = _init_pair(tmp_path / "tri")
    pub_bare = tmp_path / "tri" / "pub.git"
    subprocess.run(
        ["git", "init", "--bare", str(pub_bare)], check=True, capture_output=True
    )
    (work_t / "p.txt").write_text("SECRET_LEAK\n", encoding="utf-8")
    _git(work_t, "add", "p.txt")
    _git(work_t, "commit", "-m", "private commit")
    _git(work_t, "push", "origin", "main")
    _git(work_t, "remote", "set-url", "--push", "origin", str(pub_bare))
    _git(work_t, "checkout", "-b", "pub-branch")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work_t), "push", "origin", "pub-branch"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "SECRET_LEAK" in err.getvalue()

    # 5. Multiple pushurls: first gated, second ungated -> MUST still check first (I14).
    bare_a = tmp_path / "multi" / "a.git"
    bare_b = tmp_path / "multi" / "b.git"
    work_u = tmp_path / "multi" / "work"
    subprocess.run(
        ["git", "init", "--bare", str(bare_a)], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "init", "--bare", str(bare_b)], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "init", "-b", "main", str(work_u)], check=True, capture_output=True
    )
    _git(work_u, "config", "user.name", "Test")
    _git(work_u, "config", "user.email", "test@example.com")
    _git(work_u, "remote", "add", "origin", str(bare_a))
    _git(work_u, "remote", "set-url", "--add", "--push", "origin", str(bare_a))
    _git(work_u, "remote", "set-url", "--add", "--push", "origin", str(bare_b))
    (work_u / "a.txt").write_text("SECRET_LEAK\n", encoding="utf-8")
    _git(work_u, "add", "a.txt")
    _git(work_u, "commit", "-m", "secret")
    seen_urls: list[str] = []

    def _classify_first_only(
        url: str, *, gated_hosts: Any, gate_all_remotes: bool = False
    ) -> tuple[bool, str | None]:
        seen_urls.append(url)
        return (url == str(bare_a), None)

    monkeypatch.setattr(
        "agentkit.review._egress.git_push.classify_git_remote", _classify_first_only
    )
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work_u), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert str(bare_a) in seen_urls
    monkeypatch.undo()

    # 6. Detached --git-dir / --work-tree works without failing on clean_env (I10).
    _det_bare, det_gdir, det_wt = _init_detached(tmp_path / "det")
    assert (
        run_git_push_gate(
            [
                f"--git-dir={det_gdir}",
                f"--work-tree={det_wt}",
                "push",
                "origin",
                "main",
            ],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )

    # 7. TOCTOU protection in execute=True: branch advancing during classification pushes ONLY approved SHA (I21).
    bare_toctou, work_toctou = _init_pair(tmp_path / "toctou")
    (work_toctou / "a.txt").write_text("approved v1\n", encoding="utf-8")
    _git(work_toctou, "add", "a.txt")
    _git(work_toctou, "commit", "-m", "v1")
    sha1 = _git(work_toctou, "rev-parse", "HEAD")

    def _advancing_runner(_req: SeatRequest) -> SeatResult:
        # Advance branch while classifier is running!
        (work_toctou / "a.txt").write_text("SECRET_LEAK v2\n", encoding="utf-8")
        _git(work_toctou, "commit", "-am", "unapproved v2")
        return SeatResult(reply='{"choice": "clean", "reason": "v1 clean"}')

    assert (
        run_git_push_gate(
            ["-C", str(work_toctou), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _advancing_runner},
            execute=True,
        )
        == 0
    )
    assert _git(work_toctou, "rev-parse", "HEAD") != sha1
    assert _git(bare_toctou, "rev-parse", "refs/heads/main") == sha1

    # 8. Exit-0 push that never invokes the pre-push hook fails closed (I25).
    fake_git = tmp_path / "fake-git"
    fake_git.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_git, 0o755)
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["push", "origin", "main"],
            host_config=host_toml,
            real_git=str(fake_git),
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "pre-push privacy hook did not run" in err.getvalue()


def test_git_push_gate_inspects_unpushed_commits_after_remote_set_url(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """After git remote set-url, stale local remote-tracking refs must not hide unpushed commits (#144)."""
    old_bare, work = _init_pair(tmp_path / "seturl")
    new_bare = tmp_path / "seturl" / "new_bare.git"
    subprocess.run(
        ["git", "init", "--bare", str(new_bare)], check=True, capture_output=True
    )

    (work / "a.txt").write_text("base\n", encoding="utf-8")
    _git(work, "add", "a.txt")
    _git(work, "commit", "-m", "c0 base")
    _git(work, "push", "origin", "main")
    # Seed new_bare with only c0 (not the upcoming private commit c1).
    _git(work, "push", str(new_bare), "main")

    # Push secret commit c1 to old_bare so local refs/remotes/origin/main points at c1.
    (work / "secret.txt").write_text("SECRET_LEAK\n", encoding="utf-8")
    _git(work, "add", "secret.txt")
    _git(work, "commit", "-m", "c1 private")
    _git(work, "push", "origin", "main")
    assert _git(work, "rev-parse", "refs/remotes/origin/main") == _git(
        work, "rev-parse", "HEAD"
    )

    # Switch origin URL to new_bare (git keeps stale refs/remotes/origin/main at c1).
    _git(work, "remote", "set-url", "origin", str(new_bare))
    (work / "a.txt").write_text("clean follow-up\n", encoding="utf-8")
    _git(work, "commit", "-am", "c2 clean")

    host_toml = _write_host(
        host_config_writer,
        runs_db=tmp_path / "runs.sqlite",
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
        ),
    )

    def _runner(req: SeatRequest) -> SeatResult:
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    # Updating existing remote branch main must still inspect c1 and block!
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "SECRET_LEAK" in err.getvalue()

    # Remote advancing past local fetch must not rescan published history on a new branch (I01).
    adv_bare, adv_work = _init_pair(tmp_path / "advanced")
    (adv_work / "old.txt").write_text("SECRET_LEAK\n", encoding="utf-8")
    _git(adv_work, "add", "old.txt")
    _git(adv_work, "commit", "-m", "old published commit")
    _git(adv_work, "push", "origin", "main")
    # Advance remote main from a second clone without fetching into adv_work.
    other = tmp_path / "advanced" / "other"
    subprocess.run(
        ["git", "clone", "-b", "main", str(adv_bare), str(other)],
        check=True,
        capture_output=True,
    )
    _git(other, "config", "user.name", "Test")
    _git(other, "config", "user.email", "test@example.com")
    (other / "remote_adv.txt").write_text("remote move\n", encoding="utf-8")
    _git(other, "add", "remote_adv.txt")
    _git(other, "commit", "-m", "remote advance")
    _git(other, "push", "origin", "main")
    # Push a clean new branch from adv_work; old published SECRET_LEAK stays excluded.
    _git(adv_work, "checkout", "-b", "feat-clean-new")
    (adv_work / "new.txt").write_text("clean new work\n", encoding="utf-8")
    _git(adv_work, "add", "new.txt")
    _git(adv_work, "commit", "-m", "clean feature")
    assert (
        run_git_push_gate(
            ["-C", str(adv_work), "push", "origin", "feat-clean-new"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert old_bare.exists()


def test_git_push_gate_chained_hook_uses_worktree_root_and_git_env(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """Chained original pre-push hooks run from worktree root with git's hook env (#149)."""
    bare, work = _init_pair(tmp_path / "chain")
    sub = work / "nested" / "dir"
    sub.mkdir(parents=True)
    (work / "marker.txt").write_text("ok\n", encoding="utf-8")
    (sub / "f.txt").write_text("v1\n", encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-m", "v1")

    hook_log = tmp_path / "hook.log"
    orig_hook = work / ".git" / "hooks" / "pre-push"
    orig_hook.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        "body=$(cat)\n"
        "test -f ./marker.txt\n"
        "top=$(git rev-parse --show-toplevel)\n"
        "hp=$(git config --get core.hooksPath || true)\n"
        "usercfg=$(git config --get agentkit.review.testval || true)\n"
        f'printf "CWD=%s|TOP=%s|PREFIX=%s|HP=%s|UCFG=%s|R1=%s|BODY=%s\\n" '
        f'"$(pwd -P)" "$top" "${{GIT_PREFIX:-}}" "$hp" "$usercfg" "$1" "$body" >> {str(hook_log)!r}\n'
        "if [ -f ./fail-hook ]; then exit 7; fi\n",
        encoding="utf-8",
    )
    os.chmod(orig_hook, 0o755)

    host_toml = _write_host(
        host_config_writer,
        runs_db=tmp_path / "runs.sqlite",
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
        ),
    )

    def _runner(req: SeatRequest) -> SeatResult:
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "blocked"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()

    # 1. `git -C work -c agentkit.review.testval=ok push` runs chained hook at worktree root without temp hooksPath (I11).
    assert (
        run_git_push_gate(
            [
                "-C",
                str(work),
                "-c",
                "agentkit.review.testval=ok",
                "push",
                "origin",
                "main",
            ],
            host_config=host_toml,
            cwd=other_cwd,
            runner_override={"fake": _runner},
            execute=True,
        )
        == 0
    )
    lines = hook_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert f"CWD={work.resolve()}|TOP={work.resolve()}|PREFIX=|HP=|UCFG=ok|" in lines[0]
    assert "R1=origin|BODY=refs/heads/main " in lines[0]

    # 2. Push from subdirectory runs chained hook at worktree root with GIT_PREFIX.
    (sub / "f.txt").write_text("v2\n", encoding="utf-8")
    _git(work, "commit", "-am", "v2")
    assert (
        run_git_push_gate(
            ["push", "origin", "main"],
            host_config=host_toml,
            cwd=sub,
            runner_override={"fake": _runner},
            execute=True,
        )
        == 0
    )
    lines = hook_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert f"CWD={work.resolve()}|TOP={work.resolve()}|PREFIX=nested/dir/|" in lines[1]

    # 3. Failing chained hook aborts push without reporting privacy gate block.
    (work / "fail-hook").write_text("fail\n", encoding="utf-8")
    (sub / "f.txt").write_text("v3\n", encoding="utf-8")
    _git(work, "add", str(sub / "f.txt"))
    _git(work, "commit", "-m", "v3")
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "main"],
        host_config=host_toml,
        cwd=other_cwd,
        runner_override={"fake": _runner},
        stderr=err,
        execute=True,
    )
    assert rc != 0
    assert "blocked by privacy gate" not in err.getvalue()
    (work / "fail-hook").unlink()

    # 4. Privacy gate block prevents chained hook from running.
    before_count = len(hook_log.read_text(encoding="utf-8").splitlines())
    (sub / "f.txt").write_text("SECRET_LEAK\n", encoding="utf-8")
    _git(work, "commit", "-am", "v4 leak")
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            cwd=other_cwd,
            runner_override={"fake": _runner},
            execute=True,
        )
        == 1
    )
    assert len(hook_log.read_text(encoding="utf-8").splitlines()) == before_count
    assert bare.exists()

    # 5. Detached --git-dir / --work-tree preserves GIT_DIR and GIT_WORK_TREE in chained hook.
    _det_bare, det_gdir, det_wt = _init_detached(tmp_path / "det_hook")
    det_log = tmp_path / "det_hook.log"
    det_hook = det_gdir / "hooks" / "pre-push"
    det_hook.write_text(
        "#!/bin/sh\n"
        "cat >/dev/null\n"
        f'printf "GIT_DIR=%s|GIT_WT=%s\\n" "${{GIT_DIR:-}}" "${{GIT_WORK_TREE:-}}" > {str(det_log)!r}\n',
        encoding="utf-8",
    )
    os.chmod(det_hook, 0o755)
    assert (
        run_git_push_gate(
            [
                f"--git-dir={det_gdir}",
                f"--work-tree={det_wt}",
                "push",
                "origin",
                "main",
            ],
            host_config=host_toml,
            cwd=other_cwd,
            runner_override={"fake": _runner},
            execute=True,
        )
        == 0
    )
    det_out = det_log.read_text(encoding="utf-8").strip()
    assert det_out == f"GIT_DIR={det_gdir}|GIT_WT={det_wt}"


def test_git_push_gate_anchored_regex_and_intact_diff_markers(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """Line-start/end anchored regex matches added lines while diff.patch keeps '+' markers for LLMs (#150, I05, I06)."""
    _bare, work = _init_pair(tmp_path / "anchored")
    host_toml = _write_host(
        host_config_writer,
        runs_db=tmp_path / "runs.sqlite",
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "anchored-key"\n'
            'pattern = "(?m)^SECRET_START=[A-Za-z0-9]+$"\n'
        ),
    )

    prompts: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        prompts.append(req.prompt)
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    # 1. Added YAML list item / indented line keeps '+' prefix in diff.patch for LLM classifiers (I05).
    (work / "items.yaml").write_text(
        "- added_item\n  indented_line\n", encoding="utf-8"
    )
    _git(work, "add", "items.yaml")
    _git(work, "commit", "-m", "add yaml")
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
        == 0
    )
    assert len(prompts) == 1
    assert "+- added_item" in prompts[0]
    assert "+  indented_line" in prompts[0]
    _git(work, "push", "origin", "main")

    # 2. Anchored ^...$ regex matches added CRLF line without LLM call (#150, I06).
    (work / "env.txt").write_bytes(b"SECRET_START=live999999\r\n")
    _git(work, "add", "env.txt")
    _git(work, "commit", "-m", "add anchored secret")
    err = io.StringIO()
    assert (
        run_git_push_gate(
            ["-C", str(work), "push", "origin", "main"],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        == 1
    )
    assert "file:anchored-key" in err.getvalue()
    assert len(prompts) == 1
