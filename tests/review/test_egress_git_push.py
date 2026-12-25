"""Tests for git-push-gate and the portable POSIX sh thin git wrapper."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from egress_support import (
    GATE_ALL_REMOTES,
    INLINE_CHECK,
    check_git,
    check_push,
    commit,
    git,
    init_bare,
    init_pair,
    install_git_wrapper,
    leak_runner,
)

from agentkit.review import InputError, SeatRequest, SeatResult, privacy_recheck
from agentkit.review._cli import EXIT_OK, main
from agentkit.review._egress import (
    classify_git_remote,
    parse_git_push_args,
    render_git_wrapper,
)


def _init_detached(root: Path) -> tuple[Path, Path, Path]:
    bare, gdir, wt = root / "bare.git", root / "detached.git", root / "wt"
    wt.mkdir(parents=True)
    init_bare(bare)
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

    for url in (
        "https://github.com/Acme/App.git",
        "https://www.github.com/Acme/App.git",
        "git@github.com:Acme/App.git",
        "ssh://git@github.com:22/Acme/App.git",
        "ssh://git@ssh.github.com:443/Acme/App.git",
    ):
        assert classify_git_remote(url, gated_hosts=("github.com",)) == (
            True,
            "acme/app",
        )
    assert classify_git_remote(
        "/tmp/bare.git", gated_hosts=("github.com",), gate_all_remotes=False
    ) == (False, None)
    assert classify_git_remote(
        "/tmp/bare.git", gated_hosts=("github.com",), gate_all_remotes=True
    ) == (True, None)


def test_git_push_gate_root_ff_body_branch_tag_noverify_and_recheck(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = init_pair(tmp_path)
    runs_db = tmp_path / "state" / "runs.sqlite"
    host_toml = host_config_writer.privacy(
        runs_database=runs_db,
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
    commit(work, "a.txt", "hello\n", "initial commit")
    rc, err = check_push(host_toml, _runner, work, "origin", "main")
    assert rc == 0
    assert err == ""
    assert len(calls) == 1
    git(work, "push", "origin", "main")

    # 2. Up-to-date push runs zero LLM calls.
    assert check_push(host_toml, _runner, work, "origin", "main")[0] == 0
    assert len(calls) == 1

    # 3. Leak hidden ONLY in commit message body (not subject!) is blocked even with --no-verify.
    (work / "a.txt").write_text("hello v2\n", encoding="utf-8")
    git(work, "commit", "-am", "clean subject\n\nbody mentions SECRET_LEAK")
    rc, err = check_push(host_toml, _runner, work, "--no-verify", "origin", "main")
    assert rc == 1
    assert "blocked by privacy gate" in err
    assert "agentkit review privacy-recheck " in err
    assert len(calls) == 2

    # 4. Strong recheck approves exact commit -> retry git-push-gate hits cache and passes!
    verdict_id = err.split("agentkit review privacy-recheck ", 1)[1].split()[0]
    re = privacy_recheck(
        verdict_id=verdict_id,
        host_config=host_toml,
        runner_override={"fake": _runner},
    )
    assert re.status == "ok" and re.choice == "clean"
    assert len(calls) == 3

    assert check_push(host_toml, _runner, work, "origin", "main")[0] == 0
    assert len(calls) == 3  # Cache hit!
    git(work, "push", "origin", "main")

    # 5. Leak in branch ref name is blocked even when commit is already on remote.
    rc, err = check_push(
        host_toml,
        _runner,
        work,
        "origin",
        "HEAD:refs/heads/feat/SECRET_LEAK",
    )
    assert rc == 1
    assert "SECRET_LEAK" in err

    # 6. Leak in annotated tag message is blocked.
    git(work, "tag", "-a", "v1.0", "-m", "release SECRET_LEAK")
    rc, err = check_push(host_toml, _runner, work, "origin", "v1.0")
    assert rc == 1

    # 7. Branch deletion passes cleanly without blocking.
    git(work, "checkout", "-b", "temp-branch")
    git(work, "push", "origin", "temp-branch")
    assert check_push(host_toml, _runner, work, "origin", ":temp-branch")[0] == 0

    # 8. New feature branch branched from origin/main checks only unpushed commits.
    git(work, "checkout", "-b", "feat-clean", "main")
    commit(work, "feat.txt", "clean feature\n", "add clean feature")
    assert check_push(host_toml, _runner, work, "origin", "feat-clean")[0] == 0
    git(work, "push", "origin", "feat-clean")

    # 9. Force-push of diverged branch inspects the new commit and blocks leaks.
    git(work, "commit", "--amend", "-m", "amended with SECRET_LEAK")
    rc, err = check_push(host_toml, _runner, work, "--force", "origin", "feat-clean")
    assert rc == 1
    assert "SECRET_LEAK" in err

    # 10. Non-gated local remote passes through with zero classifier calls when gate_all_git_remotes=false.
    ungated_host = host_config_writer.privacy(
        runs_database=tmp_path / "ungated.sqlite",
        extra_toml=INLINE_CHECK,
    )
    before = len(calls)
    assert (
        check_push(ungated_host, _runner, work, "--force", "origin", "feat-clean")[0]
        == 0
    )
    assert len(calls) == before

    # Ensure bare remote still matches main.
    assert git(bare, "rev-parse", "refs/heads/main") == git(work, "rev-parse", "main")


def test_portable_git_wrapper_fast_path_and_end_to_end_push_gate(
    tmp_path: Path, host_config_writer: Any, capsys: Any
) -> None:
    bare, work = init_pair(tmp_path)
    commit(work, "clean.txt", "safe content\n", "init clean")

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
        extra_toml=GATE_ALL_REMOTES,
    )

    # Verify CLI --print-wrapper outputs a valid POSIX sh script.
    rc = main(["git-push-gate", "--host", str(host_toml), "--print-wrapper"])
    assert rc == EXIT_OK
    printed = capsys.readouterr().out
    assert printed.startswith("#!/bin/sh\n")
    assert "git-push-gate" in printed

    # Install wrapper and a minimal `agentkit` shim in an isolated bin dir.
    git_wrapper, path = install_git_wrapper(tmp_path / "bin", host_toml)
    env = {**os.environ, "PATH": path}

    # 1. Non-push command executes directly without blocking.
    subprocess.run(
        [str(git_wrapper), "-C", str(work), "status", "--short"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    # 2. Clean git push succeeds through the wrapper and updates bare remote.
    ok_push = subprocess.run(
        [str(git_wrapper), "-C", str(work), "push", "origin", "main"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_push.returncode == 0, ok_push.stderr
    pushed_sha = git(work, "rev-parse", "HEAD")
    assert git(bare, "rev-parse", "refs/heads/main") == pushed_sha

    # 3. Leaked commit is blocked even with --no-verify, and remote stays at old SHA!
    commit(work, "leak.txt", "contains BLOCK_ME\n", "add leak")
    blocked_push = subprocess.run(
        [str(git_wrapper), "-C", str(work), "push", "--no-verify", "origin", "main"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked_push.returncode != 0
    assert "blocked by privacy gate" in blocked_push.stderr
    assert git(bare, "rev-parse", "refs/heads/main") == pushed_sha

    # 4. Wrapper fails closed when agentkit binary is absent.
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("git", "readlink", "dirname", "basename"):
        (tools / name).symlink_to(shutil.which(name) or name)
    fail_closed = subprocess.run(
        [str(git_wrapper), "-C", str(work), "push", "origin", "main"],
        env={**env, "PATH": str(tools)},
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


def test_git_push_gate_edge_cases_pushurl_triangular_intermediate_merge_detached_toctou(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )

    # 1. Intermediate commit adds secret and next commit removes it -> MUST still block (I22).
    _bare1, work1 = init_pair(tmp_path / "inter")
    commit(work1, "a.txt", "base\n", "base")
    git(work1, "push", "origin", "main")
    commit(work1, "secret.txt", "SECRET_LEAK\n", "oops")
    (work1 / "secret.txt").unlink()
    git(work1, "add", "-A")
    git(work1, "commit", "-m", "remove oops")
    rc, err = check_push(host_toml, leak_runner(), work1, "origin", "main")
    assert rc == 1
    assert "SECRET_LEAK" in err

    # 2. Abbreviated --no-veri and GIT_CONFIG_COUNT cannot skip hook (I25).
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.hooksPath")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "/dev/null")
    rc, err = check_push(host_toml, leak_runner(), work1, "--no-veri", "origin", "main")
    assert rc == 1
    assert "SECRET_LEAK" in err
    monkeypatch.delenv("GIT_CONFIG_COUNT")
    monkeypatch.delenv("GIT_CONFIG_KEY_0")
    monkeypatch.delenv("GIT_CONFIG_VALUE_0")

    # 3. Merge commit conflict resolution / evil merge is inspected via --cc (I19).
    _bare_m, work_m = init_pair(tmp_path / "merge")
    commit(work_m, "f.txt", "base\n", "base")
    git(work_m, "push", "origin", "main")
    git(work_m, "checkout", "-b", "b1")
    (work_m / "f.txt").write_text("from b1\n", encoding="utf-8")
    git(work_m, "commit", "-am", "b1")
    git(work_m, "push", "origin", "b1")
    git(work_m, "checkout", "main")
    (work_m / "f.txt").write_text("from main\n", encoding="utf-8")
    git(work_m, "commit", "-am", "main change")
    git(work_m, "push", "origin", "main")
    subprocess.run(
        ["git", "-C", str(work_m), "merge", "--no-commit", "b1"],
        capture_output=True,
        check=False,
    )
    commit(work_m, "f.txt", "conflict SECRET_LEAK\n", "merge b1")
    rc, err = check_push(host_toml, leak_runner(), work_m, "origin", "main")
    assert rc == 1
    assert "SECRET_LEAK" in err

    # 4. Triangular fetch URL != pushurl does NOT exclude unpushed commits on new branch (I16).
    _priv_bare, work_t = init_pair(tmp_path / "tri")
    pub_bare = init_bare(tmp_path / "tri" / "pub.git")
    commit(work_t, "p.txt", "SECRET_LEAK\n", "private commit")
    git(work_t, "push", "origin", "main")
    git(work_t, "remote", "set-url", "--push", "origin", str(pub_bare))
    git(work_t, "checkout", "-b", "pub-branch")
    rc, err = check_push(host_toml, leak_runner(), work_t, "origin", "pub-branch")
    assert rc == 1
    assert "SECRET_LEAK" in err

    # 5. Multiple pushurls: first gated, second ungated -> MUST still check first (I14).
    bare_a, work_u = init_pair(tmp_path / "multi")
    bare_b = init_bare(tmp_path / "multi" / "b.git")
    git(work_u, "remote", "set-url", "--add", "--push", "origin", str(bare_a))
    git(work_u, "remote", "set-url", "--add", "--push", "origin", str(bare_b))
    commit(work_u, "a.txt", "SECRET_LEAK\n", "secret")
    seen_urls: list[str] = []

    def _classify_first_only(
        url: str, *, gated_hosts: Any, gate_all_remotes: bool = False
    ) -> tuple[bool, str | None]:
        seen_urls.append(url)
        return (url == str(bare_a), None)

    monkeypatch.setattr(
        "agentkit.review._egress.git_push.classify_git_remote", _classify_first_only
    )
    rc, err = check_push(host_toml, leak_runner(), work_u, "origin", "main")
    assert rc == 1
    assert str(bare_a) in seen_urls
    monkeypatch.undo()

    # 6. Detached --git-dir / --work-tree works without failing on clean_env (I10).
    _det_bare, det_gdir, det_wt = _init_detached(tmp_path / "det")
    assert (
        check_git(
            host_toml,
            leak_runner(),
            [
                f"--git-dir={det_gdir}",
                f"--work-tree={det_wt}",
                "push",
                "origin",
                "main",
            ],
        )[0]
        == 0
    )

    # 7. TOCTOU protection in execute=True: branch advancing during classification pushes ONLY approved SHA (I21).
    bare_toctou, work_toctou = init_pair(tmp_path / "toctou")
    commit(work_toctou, "a.txt", "approved v1\n", "v1")
    sha1 = git(work_toctou, "rev-parse", "HEAD")

    def _advancing_runner(_req: SeatRequest) -> SeatResult:
        # Advance branch while classifier is running!
        (work_toctou / "a.txt").write_text("SECRET_LEAK v2\n", encoding="utf-8")
        git(work_toctou, "commit", "-am", "unapproved v2")
        return SeatResult(reply='{"choice": "clean", "reason": "v1 clean"}')

    assert (
        check_push(
            host_toml,
            _advancing_runner,
            work_toctou,
            "origin",
            "main",
            execute=True,
        )[0]
        == 0
    )
    assert git(work_toctou, "rev-parse", "HEAD") != sha1
    assert git(bare_toctou, "rev-parse", "refs/heads/main") == sha1

    # 8. Exit-0 push that never invokes the pre-push hook fails closed (I25).
    fake_git = tmp_path / "fake-git"
    fake_git.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_git, 0o755)
    rc, err = check_git(
        host_toml, leak_runner(), ["push", "origin", "main"], real_git=str(fake_git)
    )
    assert rc == 1
    assert "pre-push privacy hook did not run" in err


def test_git_push_gate_inspects_unpushed_commits_after_remote_set_url(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """After git remote set-url, stale local remote-tracking refs must not hide unpushed commits (#144)."""
    _old_bare, work = init_pair(tmp_path / "seturl")
    new_bare = init_bare(tmp_path / "seturl" / "new_bare.git")

    commit(work, "a.txt", "base\n", "c0 base")
    git(work, "push", "origin", "main")
    # Seed new_bare with only c0 (not the upcoming private commit c1).
    git(work, "push", str(new_bare), "main")

    # Push secret commit c1 to old_bare so local refs/remotes/origin/main points at c1.
    commit(work, "secret.txt", "SECRET_LEAK\n", "c1 private")
    git(work, "push", "origin", "main")
    assert git(work, "rev-parse", "refs/remotes/origin/main") == git(
        work, "rev-parse", "HEAD"
    )

    # Switch origin URL to new_bare (git keeps stale refs/remotes/origin/main at c1).
    git(work, "remote", "set-url", "origin", str(new_bare))
    (work / "a.txt").write_text("clean follow-up\n", encoding="utf-8")
    git(work, "commit", "-am", "c2 clean")

    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )

    # Updating existing remote branch main must still inspect c1 and block!
    rc, err = check_push(host_toml, leak_runner(), work, "origin", "main")
    assert rc == 1
    assert "SECRET_LEAK" in err

    # Remote advancing past local fetch must not rescan published history on a new branch (I01).
    adv_bare, adv_work = init_pair(tmp_path / "advanced")
    commit(adv_work, "old.txt", "SECRET_LEAK\n", "old published commit")
    git(adv_work, "push", "origin", "main")
    # Advance remote main from a second clone without fetching into adv_work.
    other = tmp_path / "advanced" / "other"
    subprocess.run(
        ["git", "clone", "-b", "main", str(adv_bare), str(other)],
        check=True,
        capture_output=True,
    )
    git(other, "config", "user.name", "Test")
    git(other, "config", "user.email", "test@example.com")
    commit(other, "remote_adv.txt", "remote move\n", "remote advance")
    git(other, "push", "origin", "main")
    # Push a clean new branch from adv_work; old published SECRET_LEAK stays excluded.
    git(adv_work, "checkout", "-b", "feat-clean-new")
    commit(adv_work, "new.txt", "clean new work\n", "clean feature")
    assert (
        check_push(host_toml, leak_runner(), adv_work, "origin", "feat-clean-new")[0]
        == 0
    )


def test_git_push_gate_chained_hook_uses_worktree_root_and_git_env(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """Chained original pre-push hooks run from worktree root with git's hook env (#149)."""
    _bare, work = init_pair(tmp_path / "chain")
    sub = work / "nested" / "dir"
    sub.mkdir(parents=True)
    (work / "marker.txt").write_text("ok\n", encoding="utf-8")
    (sub / "f.txt").write_text("v1\n", encoding="utf-8")
    git(work, "add", ".")
    git(work, "commit", "-m", "v1")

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

    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()

    # 1. `git -C work -c agentkit.review.testval=ok push` runs chained hook at worktree root without temp hooksPath (I11).
    assert (
        check_git(
            host_toml,
            leak_runner(),
            [
                "-C",
                str(work),
                "-c",
                "agentkit.review.testval=ok",
                "push",
                "origin",
                "main",
            ],
            cwd=other_cwd,
            execute=True,
        )[0]
        == 0
    )
    lines = hook_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert f"CWD={work.resolve()}|TOP={work.resolve()}|PREFIX=|HP=|UCFG=ok|" in lines[0]
    assert "R1=origin|BODY=refs/heads/main " in lines[0]

    # 2. Push from subdirectory runs chained hook at worktree root with GIT_PREFIX.
    (sub / "f.txt").write_text("v2\n", encoding="utf-8")
    git(work, "commit", "-am", "v2")
    assert (
        check_git(
            host_toml, leak_runner(), ["push", "origin", "main"], cwd=sub, execute=True
        )[0]
        == 0
    )
    lines = hook_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert f"CWD={work.resolve()}|TOP={work.resolve()}|PREFIX=nested/dir/|" in lines[1]

    # 3. Failing chained hook aborts push without reporting privacy gate block.
    (work / "fail-hook").write_text("fail\n", encoding="utf-8")
    (sub / "f.txt").write_text("v3\n", encoding="utf-8")
    git(work, "add", str(sub / "f.txt"))
    git(work, "commit", "-m", "v3")
    rc, err = check_push(
        host_toml,
        leak_runner(),
        work,
        "origin",
        "main",
        cwd=other_cwd,
        execute=True,
    )
    assert rc != 0
    assert "blocked by privacy gate" not in err
    (work / "fail-hook").unlink()

    # 4. Privacy gate block prevents chained hook from running.
    before_count = len(hook_log.read_text(encoding="utf-8").splitlines())
    (sub / "f.txt").write_text("SECRET_LEAK\n", encoding="utf-8")
    git(work, "commit", "-am", "v4 leak")
    assert (
        check_push(
            host_toml,
            leak_runner(),
            work,
            "origin",
            "main",
            cwd=other_cwd,
            execute=True,
        )[0]
        == 1
    )
    assert len(hook_log.read_text(encoding="utf-8").splitlines()) == before_count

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
        check_git(
            host_toml,
            leak_runner(),
            [
                f"--git-dir={det_gdir}",
                f"--work-tree={det_wt}",
                "push",
                "origin",
                "main",
            ],
            cwd=other_cwd,
            execute=True,
        )[0]
        == 0
    )
    det_out = det_log.read_text(encoding="utf-8").strip()
    assert det_out == f"GIT_DIR={det_gdir}|GIT_WT={det_wt}"


def test_git_push_gate_anchored_regex_and_intact_diff_markers(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """Line-start/end anchored regex matches added lines while diff.patch keeps '+' markers for LLMs (#150, I05, I06)."""
    _bare, work = init_pair(tmp_path / "anchored")
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=(
            GATE_ALL_REMOTES + "[[privacy_check.regex_rules]]\n"
            'name = "anchored-key"\n'
            'pattern = "(?m)^SECRET_START=[A-Za-z0-9]+$"\n'
        ),
    )

    prompts: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        prompts.append(req.prompt)
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    # 1. Added YAML list item / indented line keeps '+' prefix in diff.patch for LLM classifiers (I05).
    commit(work, "items.yaml", "- added_item\n  indented_line\n", "add yaml")
    assert check_push(host_toml, _runner, work, "origin", "main")[0] == 0
    assert len(prompts) == 1
    assert "+- added_item" in prompts[0]
    assert "+  indented_line" in prompts[0]
    git(work, "push", "origin", "main")

    # 2. Anchored ^...$ regex matches added CRLF line without LLM call (#150, I06).
    (work / "env.txt").write_bytes(b"SECRET_START=live999999\r\n")
    git(work, "add", "env.txt")
    git(work, "commit", "-m", "add anchored secret")
    rc, err = check_push(host_toml, _runner, work, "origin", "main")
    assert rc == 1
    assert "file:anchored-key" in err
    assert len(prompts) == 1
