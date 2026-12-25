"""Regression tests for Slice 5 sync/CLI follow-up issues (#269, #272, #275, #281)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.memory import (
    FileOp,
    Pool,
    PublishRequest,
    RedirectEntry,
    _sync_git,
    append_item,
    commit_v3_snapshot,
    format_redirects,
    init_v3_pool,
    lint_store,
    load_routing,
    mint_repo_source,
    publish,
    sync_synced_pool,
)
from agentkit.memory._cli import main as cli_main


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def _setup_hosts(
    tmp_path: Path, *, subdir: str = ""
) -> tuple[Path, Path, Path, Path, Path]:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    repo_a = tmp_path / "repo_a"
    subprocess.run(["git", "clone", "-q", str(bare), str(repo_a)], check=True)
    _git(repo_a, "config", "user.name", "host-a")
    _git(repo_a, "config", "user.email", "a@test")
    pool_a = repo_a / subdir if subdir else repo_a
    init_v3_pool(pool_a, Pool.SYNCED)
    (repo_a / "README.txt").write_text("root file\n", encoding="utf-8")
    _git(repo_a, "add", "-A")
    _git(repo_a, "commit", "-q", "-m", "init")
    branch = _git(repo_a, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo_a, "push", "-q", "-u", "origin", branch)

    repo_b = tmp_path / "repo_b"
    subprocess.run(["git", "clone", "-q", str(bare), str(repo_b)], check=True)
    _git(repo_b, "config", "user.name", "host-b")
    _git(repo_b, "config", "user.email", "b@test")
    pool_b = repo_b / subdir if subdir else repo_b
    return bare, repo_a, pool_a, repo_b, pool_b


def _write_host_toml(
    path: Path,
    *,
    synced: Path,
    state: Path,
    runner_py: Path,
    repo_root: Path | None = None,
) -> None:
    lines = [
        '[host]\nid = "cli-host"\ntag = "b2"\n',
        "[paths]",
        f'synced = "{synced}"',
        f'state_dir = "{state}"\n',
        f'[runners.stub]\nfile = "{runner_py}"\nfunc = "run"\n',
        '[profiles.ext]\nrunner = "stub"\nmodel = "m"\n',
        '[profiles.cmp]\nrunner = "stub"\nmodel = "m"\n',
        '[extractor]\nprofile = "ext"\n',
        '[compactor]\nenabled = true\nprofile = "cmp"\n',
    ]
    if repo_root is not None:
        lines.append(f'[sources]\nrepo_root = "{repo_root}"\n')
    path.write_text("\n".join(lines), encoding="utf-8")


def test_269_divergent_redirects_merge_preserves_remote_prefix(tmp_path: Path) -> None:
    _, repo_a, pool_a, _, pool_b = _setup_hosts(tmp_path)
    state_a, state_b = tmp_path / "sa", tmp_path / "sb"

    target_id, _ = append_item(
        pool_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="k",
        summary="Live target",
        sources=("repo:t.md#L1#sha:111111111111",),
        body="Live target body.",
    )
    base_old = "s-03k9ma10001"
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=pool_a,
            state_dir=state_a,
            ops=(
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects(
                        [RedirectEntry(base_old, (target_id,), "2026-12-01")]
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=True,
        )
    )
    _git(repo_a, "push", "-q")
    assert sync_synced_pool(pool_b, state_dir=state_b).status == "fast_forwarded"

    # Host A appends rem_old and pushes; Host B independently appends loc_old
    rem_old = "s-03k9ma10002"
    loc_old = "s-03k9mb20003"
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=pool_a,
            state_dir=state_a,
            ops=(
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects(
                        [
                            RedirectEntry(base_old, (target_id,), "2026-12-01"),
                            RedirectEntry(rem_old, (target_id,), "2026-12-02"),
                        ]
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=True,
        )
    )
    _git(repo_a, "push", "-q")

    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=pool_b,
            state_dir=state_b,
            ops=(
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects(
                        [
                            RedirectEntry(base_old, (target_id,), "2026-12-01"),
                            RedirectEntry(loc_old, (target_id,), "2026-12-03"),
                        ]
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=True,
        )
    )

    res_b = sync_synced_pool(pool_b, state_dir=state_b, auto_push=True)
    assert res_b.status == "merged" and res_b.pushed
    merged_lines = (
        (pool_b / "v3" / "redirects.tsv").read_text(encoding="utf-8").splitlines()
    )
    assert [ln.split("\t")[0] for ln in merged_lines] == [base_old, rem_old]

    # Remote host A MUST accept the merged commit cleanly (remote prefix unchanged)
    res_a = sync_synced_pool(pool_a, state_dir=state_a)
    assert res_a.status == "fast_forwarded"
    assert (pool_a / "v3" / "redirects.tsv").read_text(
        encoding="utf-8"
    ).splitlines() == merged_lines


def test_275_remote_history_redirect_then_delete_target_accepted(
    tmp_path: Path,
) -> None:
    _, repo_a, pool_a, _, pool_b = _setup_hosts(tmp_path)
    state_a, state_b = tmp_path / "sa", tmp_path / "sb"

    old_id, _ = append_item(
        pool_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="old",
        summary="Old item",
        sources=("repo:old.md#L1#sha:aaaaaaaaaaaa",),
        body="Old body.",
    )
    target_id, _ = append_item(
        pool_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="tgt",
        summary="Target item",
        sources=("repo:tgt.md#L1#sha:bbbbbbbbbbbb",),
        body="Target body.",
    )
    _git(repo_a, "push", "-q")
    assert sync_synced_pool(pool_b, state_dir=state_b).status == "fast_forwarded"

    # Commit 1: redirect old_id -> target_id while target_id is live
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=pool_a,
            state_dir=state_a,
            ops=(
                FileOp(rel_path=f"v3/items/{old_id}.md", content=None),
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects(
                        [RedirectEntry(old_id, (target_id,), "2026-12-10")]
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=True,
        )
    )
    # Commit 2: later retire/delete target_id
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=pool_a,
            state_dir=state_a,
            ops=(FileOp(rel_path=f"v3/items/{target_id}.md", content=None),),
            auto_commit=True,
        )
    )
    _git(repo_a, "push", "-q")

    res_b = sync_synced_pool(pool_b, state_dir=state_b)
    assert res_b.status == "fast_forwarded"
    assert old_id in load_routing(pool_b, None, state_dir=state_b).redirects
    assert not (pool_b / "v3" / "items" / f"{target_id}.md").exists()
    assert lint_store(pool_b, None, state_dir=state_b).ok


def test_272_cli_source_show_reads_configured_repo_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "guide.md").write_text("Configured repo root line\n", encoding="utf-8")
    src = mint_repo_source("guide.md", 1, 1, "Configured repo root line")

    item_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="b2",
        keywords="repo",
        summary="Repo citation",
        sources=(src,),
        body="Verified from host.toml repo_root.",
        auto_commit=False,
    )
    runner_py = tmp_path / "stub.py"
    runner_py.write_text("def run(req):\n    raise RuntimeError\n", encoding="utf-8")
    host_toml = tmp_path / "host.toml"
    _write_host_toml(
        host_toml, synced=synced, state=state, runner_py=runner_py, repo_root=repo_dir
    )

    rc = cli_main(["source", "show", item_id, "--host", str(host_toml), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["sources"][0]["verified"] is True
    assert "Configured repo root line" in out["sources"][0]["excerpt"]

    # Explicit --repo-root still overrides host.toml
    alt_repo = tmp_path / "alt_repo"
    alt_repo.mkdir()
    rc_alt = cli_main(
        [
            "source",
            "show",
            item_id,
            "--host",
            str(host_toml),
            "--repo-root",
            str(alt_repo),
            "--json",
        ]
    )
    assert rc_alt == 1
    out_alt = json.loads(capsys.readouterr().out)
    assert out_alt["ok"] is False


def test_review_fixes_git_push_guards_and_fetch_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nested pool inside a larger repo is never committed or pushed (B2.4 / I09)
    _, _, _, nested_repo, nested_pool = _setup_hosts(tmp_path / "nested", subdir="mem")
    nested_init = _git(nested_repo, "rev-parse", "HEAD")
    res_nested = commit_v3_snapshot(
        nested_pool, Pool.SYNCED, state_dir=tmp_path / "sn", auto_push=True
    )
    assert res_nested.committed is False and res_nested.pushed is False
    assert (
        sync_synced_pool(nested_pool, state_dir=tmp_path / "sn", auto_push=True).status
        == "no_repo"
    )
    assert _git(nested_repo, "rev-parse", "HEAD") == nested_init

    bare, _, _, repo_b, pool_b = _setup_hosts(tmp_path)
    state_b = tmp_path / "sb"
    init_sha = _git(bare, "rev-parse", "HEAD")
    branch = _git(repo_b, "rev-parse", "--abbrev-ref", "HEAD")

    # Central workflow branch tracking a differently named upstream skips auto-push
    _git(repo_b, "checkout", "-q", "-b", "topic-local", f"origin/{branch}")
    append_item(
        pool_b,
        Pool.SYNCED,
        state_dir=state_b,
        host_tag="b2",
        keywords="k",
        summary="Mismatched tracking branch",
        sources=("repo:m.md#L1#sha:111111111111",),
        body="Must not push topic-local onto origin/main.",
    )
    res_mis = commit_v3_snapshot(pool_b, Pool.SYNCED, state_dir=state_b, auto_push=True)
    assert res_mis.pushed is False
    assert any("mismatched upstream" in w for w in res_mis.warnings)
    assert _git(bare, "rev-parse", "HEAD") == init_sha

    # C2.2: Triangular pushRemote / pushDefault is not guessed; mismatched upstream stays blocked
    fork = tmp_path / "fork.git"
    subprocess.run(["git", "init", "--bare", "-q", str(fork)], check=True)
    _git(repo_b, "remote", "add", "fork", str(fork))
    _git(repo_b, "push", "-q", "fork", f"{init_sha}:refs/heads/topic-local")
    _git(repo_b, "config", "branch.topic-local.pushRemote", "fork")
    res_tri = commit_v3_snapshot(pool_b, Pool.SYNCED, state_dir=state_b, auto_push=True)
    assert res_tri.pushed is False
    assert _git(bare, "rev-parse", "HEAD") == init_sha

    # No configured push remote + push.default=matching never pushes other branches
    _git(repo_b, "checkout", "-q", "-b", "untracked-local", init_sha)
    _git(repo_b, "config", "push.default", "matching")
    res_untr = commit_v3_snapshot(
        pool_b, Pool.SYNCED, state_dir=tmp_path / "sb2", auto_push=True
    )
    assert res_untr.pushed is False
    assert _git(bare, "rev-parse", "HEAD") == init_sha

    # Timed-out git fetch returns fetch_failed instead of raising TimeoutExpired
    _git(repo_b, "checkout", "-q", branch)
    real_run_git = __import__(
        "agentkit.memory._git_commit", fromlist=["_run_git"]
    )._run_git

    def _timeout_on_fetch(
        repo: str, args: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        if args and args[0] == "fetch":
            raise subprocess.TimeoutExpired(cmd=["git", "fetch"], timeout=30.0)
        return real_run_git(repo, args, env)

    monkeypatch.setattr("agentkit.memory._git_commit._run_git", _timeout_on_fetch)
    res_to = sync_synced_pool(pool_b, state_dir=state_b)
    assert res_to.status == "fetch_failed"
    assert "timed out" in res_to.error_message.lower()


@pytest.mark.parametrize(
    ("step", "ignored"),
    [("commit", True), ("add", False), ("merge", False), ("merge", True)],
)
def test_a_sync_stopped_during_a_merge_is_finished_by_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, ignored: bool
) -> None:
    _, repo_a, _, repo_b, _ = _setup_hosts(tmp_path)
    state_a, state_b = tmp_path / "state_a", tmp_path / "state_b"
    _git(repo_b, "remote", "rename", "origin", "team/pool")
    if ignored:  # The pool also keeps a new card that git ignores.
        (repo_b / ".git" / "info" / "exclude").write_text("v3/items/*\n", "utf-8")
    shared_id, _ = append_item(
        repo_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="shared",
        summary="Base",
        sources=("repo:s.md#L1#sha:0123456789ab",),
        body="Base body.",
        auto_commit=True,
        auto_push=True,
    )
    assert sync_synced_pool(repo_b, state_dir=state_b).status == "fast_forwarded"
    shared = f"v3/items/{shared_id}.md"
    for repo, body in ((repo_a, "Remote body."), (repo_b, "Local body.")):
        text = (repo / shared).read_text("utf-8")
        (repo / shared).write_text(text.replace("Base body.", body), "utf-8")
        _git(repo, "commit", "-qam", "edit")
    _git(repo_a, "push", "-q")

    run_git = _sync_git._git

    def _stop(repo: str, args: list[str], *rest: Any, **options: Any) -> str:
        if args[0] == step and (step == "commit" or repo == str(repo_b)):
            raise KeyboardInterrupt
        return run_git(repo, args, *rest, **options)

    with monkeypatch.context() as patch:
        patch.setattr(_sync_git, "_git", _stop)
        with pytest.raises(KeyboardInterrupt):
            sync_synced_pool(repo_b, state_dir=state_b)

    if (step, ignored) == ("merge", True):  # The new card is on disk, not in git.
        res = sync_synced_pool(repo_b, state_dir=state_b)
        assert res.status == "error" and "git ignores cards" in res.error_message
        (repo_b / ".git" / "info" / "exclude").write_text("", "utf-8")
    res = sync_synced_pool(repo_b, state_dir=state_b)
    assert res.status == "merged", res.error_message
    bodies = {p.read_text("utf-8") for p in (repo_b / "v3" / "items").glob("*.md")}
    assert len(bodies) == 2 and "Remote body." in (repo_b / shared).read_text("utf-8")
    assert any("Local body." in body for body in bodies)
    assert not _git(repo_b, "status", "--porcelain")
    assert len(_git(repo_b, "ls-files", "v3/items").splitlines()) == 2
    assert len(json.loads((repo_b / "v3" / "conflicts.json").read_text("utf-8"))) == 1


def test_a_merge_keeps_ignored_cards_and_files_it_does_not_know(tmp_path: Path) -> None:
    _, repo_a, _, repo_b, _ = _setup_hosts(tmp_path)
    states = {repo_a: tmp_path / "state_a", repo_b: tmp_path / "state_b"}
    lines = [f"line {n}\n" for n in range(9)]
    (repo_a / "v3" / "notes.txt").write_text("".join(lines), "utf-8")
    _git(repo_a, "add", "v3/notes.txt")
    _git(repo_a, "commit", "-qm", "notes")
    _git(repo_a, "push", "-q")
    _git(repo_b, "pull", "-q")
    for repo, line in ((repo_a, 0), (repo_b, 8)):
        edited = lines[:line] + [f"{repo.name}\n"] + lines[line + 1 :]
        (repo / "v3" / "notes.txt").write_text("".join(edited), "utf-8")
        _git(repo, "commit", "-qam", "edit")
    ids = [
        append_item(
            repo,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1" if repo == repo_a else "b1",
            keywords="card",
            summary=repo.name,
            sources=("repo:s.md#L1#sha:0123456789ab",),
            body="Body.",
            auto_commit=True,
            auto_push=repo == repo_a,
        )[0]
        for repo, state in states.items()
    ]
    (repo_b / ".git" / "info" / "exclude").write_text("v3/items/*\n", "utf-8")

    res = sync_synced_pool(repo_b, state_dir=states[repo_b])
    assert res.status == "merged", res.error_message
    kept = {"v3/notes.txt", *(f"v3/items/{item_id}.md" for item_id in ids)}
    assert kept <= set(_git(repo_b, "ls-files").splitlines())
    assert all((repo_b / rel).is_file() for rel in kept)
    notes = (repo_b / "v3" / "notes.txt").read_text("utf-8")
    assert "repo_a\n" in notes and "repo_b\n" in notes

    for repo in (repo_a, repo_b):  # A name that only starts like a pool file.
        (repo / "v3" / "store.toml.bak").write_text(repo.name, "utf-8")
        _git(repo, "add", "v3/store.toml.bak")
        _git(repo, "commit", "-qm", "backup")
    _git(repo_a, "push", "-q")
    res = sync_synced_pool(repo_b, state_dir=states[repo_b])
    assert "outside the pool files: v3/store.toml.bak" in res.error_message
