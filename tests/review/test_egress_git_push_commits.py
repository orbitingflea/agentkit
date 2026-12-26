"""Regression tests for diff-tree binary handling in git-push-gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from egress_support import (
    GATE_ALL_REMOTES,
    check_push,
    commit,
    git,
    init_pair,
    leak_runner,
)

from agentkit.review._egress import git_push_commits


def test_diff_tree_args_omit_binary() -> None:
    assert "--binary" not in git_push_commits._DIFF_TREE_ARGS


def test_push_gate_blocks_secret_above_repo_big_file_threshold(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """Repo core.bigFileThreshold must not hide secrets in larger text files."""
    _bare, work = init_pair(tmp_path)
    commit(work, "base.txt", "base\n", "base")
    git(work, "push", "origin", "main")
    git(work, "config", "core.bigFileThreshold", "1k")

    # Exceed the repo's 1k threshold with benign padding before the secret.
    large_text = ("benign line of text\n" * 256) + "token=SECRET_LEAK\n"
    assert len(large_text.encode("utf-8")) > 4096
    commit(work, "large.txt", large_text, "add large text file")

    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )
    prompts: list[str] = []
    rc, err = check_push(host_toml, leak_runner(prompts), work, "origin", "main")
    assert rc == 1
    assert "SECRET_LEAK" in err
    assert len(prompts) == 1
    assert "+token=SECRET_LEAK" in prompts[0]
    assert "Binary files " not in prompts[0]


def test_push_gate_omits_base85_binary_payload_and_keeps_text_diff(
    tmp_path: Path, host_config_writer: Any
) -> None:
    """Binary blobs emit marker lines without base85 bodies while text diffs stay intact."""
    _bare, work = init_pair(tmp_path)
    commit(work, "base.txt", "base\n", "base")
    git(work, "push", "origin", "main")
    git(work, "config", "core.bigFileThreshold", "1k")

    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )

    # 1. Clean binary push passes and sends only the binary marker line.
    (work / "blob.bin").write_bytes(bytes(range(256)) * 64)
    git(work, "add", "blob.bin")
    git(work, "commit", "-m", "add binary asset")
    prompts: list[str] = []
    rc, err = check_push(host_toml, leak_runner(prompts), work, "origin", "main")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "Binary files /dev/null and b/blob.bin differ" in prompts[0]
    assert "GIT binary patch" not in prompts[0]
    git(work, "push", "origin", "main")

    # 2. Modified binary plus >1k text secret still blocks on the text diff.
    (work / "blob.bin").write_bytes(bytes(reversed(range(256))) * 64)
    (work / "notes.txt").write_text(
        ("padding line\n" * 200) + "SECRET_LEAK\n", encoding="utf-8"
    )
    git(work, "add", "blob.bin", "notes.txt")
    git(work, "commit", "-m", "update binary and notes")
    prompts.clear()
    rc, err = check_push(host_toml, leak_runner(prompts), work, "origin", "main")
    assert rc == 1
    assert "SECRET_LEAK" in err
    assert len(prompts) == 1
    assert "Binary files a/blob.bin and b/blob.bin differ" in prompts[0]
    assert "GIT binary patch" not in prompts[0]
    assert "+SECRET_LEAK" in prompts[0]


def test_push_scans_all_annotated_tags_even_on_a_published_commit(
    tmp_path: Path, host_config_writer: Any
) -> None:
    _, work = init_pair(tmp_path)
    commit(work, "app", "content", "base")
    git(work, "push", "origin", "main")
    git(work, "tag", "-a", "inner", "-m", "inner notes")
    git(work, "tag", "-a", "middle", "inner", "-m", "middle SECRET_LEAK")
    git(work, "tag", "-a", "outer", "middle", "-m", "outer notes")
    host = host_config_writer.privacy(extra_toml=GATE_ALL_REMOTES)
    prompts: list[str] = []
    rc, err = check_push(host, leak_runner(prompts), work, "origin", "outer")
    assert rc == 1 and "SECRET_LEAK" in err
    assert all(
        note in prompts[0]
        for note in ("inner notes", "middle SECRET_LEAK", "outer notes")
    )
