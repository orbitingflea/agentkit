"""Behavioral tests for base-commit REVIEW.md collection and include expansion."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from run_reader import read_run

from agentkit.agent import SecretScrubber
from agentkit.review import GitTarget, InputError, SeatRequest, SeatResult
from agentkit.review import _git as review_git
from agentkit.review._config import REVIEW_MD_CAP_BYTES, collect_review_md
from agentkit.review._git import BlobTooLargeError, read_blobs
from agentkit.review._store import RunRecord, save_run
from agentkit.review._workflow.run import execute_review


def test_review_md_reads_from_base_and_expands_includes_skipping_tests(
    git_repo: Any,
) -> None:
    base_sha = git_repo.commit(
        "base",
        files={
            "shared.md": "INCLUDED GUIDANCE\n",
            "big.md": "b" * 25_000,
            "REVIEW.md": (
                "Root line.\n@shared.md\n@.\n@pkg/\n@big.md\n"
                "```\n@not_included\n```\n"
            ),
            "pkg/REVIEW.md": "Pkg guide.\n",
            "tests/REVIEW.md": "SKIP ME\n",
        },
    )

    got = collect_review_md(git_repo.path / "pkg", base_sha, ["pkg/a.py", "tests/t.py"])
    assert got is not None
    assert "Root line." in got
    assert "INCLUDED GUIDANCE" in got
    assert "@." in got
    assert "@pkg/" in got
    assert "@big.md" in got
    assert "@not_included" in got
    assert "Pkg guide." in got
    assert "SKIP ME" not in got

    with pytest.raises(InputError):
        collect_review_md(git_repo.path, "0" * 40, ["pkg/a.py"])


def test_oversized_review_md_is_omitted_not_fatal(git_repo: Any) -> None:
    sha = git_repo.commit("base", files={"REVIEW.md": "x" * 25_000})

    got = collect_review_md(git_repo.path, sha, ["a.py"])
    assert got is not None
    assert "omitted" in got and '"REVIEW.md"' not in got

    sha2 = git_repo.commit(
        "near cap root with small pkg",
        files={"REVIEW.md": "y" * 20_450, "pkg/REVIEW.md": "SMALL_PKG_GUIDE\n"},
    )
    got2 = collect_review_md(git_repo.path, sha2, ["pkg/a.py"])
    assert got2 is not None
    assert "SMALL_PKG_GUIDE" in got2 and "omitted" in got2


def test_review_md_omission_note_stays_within_cap(git_repo: Any) -> None:
    sha = git_repo.commit(
        "base",
        files={
            "REVIEW.md": "x" * (REVIEW_MD_CAP_BYTES - 130),
            "pkg/REVIEW.md": "PKG_GUIDE\n",
        },
    )

    got = collect_review_md(git_repo.path, sha, ["pkg/a.py"])
    assert got is not None and "omitted" in got
    assert len(got.encode("utf-8")) <= REVIEW_MD_CAP_BYTES

    root_only = collect_review_md(git_repo.path, sha, ["a.py"])
    assert root_only is not None
    assert "omitted" not in root_only


def test_review_md_non_utf8_folder_header_is_escaped(git_repo: Any) -> None:
    folder = os.fsencode(git_repo.path) + b"/d\xff"
    os.mkdir(folder)
    (Path(os.fsdecode(folder)) / "REVIEW.md").write_text(
        "DIR_GUIDE\n", encoding="utf-8"
    )
    sha = git_repo.commit("base")

    got = collect_review_md(git_repo.path, sha, [os.fsdecode(b"d\xff/a.py")])
    assert got is not None
    assert "DIR_GUIDE" in got
    assert '"d\\udcff/"' in got


def test_read_blobs_filters_deduplicates_handles_special_paths_and_chunks(
    git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_repo.write("sub/deep/a.py", "x = 1\n")
    git_repo.write("dup1.md", "SAME\n")
    git_repo.write("dup2.md", "SAME\n")
    git_repo.write("exec.md", "EXEC\n")
    (git_repo.path / "exec.md").chmod(0o755)
    git_repo.write("empty.md", b"")
    git_repo.write("bin.dat", b"a\x00b\r\nc\n")
    git_repo.write("huge.bin", b"z" * 1024)
    git_repo.write("dir/REVIEW.md/REVIEW.md", "NESTED\n")
    git_repo.write("dir/REVIEW.md/extra.txt", "EXTRA\n")
    git_repo.write("star*dir/a.md", "STAR\n")
    git_repo.write("colon:dir/a.md", "COLON\n")
    git_repo.write("space dir/a.md", "SPACE\n")
    git_repo.write("tab\tdir/a.md", "TAB\n")
    git_repo.write("nl\ndir/a.md", "NL\n")
    (git_repo.path / "link.md").symlink_to("dup1.md")
    non_utf8 = os.fsencode(git_repo.path) + b"/d\xfe"
    os.mkdir(non_utf8)
    (Path(os.fsdecode(non_utf8)) / "a.md").write_bytes(b"NONUTF8\n")
    sha = git_repo.commit("init")

    nested = git_repo.path / "sub" / "deep"
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    monkeypatch.setenv("GIT_ICASE_PATHSPECS", "1")

    calls: list[tuple[str, bytes | None]] = []
    real_run_git = review_git.run_git

    def spy_run_git(where: Path, *args: str, **kwargs: Any) -> Any:
        calls.append((args[0], kwargs.get("stdin")))
        return real_run_git(where, *args, **kwargs)

    monkeypatch.setattr(review_git, "run_git", spy_run_git)
    monkeypatch.setattr(review_git, "_LS_TREE_ARG_BUDGET", 60)

    non_utf8_rel = os.fsdecode(b"d\xfe/a.md")
    expected_blobs = {
        "dup1.md": b"SAME\n",
        "./dup1.md": b"SAME\n",
        "dup2.md": b"SAME\n",
        "exec.md": b"EXEC\n",
        "empty.md": b"",
        "bin.dat": b"a\x00b\r\nc\n",
        "dir/REVIEW.md/REVIEW.md": b"NESTED\n",
        "star*dir/a.md": b"STAR\n",
        "colon:dir/a.md": b"COLON\n",
        "space dir/a.md": b"SPACE\n",
        "tab\tdir/a.md": b"TAB\n",
        "nl\ndir/a.md": b"NL\n",
        non_utf8_rel: b"NONUTF8\n",
    }
    ignored = (
        "dir/REVIEW.md",
        "link.md",
        "missing.md",
        "",
        ".",
        "dir/",
        "dir/.",
        "../escape",
        "/abs",
        "bad\x00path",
    )
    got = read_blobs(nested, sha, [*expected_blobs, "huge.bin", *ignored], 100)

    assert isinstance(got["huge.bin"], BlobTooLargeError)
    assert {k: v for k, v in got.items() if k != "huge.bin"} == expected_blobs
    assert "dir/REVIEW.md/extra.txt" not in got

    ls_tree_calls = [c for c in calls if c[0] == "ls-tree"]
    cat_calls = [c for c in calls if c[0] == "cat-file"]
    assert len(ls_tree_calls) > 1
    assert len(cat_calls) == 1
    assert cat_calls[0][1] is not None
    assert len(cat_calls[0][1].splitlines()) == 11

    zero_cap = read_blobs(nested, sha, ["empty.md", "dup1.md"], 0)
    assert zero_cap["empty.md"] == b""
    assert isinstance(zero_cap["dup1.md"], BlobTooLargeError)

    calls.clear()
    assert read_blobs(nested, sha, ["", ".", "../x", "dir/"], 100) == {}
    assert calls == []

    with pytest.raises(InputError):
        read_blobs(nested, "0" * 40, ["dup1.md"], 100)


def test_read_blobs_sha256_repo(tmp_path: Path, git_repo: Any) -> None:
    r256 = type(git_repo)(tmp_path / "sha256_repo")
    r256.path.mkdir()
    r256.git("init", "-q", "--object-format=sha256", "-b", "main")
    r256.git("config", "user.name", "T")
    r256.git("config", "user.email", "t@example.invalid")
    r256.write("REVIEW.md", "SHA256_ROOT\n")
    (r256.path / "sym.md").symlink_to("REVIEW.md")
    sha = r256.commit("init")

    got = read_blobs(r256.path, sha, ["REVIEW.md", "sym.md", "missing.md"], 1024)
    assert got == {"REVIEW.md": b"SHA256_ROOT\n"}


def test_collect_review_md_batches_wide_diff_and_includes(
    git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    files: dict[str, str] = {
        "shared.md": "\ufeffSHARED_RULE\n",
        "empty.md": "   \n",
        "big.md": "b" * 25_000,
        "REVIEW.md": (
            "\ufeffRoot.\n@shared.md\n@sym_inc.md\n@big.md\n@../bad\n"
            "~~~\n@shared.md\n~~~\n"
        ),
        "pkg_00/REVIEW.md": "PKG_00\n@shared.md\n",
        "pkg_01/REVIEW.md": "@empty.md\n",
        "pkg_02/sub/REVIEW.md": "PKG_02_SUB\n",
        "pkg_03/REVIEW.md/REVIEW.md": "NESTED_DIR_NAME\n",
        "tests/REVIEW.md": "SKIP_TESTS\n",
    }
    changed: list[str] = ["tests/t.py", "pkg_02/sub/f.py", "pkg_03/REVIEW.md/x.py"]
    for i in range(40):
        changed.append(f"pkg_{i:02d}/mod.py")
        files[f"pkg_{i:02d}/mod.py"] = "x = 1\n"
    for rel, content in files.items():
        git_repo.write(rel, content)
    (git_repo.path / "sym_inc.md").symlink_to("shared.md")
    (git_repo.path / "pkg_04" / "REVIEW.md").symlink_to("../REVIEW.md")
    sha = git_repo.commit("wide")

    calls: list[str] = []
    real_run_git = review_git.run_git

    def spy_run_git(where: Path, *args: str, **kwargs: Any) -> Any:
        calls.append(args[0])
        return real_run_git(where, *args, **kwargs)

    monkeypatch.setattr(review_git, "run_git", spy_run_git)

    got = collect_review_md(git_repo.path, sha, changed)
    assert got is not None
    assert "Root." in got
    assert got.count("SHARED_RULE") == 2
    assert "~~~\n@shared.md\n~~~" in got
    assert "@sym_inc.md" in got
    assert "@big.md" in got
    assert "@../bad" in got
    assert "PKG_00" in got
    assert "pkg_01/REVIEW.md" not in got
    assert "PKG_02_SUB" in got
    assert "NESTED_DIR_NAME" in got
    assert "pkg_04/REVIEW.md" not in got
    assert "SKIP_TESTS" not in got
    assert got.index("Root.") < got.index("PKG_00") < got.index("PKG_02_SUB")
    assert len(calls) == 4
    assert calls.count("ls-tree") == 2
    assert calls.count("cat-file") == 2

    empty_repo = type(git_repo).init(git_repo.path.parent / "empty_review_md")
    empty_files = {f"d_{i:02d}/a.py": "x = 1\n" for i in range(30)}
    empty_sha = empty_repo.commit("no review md", files=empty_files)
    calls.clear()
    assert collect_review_md(empty_repo.path, empty_sha, list(empty_files)) is None
    assert calls == ["ls-tree"]


def test_execute_review_reuse_cached_ok_invalidates_on_review_md_changes(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    c_none = git_repo.commit("none", files={"app.py": "x = 1\n"})
    c0 = git_repo.commit(
        "rmd-v1",
        files={"REVIEW.md": "RULE_V1\n@shared.md\n", "shared.md": "INC_V1\n"},
    )
    c1 = git_repo.commit(
        "rmd-v2",
        files={"REVIEW.md": "RULE_V2_CRITICAL\n@shared.md\n"},
    )
    c2 = git_repo.commit("inc-v2", files={"shared.md": "INC_V2\n"})
    c3 = git_repo.commit("unrelated", files={"other.txt": "noop\n"})
    c_big = git_repo.commit("oversized", files={"REVIEW.md": "x" * 25_000})
    head = git_repo.commit("feat", files={"app.py": "x = 2\n"})

    runs_db = tmp_path / "runs.sqlite"
    host = host_config_writer(
        "review.toml",
        runs_database=runs_db,
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
        extra_toml="[code_review]\n",
    )
    prompts: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        prompts.append(req.prompt)
        return SeatResult(reply='{"issues": []}')

    def _run(cfg_ref: str) -> Any:
        return execute_review(
            GitTarget(repo=git_repo.path, base=c_big, head=head, config_ref=cfg_ref),
            host_config=host,
            attachments={},
            runner_override={"fake": _runner},
            reuse_cached_ok=True,
        )

    r_none = _run(c_none)
    assert len(prompts) == 1 and "RULE_V1" not in prompts[-1]
    saved_none = read_run(runs_db, r_none.run_id)
    assert saved_none is not None
    assert "<review_md>" in {d.path for d in saved_none.config_files}

    legacy_cfg = tuple(d for d in saved_none.config_files if d.path != "<review_md>")
    save_run(
        runs_db,
        RunRecord(
            run_id="legacy-run",
            written=saved_none.written,
            command=saved_none.command,
            workflow=saved_none.workflow,
            loader=saved_none.loader,
            input_id=saved_none.input_id,
            base_commit=saved_none.base_commit,
            diff_base=saved_none.diff_base,
            head_commit=saved_none.head_commit,
            commits=saved_none.commits,
            changed_paths=saved_none.changed_paths,
            diff_bytes=saved_none.diff_bytes,
            attachments=saved_none.attachments,
            config_files=legacy_cfg,
            call_ids=(),
            outcome=saved_none.outcome,
        ),
        SecretScrubber(()),
    )

    r0 = _run(c0)
    assert r0.run_id != r_none.run_id and len(prompts) == 2
    assert "RULE_V1" in prompts[-1] and "INC_V1" in prompts[-1]

    r1 = _run(c1)
    assert r1.run_id != r0.run_id and len(prompts) == 3
    assert "RULE_V2_CRITICAL" in prompts[-1] and "INC_V1" in prompts[-1]

    r2 = _run(c2)
    assert r2.run_id != r1.run_id and len(prompts) == 4
    assert "RULE_V2_CRITICAL" in prompts[-1] and "INC_V2" in prompts[-1]

    r3 = _run(c3)
    assert r3.run_id == r2.run_id and len(prompts) == 4

    r_big = _run(c_big)
    assert r_big.run_id not in {r_none.run_id, r2.run_id} and len(prompts) == 5
    assert "omitted" in prompts[-1]

    r_none_cached = _run(c_none)
    assert r_none_cached.run_id == r_none.run_id and len(prompts) == 5
