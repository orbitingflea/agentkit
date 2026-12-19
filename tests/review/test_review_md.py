"""Behavioral tests for base-commit REVIEW.md collection and include expansion."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import InputError
from agentkit.review._config import REVIEW_MD_CAP_BYTES, collect_review_md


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
