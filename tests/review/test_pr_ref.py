"""Tests for parsing of GitHub pull request references."""

from __future__ import annotations

import pytest

from agentkit.review import InputError
from agentkit.review._pr.github import parse_pr_ref
from agentkit.review._pr.models import PrRef


def test_parse_pr_ref_variants_and_errors() -> None:
    assert parse_pr_ref("https://github.com/Acme/App/pull/42") == PrRef("acme/app", 42)
    assert parse_pr_ref("https://github.com/Acme/App/pull/42/files?w=1#diff") == PrRef(
        "acme/app", 42
    )
    assert parse_pr_ref("Acme/App#7") == PrRef("acme/app", 7)
    assert parse_pr_ref("#19", default_repo_slug="Acme/App") == PrRef("acme/app", 19)
    assert parse_pr_ref("19", default_repo_slug="Acme/App") == PrRef("acme/app", 19)

    for bad in (
        "",
        "bad\x00ref",
        "https://example.com/a/b/pull/1",
        "acme/app#0",
        "abc",
    ):
        with pytest.raises(InputError):
            parse_pr_ref(bad)
    with pytest.raises(InputError, match="requires a GitHub repository"):
        parse_pr_ref("#12")
