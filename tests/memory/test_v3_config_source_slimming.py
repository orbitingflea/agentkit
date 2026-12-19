"""Regression tests for _config and _source."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.memory import (
    ConfigError,
    ValidationError,
    load_host_config,
    mint_repo_source,
    parse_source_ref,
)


def test_load_host_config_rejects_trailing_newline_table_keys(tmp_path: Path) -> None:
    base = (
        '[host]\nid = "h1"\ntag = "a1"\n'
        '[profiles.ext]\nrunner = "claude"\nmodel = "haiku"\n'
        '[extractor]\nprofile = "ext"\n'
    )

    bad_profile = tmp_path / "bad_profile.toml"
    bad_profile.write_text(
        base + '[profiles."bad\\n"]\nrunner = "claude"\nmodel = "haiku"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="invalid profile name"):
        load_host_config(bad_profile)

    bad_runner = tmp_path / "bad_runner.toml"
    bad_runner.write_text(
        base + '[runners."bad\\n"]\nfile = "r.py"\nfunc = "run"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="invalid runner name"):
        load_host_config(bad_runner)


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "/etc/passwd",
        "~alice/secret.md",
        "~/secret.md",
        "docs/space name.md",
        "docs/tab\tname.md",
        "docs/with#hash.md",
        "../escape.md",
        "a/../escape.md",
    ],
)
def test_mint_repo_source_rejects_invalid_paths(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        mint_repo_source(bad_path, 1, 1, "verified excerpt")


@pytest.mark.parametrize(
    "bad_ref",
    [
        "repo:/etc/passwd#L1#sha:0123456789ab",
        "repo:#L1#sha:0123456789ab",
        "repo:~alice/secret#L1#sha:0123456789ab",
        "repo:../escape.txt#L1#sha:0123456789ab",
        "repo:a b.txt#L1#sha:0123456789ab",
        "file:///etc/passwd#L1#sha:0123456789ab",
        "file:nothex#L1#sha:0123456789ab",
        "session:bad#L1#sha:0123456789ab",
        "session:a b@01234567#L1#sha:0123456789ab",
        "http:not-a-url#sha:0123456789ab",
        "ftp://example.com/file#sha:0123456789ab",
    ],
)
def test_parse_source_ref_rejects_malformed_repo_and_scheme_locators(
    bad_ref: str,
) -> None:
    with pytest.raises(ValidationError):
        parse_source_ref(bad_ref)


def test_parse_source_ref_accepts_valid_repo_and_anchored_locators() -> None:
    r1 = parse_source_ref("repo:docs/guide.md#L1-L2#sha:0123456789ab")
    assert r1.kind == "repo" and r1.target == "docs/guide.md"
    r2 = parse_source_ref("docs/guide.md#L3#sha:0123456789ab")
    assert r2.kind == "repo" and r2.target == "docs/guide.md"
    u = parse_source_ref("https://example.com/doc#sha:0123456789ab")
    assert u.kind == "url"
    i = parse_source_ref("org/repo#42#sha:0123456789ab")
    assert i.kind == "issue"
