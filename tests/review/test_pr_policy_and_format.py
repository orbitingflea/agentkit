"""Tests for [pr_publish] policy, PR ref parsing, diff hunks, wording, and publication ledger."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import SecretScrubber
from agentkit.review import ConfigError, InputError
from agentkit.review._config import PrPublishConfig, load_host_config
from agentkit.review._pr import (
    PRIVACY_REDACTION_PROMPT,
    PrMetadata,
    PrRef,
    finding_fingerprint,
    format_inline_comment,
    format_issue_body,
    format_issue_title,
    format_pr_attachment,
    format_pr_comment,
    parse_diff_right_lines,
    parse_finding_location,
    parse_pr_ref,
    resolve_inline_target,
)
from agentkit.review._store import (
    SCHEMA_VERSION,
    PrPublication,
    read_pr_publication,
    save_pr_publication,
)


def test_pr_publish_config_loading_and_validation(host_config_writer: Any) -> None:
    default_host = load_host_config(host_config_writer("default.toml", retries=None))
    assert default_host.pr_publish == PrPublishConfig()

    configured = load_host_config(
        host_config_writer.sample(
            "configured.toml",
            retries=None,
            extra_toml=(
                "[pr_publish]\n"
                "auto_publish_owned = true\n"
                'owners = ["Alice", "Team-Org"]\n'
                'allow_repos = ["Partner/Repo", "OpenOrg/*"]\n'
                'deny_repos = ["Alice/Secret-Repo", "BlockedOrg/*"]\n'
                'redactor = "b"\n'
            ),
        )
    )
    cfg = configured.pr_publish
    assert cfg.auto_publish_owned is True
    assert cfg.owners == frozenset({"alice", "team-org"})
    assert cfg.allow_repos == frozenset({"partner/repo", "openorg/*"})
    assert cfg.deny_repos == frozenset({"alice/secret-repo", "blockedorg/*"})
    assert [s.name for s in cfg.redactors] == ["b"]

    for idx, (extra, match) in enumerate(
        (
            ("[pr_publish]\nunknown_key = 1\n", "unknown key"),
            ('[pr_publish]\nowners = ["bad/owner"]\n', "owners\\[0\\]"),
            ('[pr_publish]\nallow_repos = ["not-a-slug"]\n', "allow_repos\\[0\\]"),
            ('[pr_publish]\ndeny_repos = ["../bad"]\n', "deny_repos\\[0\\]"),
            (
                '[pr_publish]\nredactor = "a"\nredactors = ["b"]\n',
                "either redactor or redactors",
            ),
            ('[pr_publish]\nredactor = "missing"\n', "unknown profile"),
        )
    ):
        with pytest.raises(ConfigError, match=match):
            load_host_config(
                host_config_writer.sample(
                    f"bad_{idx}.toml", retries=None, extra_toml=extra
                )
            )


def test_ownership_policy_precedence_and_viewer_login() -> None:
    cfg = PrPublishConfig(
        auto_publish_owned=True,
        owners=frozenset(),
        allow_repos=frozenset({"partner/shared", "trusted-org/*"}),
        deny_repos=frozenset({"alice/private-fork", "trusted-org/no-bot"}),
    )
    # Denylist always wins over allowlist and owner rule.
    assert cfg.needs_viewer_login("alice/private-fork") is False
    assert cfg.check_repo("Alice/Private-Fork", viewer_login="alice") == (
        False,
        "repo_denied",
    )
    assert cfg.check_repo("trusted-org/no-bot", viewer_login="alice") == (
        False,
        "repo_denied",
    )
    # Allowlist wins over external default.
    assert cfg.needs_viewer_login("partner/shared") is False
    assert cfg.check_repo("partner/shared", viewer_login="alice") == (
        True,
        "repo_allowed",
    )
    assert cfg.check_repo("trusted-org/app", viewer_login="bob") == (
        True,
        "repo_allowed",
    )
    # Default owner rule uses viewer_login when owners is unset.
    assert cfg.needs_viewer_login("alice/tool") is True
    assert cfg.check_repo("alice/tool", viewer_login="Alice") == (True, "repo_owned")
    assert cfg.check_repo("stranger/tool", viewer_login="alice") == (
        False,
        "external_repo",
    )
    # Fail closed when viewer_login is unavailable.
    assert cfg.check_repo("alice/tool", viewer_login=None) == (False, "external_repo")

    # Explicit owners list avoids viewer_login lookup.
    explicit = PrPublishConfig(owners=frozenset({"alice"}))
    assert explicit.needs_viewer_login("alice/tool") is False
    assert explicit.check_repo("alice/tool", viewer_login="bob") == (True, "repo_owned")
    assert explicit.check_repo("bob/tool", viewer_login="bob") == (
        False,
        "external_repo",
    )

    # auto_publish_owned = False allows only explicit allowlist.
    disabled_owned = PrPublishConfig(
        auto_publish_owned=False,
        allow_repos=frozenset({"alice/opted-in"}),
    )
    assert disabled_owned.check_repo("alice/other", viewer_login="alice") == (
        False,
        "external_repo",
    )
    assert disabled_owned.check_repo("alice/opted-in", viewer_login="alice") == (
        True,
        "repo_allowed",
    )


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


def test_diff_hunk_parsing_and_inline_target_resolution() -> None:
    diff = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1,3 +1,4 @@\n"
        " def f():\n"
        "-    return 1\n"
        "+    x = 2\n"
        "+    return x\n"
        " \n"
        "@@ -20,2 +21,2 @@\n"
        " def g():\n"
        "-    return 0\n"
        "+    return 1\n"
        'diff --git "a/dir/my file.py" "b/dir/my file.py"\n'
        '--- "a/dir/my file.py"\n'
        '+++ "b/dir/my file.py"\n'
        "@@ -0,0 +1,2 @@\n"
        "+a = 1\n"
        "+b = 2\n"
        "diff --git a/deleted.py b/deleted.py\n"
        "--- a/deleted.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-old1\n"
        "-old2\n"
        "diff --git a/patch_like.txt b/patch_like.txt\n"
        "--- a/patch_like.txt\n"
        "+++ b/patch_like.txt\n"
        "@@ -1,2 +1,4 @@\n"
        " top\n"
        "+++ not_a_header\n"
        "+after_plus\n"
        " bottom\n"
    )
    hunks = parse_diff_right_lines(diff)
    assert hunks["src/app.py"] == (frozenset({1, 2, 3, 4}), frozenset({21, 22}))
    assert hunks["dir/my file.py"] == (frozenset({1, 2}),)
    assert hunks["patch_like.txt"] == (frozenset({1, 2, 3, 4}),)
    assert "deleted.py" not in hunks

    assert resolve_inline_target("src/app.py:2", hunks) == ("src/app.py", 2, None)
    assert resolve_inline_target("/code/src/app.py:2-3", hunks) == ("src/app.py", 3, 2)
    # Range spanning two separate hunks anchors on the end line in its hunk.
    assert resolve_inline_target("./src/app.py:2-22", hunks) == ("src/app.py", 22, None)
    # Line outside any hunk falls back to None.
    assert resolve_inline_target("src/app.py:12", hunks) is None
    # Deleted file and attachments fall back to None.
    assert resolve_inline_target("deleted.py:1", hunks) is None
    assert parse_finding_location("/attachments/pr.md:1") is None
    assert resolve_inline_target("dir/my file.py:2", hunks) == (
        "dir/my file.py",
        2,
        None,
    )


def test_clean_public_wording_and_fingerprint_stability() -> None:
    inline = format_inline_comment(
        "important", "Null dereference when payload is empty."
    )
    assert inline == "**Important:** Null dereference when payload is empty."

    fallback = format_pr_comment(
        "pre_existing", "/code/src/app.py:42", "Missing timeout on socket read."
    )
    assert (
        fallback
        == "**Pre-existing** (`src/app.py:42`): Missing timeout on socket read."
    )

    title = format_issue_title(
        "src/app.py:42", "Missing timeout on socket read. More detail here."
    )
    assert title == "app.py: Missing timeout on socket read"

    body = format_issue_body(
        "nit", "./src/app.py:42", "Use a context manager for the file handle.", 88
    )
    assert "**Severity:** Nit" in body
    assert "**Location:** `src/app.py:42`" in body
    assert "**Source PR:** #88" in body
    for forbidden in ("agentkit-review", "vote", "seat", "model", "dedupe"):
        assert forbidden not in inline.lower()
        assert forbidden not in fallback.lower()
        assert forbidden not in title.lower()
        assert forbidden not in body.lower()

    fp1 = finding_fingerprint("/code/src/app.py:10", "Null  dereference\nin foo.")
    fp2 = finding_fingerprint("./src/app.py:10", "null dereference in foo.")
    assert fp1 == fp2
    assert fp1 != finding_fingerprint("src/app.py:11", "null dereference in foo.")
    assert fp1 != finding_fingerprint("src/App.py:10", "null dereference in foo.")
    assert finding_fingerprint("a  b.py:1", "x") != finding_fingerprint("a b.py:1", "x")

    assert PRIVACY_REDACTION_PROMPT == (
        "This review finding for the attached repository and diff was blocked by "
        "the privacy policy (reason attached). Rewrite it to remove the private "
        "details while keeping the technical issue."
    )

    att = format_pr_attachment(
        PrMetadata(
            repo_slug="acme/app",
            number=5,
            url="https://github.com/acme/app/pull/5",
            title="Fix parser",
            body="Handles edge cases.",
            state="open",
            base_sha="111",
            head_sha="222",
            base_ref="main",
            head_ref="fix",
            author="alice",
        )
    )
    assert "# Pull Request #5: Fix parser" in att
    assert "Handles edge cases." in att


def test_pr_publication_ledger_migration_scrubbing_and_monotonicity(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "runs.sqlite"
    # Seed a legacy v2 database and verify automatic migration to SCHEMA_VERSION (3).
    with contextlib.closing(sqlite3.connect(str(db_path))) as con, con:
        con.execute("PRAGMA user_version=2")
    assert read_pr_publication(db_path, "acme/app", 1, "k1") is None

    secret = "tok_secret_value_123456"
    scrubber = SecretScrubber([secret])

    blocked = PrPublication(
        repo_slug="acme/app",
        pr_number=1,
        finding_key="k1",
        status="blocked_privacy",
        kind="review_comment",
        verdict="important",
        location="src/a.py:5",
        problem=f"Leaks {secret}",
        published_body=f"**Important:** Leaks {secret}",
        remote_id=None,
        remote_url=None,
        redacted=True,
        privacy_reason=f"contained {secret}",
        error="",
        run_id="run-1",
        head_sha="abc",
        created_at="2026-12-13T00:00:00Z",
        updated_at="2026-12-13T00:00:00Z",
    )
    saved_blocked = save_pr_publication(db_path, blocked, scrubber)
    assert saved_blocked.status == "blocked_privacy"
    assert secret not in saved_blocked.problem
    assert secret not in saved_blocked.published_body
    assert secret not in saved_blocked.privacy_reason

    with contextlib.closing(sqlite3.connect(str(db_path))) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    # Retry succeeds -> upgrades blocked_privacy to published.
    published = PrPublication(
        repo_slug="acme/app",
        pr_number=1,
        finding_key="k1",
        status="published",
        kind="review_comment",
        verdict="important",
        location="src/a.py:5",
        problem="Clean technical issue",
        published_body="**Important:** Clean technical issue",
        remote_id="99",
        remote_url="https://github.com/acme/app/pull/1#discussion_r99",
        redacted=True,
        privacy_reason="",
        error="",
        run_id="run-2",
        head_sha="abc",
        created_at="2026-12-13T00:01:00Z",
        updated_at="2026-12-13T00:01:00Z",
    )
    saved_pub = save_pr_publication(db_path, published, scrubber)
    assert saved_pub.status == "published"
    assert saved_pub.remote_url == "https://github.com/acme/app/pull/1#discussion_r99"

    # A later failed write MUST NOT downgrade an already-published row.
    failed = PrPublication(
        repo_slug="acme/app",
        pr_number=1,
        finding_key="k1",
        status="failed",
        kind="issue",
        verdict="important",
        location="src/a.py:5",
        problem="Clean technical issue",
        published_body="body",
        remote_id=None,
        remote_url=None,
        redacted=False,
        privacy_reason="",
        error="timeout",
        run_id="run-3",
        head_sha="def",
        created_at="2026-12-13T00:02:00Z",
        updated_at="2026-12-13T00:02:00Z",
    )
    kept = save_pr_publication(db_path, failed, scrubber)
    assert kept.status == "published"
    assert kept.remote_id == "99"
    assert read_pr_publication(db_path, "acme/app", 1, "k1") == kept
