"""Regression tests for lint rules, extraction validation, and README."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
from collections.abc import Generator
from pathlib import Path

import pytest

import agentkit.memory._lint as lint_mod
from agentkit.agent import (
    FileSessionCursor,
    FileSessionTarget,
    SessionStreamBatch,
    SessionStreamEvent,
)
from agentkit.memory import (
    Pool,
    format_item,
    init_v3_pool,
    lint_store,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._extract_validate import _validate_single_draft
from agentkit.memory._journal import committed_tx_path
from agentkit.memory._lint import lint_virtual_pool, snapshot_pool_v3_files
from agentkit.memory._transcript_window import TranscriptWindow, build_next_window

S1 = "s-03k9ma10001"
L1 = "l-03k9ma10001"
SRC_OK = "session:sess-1@a1b2c3d4#L1#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _make_window(quote: str) -> TranscriptWindow:
    line = json.dumps({"role": "user", "content": quote})
    cur = FileSessionCursor(byte_offset=len(line) + 1)
    stream = SessionStreamBatch(
        target=FileSessionTarget("/tmp/session.jsonl"),
        events=(
            SessionStreamEvent(
                seq=1,
                text=quote,
                as_of="2026-12-13",
                cursor_after=cur,
            ),
        ),
        through_seq=0,
        unread_work_tokens=10,
        has_pending=False,
        end_cursor=cur,
        quiet_stamp=(),
        source_id="a1b2c3d4",
        source_lines={1: line},
    )
    win = build_next_window(
        stream,
        through_line=0,
        step_tokens=1000,
        overlap_tokens=0,
    )
    assert win is not None
    return win


def _virtual_pool_with_item(
    pool: Pool,
    item_id: str,
    *,
    keywords: str = "rule",
    summary: str = "Durable rule.",
    sources: list[str] | None = None,
    body: str = "Clean body.",
) -> dict[str, bytes]:
    item_text = format_item(
        item_id,
        keywords,
        summary,
        sources if sources is not None else [SRC_OK],
        body,
        as_of="2026-12-13",
        recorded_at=TS,
    )
    global_ch = (
        "---\n"
        "channel: global\n"
        "label: Global rules.\n"
        "scan: always\n"
        "checked: 2026-12-13\n"
        "---\n"
    )
    return {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{item_id}.md": item_text.encode("utf-8"),
        "v3/channels/global.md": global_ch.encode("utf-8"),
    }


@pytest.mark.parametrize(
    "bad_uri",
    [
        "FILE:///home/alice/a.md",
        "file://LOCALHOST/home/alice/a.md",
        "File://LocalHost/Users/alice/a.md",
        "FILE://localhost/Users/bob/notes.md",
    ],
)
def test_lint_blocks_case_insensitive_file_uri_home_paths(bad_uri: str) -> None:
    files_body = _virtual_pool_with_item(
        Pool.SYNCED, S1, body=f"Do not leak {bad_uri} here."
    )
    _, issues_body = lint_virtual_pool(Pool.SYNCED, files_body)
    assert any("machine-local home path" in i.message for i in issues_body)

    files_src = _virtual_pool_with_item(Pool.SYNCED, S1, sources=[f"legacy:{bad_uri}"])
    _, issues_src = lint_virtual_pool(Pool.SYNCED, files_src)
    assert any("machine-local home path" in i.message for i in issues_src)

    files_local = _virtual_pool_with_item(
        Pool.LOCAL, L1, body=f"Local note {bad_uri} is fine."
    )
    _, issues_local = lint_virtual_pool(Pool.LOCAL, files_local)
    assert issues_local == []

    files_https = _virtual_pool_with_item(
        Pool.SYNCED, S1, body="See https://example.com/home/alice/a.md for docs."
    )
    _, issues_https = lint_virtual_pool(Pool.SYNCED, files_https)
    assert issues_https == []


@pytest.mark.parametrize(
    "bad_link",
    [
        "[a](foo.md)",
        "[a](items/s-abc.md#x)",
        "[a](./s-abc.md)",
        "[a](../docs/spec.md#top)",
        "[a](/items/s-abc.md)",
        "[a](README.MD)",
        '[a](docs/guide.md "Guide")',
        "[a](guide.md?raw=1)",
        "[a](<guide.md>)",
        "[a](<./docs/guide.md#sec>)",
    ],
)
def test_lint_and_extract_validate_flag_bare_relative_md_links(bad_link: str) -> None:
    files = _virtual_pool_with_item(Pool.SYNCED, S1, body=f"See {bad_link} for info.")
    _, issues = lint_virtual_pool(Pool.SYNCED, files)
    assert any("relative Markdown prose link" in i.message for i in issues)

    quote = "Prefer bare v3 item IDs over relative Markdown links."
    draft = {
        "pool": "synced",
        "keywords": "links",
        "summary": "No relative md links.",
        "body": f"See {bad_link} for details.",
        "evidence": [{"line_start": 1, "line_end": 1, "quote": quote}],
    }
    valid, err = _validate_single_draft(
        draft,
        window=_make_window(quote),
        session="sess-1",
        available_pools=(Pool.SYNCED,),
        delivered_ids=frozenset(),
    )
    assert valid is None
    assert "H3" in err


@pytest.mark.parametrize(
    "allowed_link",
    [
        "[spec](https://github.com/org/repo/blob/main/README.md)",
        "[doc](http://example.com/guide.md#sec)",
        "[doc](HTTPS://example.com/guide.md)",
        "[proto](//example.com/guide.md)",
        "[frag](#section.md)",
        "[bak](foo.md.bak)",
        "[html](index.html#guide.md)",
        "[query](index.html?next=guide.md)",
        "[angle](<https://example.com/guide.md>)",
    ],
)
def test_lint_and_extract_validate_allow_external_or_non_relative_md_links(
    allowed_link: str,
) -> None:
    files = _virtual_pool_with_item(Pool.SYNCED, S1, body=f"See {allowed_link} now.")
    _, issues = lint_virtual_pool(Pool.SYNCED, files)
    assert issues == []

    quote = "External documentation URLs are allowed in item bodies."
    draft = {
        "pool": "synced",
        "keywords": "links",
        "summary": "Allow external docs.",
        "body": f"See {allowed_link} for details.",
        "evidence": [{"line_start": 1, "line_end": 1, "quote": quote}],
    }
    valid, err = _validate_single_draft(
        draft,
        window=_make_window(quote),
        session="sess-1",
        available_pools=(Pool.SYNCED,),
        delivered_ids=frozenset(),
    )
    assert valid is not None and err == ""


@pytest.mark.parametrize(
    ("bad_session", "expected_msg"),
    [
        ("/home/alice/sess-1", "machine-local home path"),
        ("/Users/alice/sess-1", "machine-local home path"),
        ("~/sess-1", "machine-local home path"),
        ("FILE:///home/alice/sess-1", "machine-local home path"),
        ("file://LOCALHOST/home/alice/sess-1", "machine-local home path"),
        ("C:\\Users\\alice\\sess-1", "Windows user profile path"),
        (f"run-{L1}", f"cannot reference local item(s): {L1}"),
    ],
)
def test_extract_validate_applies_h5_to_minted_synced_sources(
    bad_session: str, expected_msg: str
) -> None:
    quote = "Always verify H5 constraints on minted synced source locators."
    win = _make_window(quote)
    synced_draft = {
        "pool": "synced",
        "keywords": "hygiene, synced",
        "summary": "Enforce H5 on sources.",
        "body": "Keep synced pool free of host paths and local item IDs.",
        "evidence": [{"line_start": 1, "line_end": 1, "quote": quote}],
    }
    valid_synced, err_synced = _validate_single_draft(
        synced_draft,
        window=win,
        session=bad_session,
        available_pools=(Pool.SYNCED, Pool.LOCAL),
        delivered_ids=frozenset(),
    )
    assert valid_synced is None
    assert "H5" in err_synced
    assert expected_msg in err_synced

    local_draft = dict(synced_draft, pool="local")
    valid_local, err_local = _validate_single_draft(
        local_draft,
        window=win,
        session=bad_session,
        available_pools=(Pool.SYNCED, Pool.LOCAL),
        delivered_ids=frozenset(),
    )
    assert valid_local is not None and err_local == ""


def test_lint_store_reports_symlinked_conflicts_and_redirects_as_lint_issues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    outside = tmp_path / "outside.json"
    outside.write_text("[]\n", encoding="utf-8")

    conflicts = synced / "v3" / "conflicts.json"
    conflicts.unlink()
    conflicts.symlink_to(outside)

    redirects = synced / "v3" / "redirects.tsv"
    redirects.unlink()
    redirects.symlink_to(tmp_path / "dangling.tsv")

    report = lint_store(synced, None)
    assert not report.ok
    issue_map = {issue.file: issue.message for issue in report.issues}
    assert issue_map.get("synced/v3/conflicts.json") == "symlink forbidden"
    assert issue_map.get("synced/v3/redirects.tsv") == "symlink forbidden"

    rc = cli_main(["lint", "--synced", str(synced)])
    assert rc == 1
    err_out = capsys.readouterr().err
    assert "synced/v3/conflicts.json" in err_out
    assert "synced/v3/redirects.tsv" in err_out

    direct = tmp_path / "direct"
    init_v3_pool(direct, Pool.SYNCED)
    (direct / "v3" / "store.toml").unlink()
    (direct / "v3" / "store.toml").symlink_to(outside)
    (direct / "v3" / "items").rmdir()
    (direct / "v3" / "items").symlink_to(tmp_path)
    (direct / "v3" / "channels" / "global.md").unlink()
    (direct / "v3" / "channels").rmdir()
    (direct / "v3" / "channels").symlink_to(tmp_path / "missing-channels")

    _, fs_issues = snapshot_pool_v3_files(direct, Pool.SYNCED)
    fs_map = {issue.file: issue.message for issue in fs_issues}
    assert fs_map.get("synced/v3/store.toml") == "symlink forbidden"
    assert fs_map.get("synced/v3/items") == "symlink forbidden"
    assert fs_map.get("synced/v3/channels") == "symlink forbidden"


def test_lint_store_verifies_store_inside_read_lock_after_journal_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    store_toml = synced / "v3" / "store.toml"
    store_bytes = store_toml.read_bytes()
    store_toml.unlink()

    cpath = committed_tx_path(state, Pool.SYNCED)
    journal_payload = {
        "pool": "synced",
        "pool_root": os.path.realpath(synced),
        "ops": [
            {
                "rel_path": "v3/store.toml",
                "old_sha256": None,
                "new_sha256": hashlib.sha256(store_bytes).hexdigest(),
                "content_b64": base64.b64encode(store_bytes).decode("ascii"),
            }
        ],
        "commit_message": "recover store.toml",
        "created_at": TS,
    }
    cpath.write_text(json.dumps(journal_payload), encoding="utf-8")

    report = lint_store(synced, None, state_dir=state)
    assert report.ok
    assert store_toml.is_file()
    assert not cpath.exists()

    lock_depth = 0
    observed_depths: list[int] = []
    real_lock = lint_mod.read_locked_pools
    real_verify = lint_mod.verify_v3_store

    @contextlib.contextmanager
    def _tracked_lock(
        state_dir: Path, *, synced: bool = False, local: bool = False
    ) -> Generator[None]:
        nonlocal lock_depth
        with real_lock(state_dir, synced=synced, local=local):
            lock_depth += 1
            try:
                yield
            finally:
                lock_depth -= 1

    def _tracked_verify(pool_root: Path, pool: Pool) -> None:
        observed_depths.append(lock_depth)
        real_verify(pool_root, pool)

    monkeypatch.setattr(lint_mod, "read_locked_pools", _tracked_lock)
    monkeypatch.setattr(lint_mod, "verify_v3_store", _tracked_verify)

    assert lint_store(synced, None, state_dir=state).ok
    assert observed_depths == [1]


def test_readme_documents_full_pool_write_guard_and_prompt_submit_nudges() -> None:
    readme = (Path(__file__).resolve().parents[2] / "docs" / "memory.md").read_text(
        encoding="utf-8"
    )
    hook_lines = [
        line
        for line in readme.splitlines()
        if "`agentkit memory hook agentkit`" in line
    ]
    assert len(hook_lines) == 1
    hook_line = hook_lines[0]
    assert "guards `v3/`" not in hook_line
    assert "pool roots" in hook_line
    assert "`PromptSubmit`" in hook_line
    assert "lazy" in hook_line
    assert "`Stop`" in hook_line
    assert "`PostCompact`" in hook_line


def test_rebuild_validators_share_canonical_home_path_and_relative_md_rules(
    tmp_path: Path,
) -> None:
    from tools.rebuild_v3 import LegacyItem
    from tools.rebuild_v3.decompose_validate import validate_batch_response
    from tools.rebuild_v3.v2_reader import _wrap_legacy_source

    redacted = _wrap_legacy_source("FILE:///home/alice/a.md", pool=Pool.SYNCED)
    assert redacted.startswith("legacy:redacted-local-source#sha:")

    legacy = LegacyItem(
        id="s-001",
        pool=Pool.SYNCED,
        keywords="test",
        summary="Legacy test item.",
        sources=("legacy:src",),
        body="Body.",
        path=tmp_path / "s-001.md",
        sha256="0" * 64,
    )
    allowed = frozenset({"global"})

    for bad_body, expected in (
        ("See FILE:///home/alice/a.md for notes.", "machine-local home path"),
        ("See [doc](guide.md) for notes.", "relative .md links"),
        ("See [doc](guide.md?raw=1) for notes.", "relative .md links"),
        ("See [doc](<guide.md>) for notes.", "relative .md links"),
    ):
        payload = {
            "dispositions": [
                {
                    "legacy_id": "s-001",
                    "action": "migrated",
                    "atoms": [
                        {
                            "keywords": "test",
                            "summary": "Summary.",
                            "body": bad_body,
                            "channels": ["global"],
                            "sources": ["legacy:src"],
                        }
                    ],
                }
            ]
        }
        _, errors = validate_batch_response(payload, [legacy], allowed)
        assert any(expected in err for err in errors), (bad_body, errors)

    ok_payload = {
        "dispositions": [
            {
                "legacy_id": "s-001",
                "action": "migrated",
                "atoms": [
                    {
                        "keywords": "test",
                        "summary": "Summary.",
                        "body": "See [doc](index.html#guide.md) for details.",
                        "channels": ["global"],
                        "sources": ["legacy:src"],
                    }
                ],
            }
        ]
    }
    dispositions, errors = validate_batch_response(ok_payload, [legacy], allowed)
    assert errors == []
    assert len(dispositions) == 1
