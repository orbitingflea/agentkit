"""Unit tests for v3 two-pool item store, strict YAML-subset parser, and H1–H5 linter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.memory import (
    MAX_BODY_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
    Pool,
    RevisionMarker,
    ValidationError,
    format_item,
    init_v3_pool,
    item_sort_key,
    lint_store,
    load_item,
    load_pool_items,
    parse_item_text,
    pool_for_item_id,
    validate_item_id,
)
from agentkit.memory._cli import main as cli_main

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
S4 = "s-03k9ma10004"
S9 = "s-03k9ma10009"
L1 = "l-03k9ma10001"
L2 = "l-03k9ma10002"
L9 = "l-03k9ma10009"
SRC_OK = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
SRC_DOC = "repo:specs/reliability.md#L1-L5#sha:abcdef012345"
TS = "2026-12-13T20:15:00Z"


def _write_v3_item(pool_root: Path, pool: Pool, item_id: str, text: str) -> Path:
    init_v3_pool(pool_root, pool)
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(text, encoding="utf-8")
    return path


def _dummy_rev() -> RevisionMarker:
    return RevisionMarker(mtime_ns=1, size=10, sha256="0" * 64)


def test_format_and_parse_roundtrip_with_colons_and_quotes(tmp_path: Path) -> None:
    assert MAX_BODY_CHARS == 800
    text = format_item(
        S1,
        'retries, backoff: "jitter", timeout',
        'Retry policy: exponential backoff with "jitter" and caps.',
        [SRC_OK, SRC_DOC],
        "Always use exponential backoff with jitter.",
        as_of="2026-12-13",
        recorded_at=TS,
    )
    path = _write_v3_item(tmp_path / "synced", Pool.SYNCED, S1, text)
    item = load_item(path, pool=Pool.SYNCED)
    assert item.id == S1
    assert item.pool is Pool.SYNCED
    assert item.as_of == "2026-12-13"
    assert item.recorded_at == TS
    assert item.keywords == 'retries, backoff: "jitter", timeout'
    assert item.summary == 'Retry policy: exponential backoff with "jitter" and caps.'
    assert (
        item.catalog_line
        == 'retries, backoff: "jitter", timeout | Retry policy: exponential backoff with "jitter" and caps.'
    )
    assert item.sources == (SRC_OK, SRC_DOC)
    assert item.body == "Always use exponential backoff with jitter."
    assert item.revision.size == len(text.encode("utf-8"))
    assert len(item.revision.sha256) == 64


def test_single_quoted_scalar_unescapes_doubled_quotes(tmp_path: Path) -> None:
    raw = (
        "---\n"
        f"id: {L2}\n"
        "keywords: 'timeout, user''s request: http'\n"
        "summary: 'Cap user''s timeout: strictly bounded.'\n"
        "as_of: unknown\n"
        f"recorded_at: '{TS}'\n"
        "sources:\n"
        f"  - '{SRC_OK}'\n"
        "---\n\n"
        "Cap request timeout at 10s.\n"
    )
    item = parse_item_text(
        raw,
        pool=Pool.LOCAL,
        expected_id=L2,
        path=tmp_path / f"{L2}.md",
        revision=_dummy_rev(),
    )
    assert item.pool is Pool.LOCAL
    assert item.as_of == "unknown"
    assert item.keywords == "timeout, user's request: http"
    assert item.summary == "Cap user's timeout: strictly bounded."
    assert item.sources == (SRC_OK,)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "s-001",
        "l-999",
        "s-00000000001",  # digits only (no letter -> disallowed)
        "s-03k9mi10001",  # 'i' excluded from Crockford base32
        "s-03k9ml10001",  # 'l' excluded
        "s-03k9mo10001",  # 'o' excluded
        "s-03k9mu10001",  # 'u' excluded
        "S-03k9ma10001",
        "k-03k9ma10001",
        "s-03k9ma1000",  # 10 chars
        "s-03k9ma100011",  # 12 chars
        "s-03k9ma10001\n",
        "s-03k9ma10001/../../x",
    ],
)
def test_validate_item_id_rejects_invalid_and_legacy(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        validate_item_id(bad_id)


def test_pool_for_item_id_prefix_check_and_chronological_sort(tmp_path: Path) -> None:
    assert pool_for_item_id(S1) is Pool.SYNCED
    assert pool_for_item_id(L1) is Pool.LOCAL

    with pytest.raises(ValidationError, match="synced item id"):
        validate_item_id(L1, pool=Pool.SYNCED)
    with pytest.raises(ValidationError, match="local item id"):
        validate_item_id(S1, pool=Pool.LOCAL)

    ids = [L2, S4, S1, L1, S2]
    assert sorted(ids, key=item_sort_key) == [S1, S2, S4, L1, L2]

    synced = tmp_path / "synced"
    for item_id in (S4, S1, S2):
        _write_v3_item(
            synced,
            Pool.SYNCED,
            item_id,
            format_item(
                item_id, "tag", f"Rule {item_id}.", [SRC_OK], "Body.", recorded_at=TS
            ),
        )
    loaded = load_pool_items(synced, Pool.SYNCED)
    assert [it.id for it in loaded] == [S1, S2, S4]


def test_rejects_version_revises_channels_and_unquoted_colon(tmp_path: Path) -> None:
    base = (
        f"---\nid: {S1}\nkeywords: ok\nsummary: ok\n"
        f"as_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n"
    )
    for raw, match in (
        (
            f"---\nid: {S1}\nversion: 1\nkeywords: v\nsummary: v\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n---\n\nBody.\n",
            "version",
        ),
        (f"{base}revises:\n  - {S2}\n---\n\nBody.\n", "revises"),
        (f"{base}channels:\n  - global\n---\n\nBody.\n", "channels"),
        (
            f"---\nid: {S1}\nkeywords: yaml\nsummary: Bad: unquoted colon.\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n---\n\nBody.\n",
            "colon",
        ),
    ):
        with pytest.raises(ValidationError, match=match):
            parse_item_text(
                raw,
                pool=Pool.SYNCED,
                expected_id=S1,
                path=tmp_path / f"{S1}.md",
                revision=_dummy_rev(),
            )


def test_rejects_missing_sources_800_char_cap_and_id_mismatch(tmp_path: Path) -> None:
    cases = [
        (
            f"---\nid: {S1}\nkeywords: test\nsummary: Testing.\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n---\n\nBody.\n",
            "sources",
        ),
        (
            f"---\nid: {S1}\nkeywords: {'a' * (MAX_KEYWORDS_CHARS + 1)}\nsummary: ok\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n---\n\nBody.\n",
            "keywords",
        ),
        (
            f"---\nid: {S1}\nkeywords: ok\nsummary: {'b' * (MAX_SUMMARY_CHARS + 1)}\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n---\n\nBody.\n",
            "summary",
        ),
        (
            f"---\nid: {S1}\nkeywords: ok\nsummary: ok\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n---\n\n{'x' * (MAX_BODY_CHARS + 1)}\n",
            "body",
        ),
        (
            f"---\nid: {S2}\nkeywords: ok\nsummary: ok\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n---\n\nBody.\n",
            "filename stem",
        ),
    ]
    for raw, match in cases:
        with pytest.raises(ValidationError, match=match):
            parse_item_text(
                raw,
                pool=Pool.SYNCED,
                expected_id=S1,
                path=tmp_path / f"{S1}.md",
                revision=_dummy_rev(),
            )


def test_lint_store_catches_layout_refs_links_cross_pool_and_host_paths(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    _write_v3_item(
        synced,
        Pool.SYNCED,
        S1,
        format_item(
            S1,
            "links, lint",
            "Validating links.",
            [SRC_OK],
            f"See `{S9}`, `{L1}`, and [other](./{S2}.md) plus /home/alice/secret.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
    )
    _write_v3_item(
        synced,
        Pool.SYNCED,
        S2,
        format_item(
            S2,
            "~/private/bin, deploy",
            f"Points at /Users/alice/app and {L1}",
            [SRC_OK],
            "Safe body.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
    )
    _write_v3_item(
        synced,
        Pool.SYNCED,
        S4,
        format_item(
            S4,
            "sources, hygiene",
            "Clean summary.",
            ["legacy:file://localhost/home/alice/.claude/session.jsonl"],
            "Clean body.",
            as_of="unknown",
            recorded_at=TS,
        ),
    )
    _write_v3_item(
        local,
        Pool.LOCAL,
        L1,
        format_item(
            L1,
            "host, paths",
            "Local rule citing synced.",
            ["legacy:/home/alice/sessions/1.jsonl", SRC_OK],
            f"Follows {S1} at /home/alice/work and ~/bin.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
    )
    _write_v3_item(
        local,
        Pool.LOCAL,
        L2,
        format_item(
            L2,
            "host, bad ref",
            "Dangling local refs.",
            [SRC_OK],
            f"See {S9} and {L9}.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
    )
    synced_items = synced / "v3" / "items"
    (synced_items / "notes.txt").write_text("stray", encoding="utf-8")
    (synced_items / "nested").mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    (synced_items / f"{S3}.md").symlink_to(outside)

    report = lint_store(synced, local)
    assert not report.ok
    assert report.pools == (Pool.SYNCED, Pool.LOCAL)
    assert report.items_checked == 5
    msgs = [f"{issue.file}: {issue.message}" for issue in report.issues]
    assert any("notes.txt" in m for m in msgs)
    assert any("nested" in m for m in msgs)
    assert any(f"{S3}.md" in m and "symlink" in m for m in msgs)
    assert not any("dangling item reference" in m for m in msgs)
    assert any(
        S1 in m and f"synced item cannot reference local item: {L1}" in m for m in msgs
    )
    assert any(S1 in m and "relative Markdown prose link" in m for m in msgs)
    assert any(S1 in m and "machine-local home path" in m for m in msgs)
    assert any(S2 in m and "machine-local home path" in m for m in msgs)
    assert any(
        S2 in m and f"synced item cannot reference local item: {L1}" in m for m in msgs
    )
    assert any(S4 in m and "machine-local home path" in m for m in msgs)
    assert not any(f"local/v3/items/{L1}.md" in m for m in msgs)
    assert not any(f"local/v3/items/{L2}.md" in m for m in msgs)

    with pytest.raises(ValidationError, match="distinct"):
        lint_store(synced, synced)


def test_cli_lint_exit_codes_pool_filter_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    _write_v3_item(
        synced,
        Pool.SYNCED,
        S1,
        format_item(
            S1,
            "demo",
            "Use for demo.",
            [SRC_OK],
            "Demo body.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
    )
    _write_v3_item(
        local,
        Pool.LOCAL,
        L1,
        format_item(
            L1,
            "host",
            "Host rule.",
            [SRC_OK],
            f"Uses ~/bin and {S1}.",
            as_of="2026-12-13",
            recorded_at=TS,
        ),
    )
    assert (
        cli_main(["lint", "--synced", str(synced), "--local", str(local), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "pools": ["synced", "local"],
        "items_checked": 2,
        "ok": True,
        "issues": [],
    }

    _write_v3_item(
        synced,
        Pool.SYNCED,
        S2,
        f"---\nid: {S2}\nversion: 1\nkeywords: bad\nsummary: bad\nas_of: 2026-12-13\nrecorded_at: {TS}\nsources:\n  - {SRC_OK}\n---\n\nBody.\n",
    )
    assert cli_main(["lint", "--synced", str(synced), "--local", str(local)]) == 1
    assert "version" in capsys.readouterr().err

    assert (
        cli_main(
            [
                "lint",
                "--synced",
                str(synced),
                "--local",
                str(local),
                "--pool",
                "local",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert cli_main(["lint", "--synced", str(tmp_path / "missing")]) == 2
    assert "error:" in capsys.readouterr().err


def test_pyyaml_cross_check_if_installed(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    text = format_item(
        S1,
        "yaml, true: # comment",
        "Summary: reserved true # comment",
        [SRC_OK, "legacy:2026-11-27#a"],
        "Cross-checked with PyYAML.",
        as_of="2026-12-13",
        recorded_at=TS,
    )
    fm = text.split("\n---\n", 1)[0][4:]
    loaded = yaml.safe_load(fm)
    assert loaded == {
        "id": S1,
        "keywords": "yaml, true: # comment",
        "summary": "Summary: reserved true # comment",
        "as_of": "2026-12-13",
        "recorded_at": TS,
        "sources": [SRC_OK, "legacy:2026-11-27#a"],
    }
    path = _write_v3_item(tmp_path / "synced", Pool.SYNCED, S1, text)
    parsed = load_item(path, pool=Pool.SYNCED)
    assert parsed.keywords == loaded["keywords"]
    assert parsed.summary == loaded["summary"]
    assert list(parsed.sources) == loaded["sources"]
