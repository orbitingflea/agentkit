"""Differential and regression tests for publish-gate lint deduplication."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

import pytest

from agentkit.memory import Pool, format_channel, format_item
from agentkit.memory import _lint as lint_mod
from agentkit.memory._conflicts import RedirectEntry, format_redirects
from agentkit.memory._lint import lint_virtual_pool
from agentkit.memory._publish_gates import select_blocking_lint_issues
from agentkit.memory._types import ITEMS_DIRNAME, V3_DIRNAME, LintIssue

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
S4 = "s-03k9ma10004"
S5 = "s-03k9ma10005"
L1 = "l-03k9ma10001"
L2 = "l-03k9ma10002"
L3 = "l-03k9ma10003"
SRC_OK = "session:sess-1@a1b2c3d4#L1#sha:0123456789ab"
SRC_LEGACY = "legacy:old-source#1"
TS = "2026-12-13T20:15:00Z"


def _reference_select_blocking(
    *,
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    touched_rels: Sequence[str],
    allow_legacy_sources: bool,
) -> list[LintIssue]:
    legacy_forbidden_rels: frozenset[str] | None = None
    if not allow_legacy_sources:
        item_prefix = f"{V3_DIRNAME}/{ITEMS_DIRNAME}/"
        forbidden = {rel for rel in touched_rels if rel.startswith(item_prefix)}
        for rel, raw in after_files.items():
            if rel.startswith(item_prefix) and before_files.get(rel) != raw:
                forbidden.add(rel)
        legacy_forbidden_rels = frozenset(forbidden)

    _, after_issues = lint_virtual_pool(
        pool,
        after_files,
        allow_legacy_sources=allow_legacy_sources,
        legacy_forbidden_rels=legacy_forbidden_rels,
    )
    if not after_issues:
        return []
    touched_labels = {f"{pool.value}/{rel}" for rel in touched_rels}
    _, before_issues = lint_virtual_pool(
        pool,
        before_files,
        allow_legacy_sources=allow_legacy_sources,
        legacy_forbidden_rels=legacy_forbidden_rels,
    )
    before_counts = Counter(before_issues)
    blocking: list[LintIssue] = []
    for issue in after_issues:
        if issue.file in touched_labels or (
            pool is Pool.SYNCED and issue.message.startswith("H5 ")
        ):
            blocking.append(issue)
        elif before_counts[issue] > 0:
            before_counts[issue] -= 1
        else:
            blocking.append(issue)
    return blocking


def _item_bytes(
    item_id: str,
    *,
    keywords: str = "rule",
    summary: str = "Durable rule.",
    sources: Sequence[str] = (SRC_OK,),
    body: str = "Clean body.",
) -> bytes:
    return format_item(
        item_id,
        keywords,
        summary,
        sources,
        body,
        as_of="2026-12-13",
        recorded_at=TS,
    ).encode("utf-8")


def _channel_bytes(
    slug: str,
    members: Sequence[str] = (),
    *,
    label: str = "Channel rules.",
    scan: Literal["always", "matched"] = "always",
) -> bytes:
    return format_channel(
        slug,
        label,
        "always" if slug == "global" else scan,
        "2026-12-13",
        members,
    ).encode("utf-8")


def _base_pool(pool: Pool) -> dict[str, bytes]:
    ids = (S1, S2) if pool is Pool.SYNCED else (L1, L2)
    return {
        "v3/store.toml": b"version = 3\n",
        "v3/channels/global.md": _channel_bytes("global", [ids[0]]),
        "v3/conflicts.json": b"[]\n",
        "v3/redirects.tsv": b"",
        f"v3/items/{ids[0]}.md": _item_bytes(ids[0]),
        f"v3/items/{ids[1]}.md": _item_bytes(ids[1]),
    }


def _assert_matches_reference(
    *,
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    touched_rels: Sequence[str],
    allow_legacy_sources: bool,
) -> list[LintIssue]:
    expected = _reference_select_blocking(
        pool=pool,
        before_files=before_files,
        after_files=after_files,
        touched_rels=touched_rels,
        allow_legacy_sources=allow_legacy_sources,
    )
    actual = select_blocking_lint_issues(
        pool=pool,
        before_files=before_files,
        after_files=after_files,
        touched_rels=touched_rels,
        allow_legacy_sources=allow_legacy_sources,
    )
    assert actual == expected
    return actual


@pytest.mark.parametrize("pool", [Pool.SYNCED, Pool.LOCAL])
@pytest.mark.parametrize("allow_legacy", [True, False])
def test_select_blocking_matches_reference_for_h1_h5_and_legacy_boundaries(
    pool: Pool, allow_legacy: bool
) -> None:
    ids = (S1, S2, S3) if pool is Pool.SYNCED else (L1, L2, L3)
    i1, i3 = ids[0], ids[2]
    before = _base_pool(pool)
    before[f"v3/items/{i1}.md"] = _item_bytes(
        i1, sources=(SRC_LEGACY,), body="Untouched [rel](other.md) link."
    )
    before["v3/items/note.txt"] = b"non-md /home/alice/ignored"
    before["v3/items/sub/nested.md"] = b"nested /home/alice/ignored"
    before["v3/items/corrupt.md"] = b"not valid frontmatter"

    after_clean_add = dict(before)
    after_clean_add[f"v3/items/{i3}.md"] = _item_bytes(i3, sources=(SRC_OK,))
    blocking = _assert_matches_reference(
        pool=pool,
        before_files=before,
        after_files=after_clean_add,
        touched_rels=(f"v3/items/{i3}.md",),
        allow_legacy_sources=allow_legacy,
    )
    assert blocking == []

    after_new_legacy = dict(before)
    after_new_legacy[f"v3/items/{i3}.md"] = _item_bytes(i3, sources=(SRC_LEGACY,))
    blocking_new_legacy = _assert_matches_reference(
        pool=pool,
        before_files=before,
        after_files=after_new_legacy,
        touched_rels=(f"v3/items/{i3}.md",),
        allow_legacy_sources=allow_legacy,
    )
    assert bool(blocking_new_legacy) is (not allow_legacy)

    _assert_matches_reference(
        pool=pool,
        before_files=before,
        after_files=after_new_legacy,
        touched_rels=(),
        allow_legacy_sources=allow_legacy,
    )

    after_modified_legacy = dict(before)
    after_modified_legacy[f"v3/items/{i1}.md"] = _item_bytes(
        i1, sources=(SRC_LEGACY,), body="Modified body keeping legacy."
    )
    _assert_matches_reference(
        pool=pool,
        before_files=before,
        after_files=after_modified_legacy,
        touched_rels=(f"v3/items/{i1}.md",),
        allow_legacy_sources=allow_legacy,
    )
    _assert_matches_reference(
        pool=pool,
        before_files=before,
        after_files=after_modified_legacy,
        touched_rels=(),
        allow_legacy_sources=allow_legacy,
    )

    _assert_matches_reference(
        pool=pool,
        before_files=before,
        after_files=dict(before),
        touched_rels=(f"v3/items/{i1}.md",),
        allow_legacy_sources=allow_legacy,
    )


@pytest.mark.parametrize(
    ("label", "raw_item"),
    [
        (
            "home_path_and_h3",
            _item_bytes(S2, body="Old [rel](other.md) and /home/alice/secret.txt."),
        ),
        (
            "users_path",
            _item_bytes(S2, summary="Path /Users/bob/notes.md"),
        ),
        (
            "tilde_path",
            _item_bytes(S2, keywords="path ~/private/file"),
        ),
        (
            "windows_path",
            _item_bytes(S2, body=r"Path C:\Users\alice\notes.txt"),
        ),
        (
            "local_ref_in_body",
            _item_bytes(S2, body=f"See {L1} for local note."),
        ),
        (
            "local_ref_in_source",
            _item_bytes(S2, sources=(f"legacy:{L1}",)),
        ),
        (
            "json_escaped_home_path",
            (
                f"---\nid: {S2}\nkeywords: rule\n"
                'summary: "\\u002fhome\\u002falice\\u002fsecret"\n'
                f"as_of: 2026-12-13\nrecorded_at: {TS}\n"
                f"sources:\n  - {SRC_OK}\n---\nClean body.\n"
            ).encode(),
        ),
        (
            "json_escaped_windows_path",
            (
                f"---\nid: {S2}\nkeywords: rule\n"
                'summary: "C:\\\\Users\\\\alice\\\\secret"\n'
                f"as_of: 2026-12-13\nrecorded_at: {TS}\n"
                f"sources:\n  - {SRC_OK}\n---\nClean body.\n"
            ).encode(),
        ),
        (
            "json_escaped_local_ref",
            (
                f"---\nid: {S2}\nkeywords: rule\n"
                f'summary: "l\\u002d{L1[2:]}"\n'
                f"as_of: 2026-12-13\nrecorded_at: {TS}\n"
                f"sources:\n  - {SRC_OK}\n---\nClean body.\n"
            ).encode(),
        ),
        (
            "corrupt_item_with_home_path",
            b"not frontmatter /home/alice/secret.txt\n",
        ),
        (
            "invalid_utf8_with_home_path",
            b"\xff\xfe /home/alice/secret.txt\n",
        ),
    ],
)
@pytest.mark.parametrize("pool", [Pool.SYNCED, Pool.LOCAL])
def test_select_blocking_matches_reference_for_untouched_h5_variants(
    pool: Pool, label: str, raw_item: bytes
) -> None:
    target_id = S2 if pool is Pool.SYNCED else L2
    new_id = S3 if pool is Pool.SYNCED else L3
    before = _base_pool(pool)
    if pool is Pool.LOCAL:
        raw_item = raw_item.replace(S2.encode(), L2.encode())
    before[f"v3/items/{target_id}.md"] = raw_item
    after = dict(before)
    after[f"v3/items/{new_id}.md"] = _item_bytes(new_id)

    blocking = _assert_matches_reference(
        pool=pool,
        before_files=before,
        after_files=after,
        touched_rels=(f"v3/items/{new_id}.md",),
        allow_legacy_sources=False,
    )
    if pool is Pool.LOCAL or label in {
        "corrupt_item_with_home_path",
        "invalid_utf8_with_home_path",
    }:
        assert blocking == []
    else:
        assert blocking and all(i.message.startswith("H5 ") for i in blocking)


def test_select_blocking_matches_reference_for_channel_conflict_redirect_own_ids() -> (
    None
):
    before = _base_pool(Pool.SYNCED)
    before[f"v3/items/{S2}.md"] = b"corrupt yaml"
    before[f"v3/items/{S3}.md"] = _item_bytes(S3)
    before["v3/channels/chan-a.md"] = _channel_bytes(
        "chan-a", [S1, S2, S3], scan="matched"
    )
    before["v3/channels/chan-b.md"] = _channel_bytes("chan-b", [S2, S3], scan="matched")
    before["v3/channels/chan-c.md"] = _channel_bytes("chan-c", [S2, S3], scan="matched")
    before["v3/channels/chan-d.md"] = _channel_bytes("chan-d", [S3], scan="matched")

    after_add_corrupt_to_ch = dict(before)
    after_add_corrupt_to_ch["v3/channels/global.md"] = _channel_bytes(
        "global", [S1, S2]
    )
    blocking = _assert_matches_reference(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after_add_corrupt_to_ch,
        touched_rels=("v3/channels/global.md",),
        allow_legacy_sources=True,
    )
    assert any("H4 dangling channel member pointer" in i.message for i in blocking)

    after_touched_unchanged_ch = dict(before)
    blocking_touched_ch = _assert_matches_reference(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after_touched_unchanged_ch,
        touched_rels=("v3/channels/chan-a.md",),
        allow_legacy_sources=True,
    )
    assert any(S2 in i.message for i in blocking_touched_ch)

    after_drop_one_channel = dict(before)
    del after_drop_one_channel["v3/channels/chan-d.md"]
    blocking_drop_ch = _assert_matches_reference(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after_drop_one_channel,
        touched_rels=("v3/channels/chan-d.md",),
        allow_legacy_sources=True,
    )
    assert any("H4 item belongs to 3 channels" in i.message for i in blocking_drop_ch)

    after_delete_member = dict(before)
    del after_delete_member[f"v3/items/{S1}.md"]
    blocking_del = _assert_matches_reference(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after_delete_member,
        touched_rels=(f"v3/items/{S1}.md",),
        allow_legacy_sources=True,
    )
    assert any(
        f"H4 dangling channel member pointer: {S1}" in i.message for i in blocking_del
    )

    after_conflict = dict(before)
    after_conflict["v3/conflicts.json"] = json.dumps(
        [
            {
                "id_a": S1,
                "id_b": S2,
                "rev_a": "a" * 64,
                "rev_b": "b" * 64,
                "noted_at": TS,
                "status": "open",
            }
        ]
    ).encode("utf-8")
    blocking_conflict = _assert_matches_reference(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after_conflict,
        touched_rels=("v3/conflicts.json",),
        allow_legacy_sources=True,
    )
    assert any(
        f"conflict references missing item: {S2}" in i.message
        for i in blocking_conflict
    )

    after_redir_valid = dict(before)
    after_redir_valid["v3/redirects.tsv"] = format_redirects(
        [RedirectEntry(old_id=S1, new_ids=(S3,), date="2026-12-13")]
    ).encode("utf-8")
    blocking_redir_valid = _assert_matches_reference(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after_redir_valid,
        touched_rels=("v3/redirects.tsv",),
        allow_legacy_sources=True,
    )
    assert any(
        f"redirect source {S1} still exists" in i.message for i in blocking_redir_valid
    )

    after_redir_corrupt = dict(before)
    after_redir_corrupt["v3/redirects.tsv"] = format_redirects(
        [RedirectEntry(old_id=S2, new_ids=(S3,), date="2026-12-13")]
    ).encode("utf-8")
    blocking_redir_corrupt = _assert_matches_reference(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after_redir_corrupt,
        touched_rels=("v3/redirects.tsv",),
        allow_legacy_sources=True,
    )
    assert blocking_redir_corrupt == []


def test_select_blocking_skips_unchanged_items_and_keeps_zero_cross_call_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed_ids: list[str] = []
    real_parse = lint_mod.parse_item_text

    def _spy_parse(raw, *, pool, expected_id, path, revision):
        parsed_ids.append(expected_id)
        return real_parse(
            raw, pool=pool, expected_id=expected_id, path=path, revision=revision
        )

    monkeypatch.setattr(lint_mod, "parse_item_text", _spy_parse)

    before = _base_pool(Pool.SYNCED)
    for idx in range(3, 25):
        iid = f"s-3g0000{idx:05d}"
        body = "See [rel](other.md)." if idx == 3 else f"Body {idx}."
        before[f"v3/items/{iid}.md"] = _item_bytes(iid, body=body)

    after = dict(before)
    new_rel = f"v3/items/{S5}.md"
    after[new_rel] = _item_bytes(S5)
    blocking = select_blocking_lint_issues(
        pool=Pool.SYNCED,
        before_files=before,
        after_files=after,
        touched_rels=(new_rel,),
        allow_legacy_sources=False,
    )
    assert blocking == []
    assert parsed_ids == [S5]

    parsed_ids.clear()
    before_with_h5 = dict(before)
    before_with_h5[f"v3/items/{S2}.md"] = _item_bytes(
        S2, body="Path /home/alice/secret.txt."
    )
    after_with_h5 = dict(before_with_h5)
    after_with_h5[new_rel] = _item_bytes(S5)
    blocking_h5 = select_blocking_lint_issues(
        pool=Pool.SYNCED,
        before_files=before_with_h5,
        after_files=after_with_h5,
        touched_rels=(new_rel,),
        allow_legacy_sources=False,
    )
    assert len(blocking_h5) == 1
    assert blocking_h5[0].file == f"synced/v3/items/{S2}.md"
    assert parsed_ids.count(S2) == 1
    assert parsed_ids.count(S5) == 1
    assert len(parsed_ids) == 2

    parsed_ids.clear()
    after_fixed = dict(before_with_h5)
    after_fixed[f"v3/items/{S2}.md"] = _item_bytes(S2, body="Clean now.")
    blocking_after_fix = select_blocking_lint_issues(
        pool=Pool.SYNCED,
        before_files=before_with_h5,
        after_files=after_fixed,
        touched_rels=(f"v3/items/{S2}.md",),
        allow_legacy_sources=False,
    )
    assert blocking_after_fix == []
    assert parsed_ids == [S2]
