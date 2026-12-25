from __future__ import annotations

import pytest

from agentkit.doc import ValidationError, parse_yaml_mapping, split_frontmatter


def test_split_frontmatter_variants() -> None:
    assert split_frontmatter("# Just a heading\n") == (None, "# Just a heading\n")
    fm, body = split_frontmatter("---\ntype: Guide\n---\n# Title\n")
    assert fm == "type: Guide"
    assert body == "# Title\n"
    fm_eof, body_eof = split_frontmatter("---\ntype: Guide\n---")
    assert fm_eof == "type: Guide"
    assert body_eof == ""
    fm_crlf, body_crlf = split_frontmatter(
        "\ufeff---\r\ntype: Guide\r\n---\r\nBody\r\n"
    )
    assert fm_crlf == "type: Guide"
    assert body_crlf == "Body\n"
    with pytest.raises(ValidationError, match="unterminated"):
        split_frontmatter("---\ntype: Guide\n")


def test_parse_okf_frontmatter_full_features() -> None:
    fm = """
type: Attested Computation
title: "Revenue: fiscal year"
description: >-
  Recognized revenue
  for one fiscal year.
tags: [finance, "rev, net", 2026]
status: stable  # inline comment
generated: { by: "human:alice", at: 2026-06-20T22:53:05Z }
verified:
  - { by: human:bob, at: 2026-06-25T09:00:00Z }
sources:
  - id: rev-policy
    resource: https://example.com/finance/rev
    title: 'Policy''s #1 rule'
    usage_count: 5000
  - id: local-ref
    resource: ../notes/rev.md
    active: true
    empty_note: null
"""
    parsed = parse_yaml_mapping(fm)
    assert parsed["type"] == "Attested Computation"
    assert parsed["title"] == "Revenue: fiscal year"
    assert parsed["description"] == "Recognized revenue for one fiscal year."
    assert parsed["tags"] == ["finance", "rev, net", 2026]
    assert parsed["status"] == "stable"
    assert parsed["generated"] == {
        "by": "human:alice",
        "at": "2026-06-20T22:53:05Z",
    }
    assert parsed["verified"] == [{"by": "human:bob", "at": "2026-06-25T09:00:00Z"}]
    assert parsed["sources"] == [
        {
            "id": "rev-policy",
            "resource": "https://example.com/finance/rev",
            "title": "Policy's #1 rule",
            "usage_count": 5000,
        },
        {
            "id": "local-ref",
            "resource": "../notes/rev.md",
            "active": True,
            "empty_note": None,
        },
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "\ttype: Guide",
        "type: Guide\ntype: Reference",
        "tags: [a, b",
        "generated: { by: a",
        'title: "unterminated',
        "title: 'unterminated",
        "- not-a-mapping",
        "not_a_key_value_line",
    ],
)
def test_parse_yaml_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValidationError):
        parse_yaml_mapping(bad)
