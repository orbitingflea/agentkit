"""Regression tests for strict YAML fast paths and scandir/O_NOFOLLOW pool loading."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentkit.memory import (
    Pool,
    ValidationError,
    format_item,
    init_v3_pool,
    load_pool_items,
)
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._session_state import _scan_pool_safe
from agentkit.memory._store import _read_markdown_bytes
from agentkit.memory._yaml import parse_frontmatter_fields, parse_yaml_scalar

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
SRC_OK = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _write_item(pool_root: Path, item_id: str, *, summary: str = "Valid item.") -> Path:
    text = format_item(
        item_id,
        "alpha, beta: detail",
        summary,
        [SRC_OK],
        "Body text.",
        as_of="2026-12-13",
        recorded_at=TS,
    )
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('""', ""),
        ('"plain: value # not a comment"', "plain: value # not a comment"),
        ('"  spaced  "', "  spaced  "),
        ('"unicode 😀 \x7f \x85 \u2028 \u2029"', "unicode 😀 \x7f \x85 \u2028 \u2029"),
        (
            r'"escaped \"quote\" and \\slash\\ and \u0041"',
            'escaped "quote" and \\slash\\ and A',
        ),
    ],
)
def test_parse_yaml_scalar_double_quoted_matches_json_loads(
    raw: str, expected: str
) -> None:
    assert parse_yaml_scalar(raw) == expected
    assert parse_yaml_scalar(raw) == json.loads(raw)


@pytest.mark.parametrize(
    "raw",
    [
        '"',
        '"unterminated',
        '"a" "b"',
        '"bad\\xescape"',
        '"raw\ttab"',
        '"raw\x00nul"',
        '"raw\x1fctrl"',
        '"raw\ncr"',
    ],
)
def test_parse_yaml_scalar_rejects_invalid_double_quoted(raw: str) -> None:
    with pytest.raises(ValidationError):
        parse_yaml_scalar(raw)


@pytest.mark.parametrize("ws", ["\t", " \t", "\x0c\t", "\u00a0\t", "\u2028\t"])
def test_parse_frontmatter_fields_rejects_tab_after_any_unicode_whitespace(
    ws: str,
) -> None:
    with pytest.raises(ValidationError, match="tabs are forbidden"):
        parse_frontmatter_fields(
            f"id: ok\n{ws}summary: bad",
            allowed_keys=frozenset({"id", "summary"}),
        )


def test_parse_frontmatter_fields_validates_key_syntax_lists_and_errors() -> None:
    allowed = frozenset({"id", "sources", "summary", "Bad-Key"})
    parsed = parse_frontmatter_fields(
        'id: one\n\n  \n\u00a0\nsources:\n  - a\n  - "b: c"\nsummary: ok',
        allowed_keys=allowed,
        list_keys=frozenset({"sources"}),
    )
    assert parsed == {"id": "one", "sources": ["a", "b: c"], "summary": "ok"}

    zero_indent = parse_frontmatter_fields(
        "sources:\n- a\n- b",
        allowed_keys=allowed,
        list_keys=frozenset({"sources"}),
    )
    assert zero_indent == {"sources": ["a", "b"]}

    with pytest.raises(ValidationError, match="unparseable frontmatter line"):
        parse_frontmatter_fields("Bad-Key: value", allowed_keys=allowed)

    with pytest.raises(ValidationError, match="unexpected frontmatter key 'extra'"):
        parse_frontmatter_fields("extra: value", allowed_keys=allowed)

    with pytest.raises(ValidationError, match="duplicate frontmatter key 'id'"):
        parse_frontmatter_fields("id: a\nid: b", allowed_keys=allowed)

    with pytest.raises(ValidationError, match="inconsistent list indentation"):
        parse_frontmatter_fields(
            "sources:\n  - a\n    - b",
            allowed_keys=allowed,
            list_keys=frozenset({"sources"}),
        )

    with pytest.raises(ValidationError, match="unparseable frontmatter line"):
        parse_frontmatter_fields("  - orphan", allowed_keys=allowed)


def test_read_markdown_bytes_symlink_eloop_and_filetype_errors(tmp_path: Path) -> None:
    target = tmp_path / "real.md"
    target.write_text("hello", encoding="utf-8")
    assert _read_markdown_bytes(target, kind="item") == b"hello"

    sym_md = tmp_path / "sym.md"
    sym_md.symlink_to(target)
    with pytest.raises(ValidationError, match="cannot be a symlink"):
        _read_markdown_bytes(sym_md, kind="item")

    dangling_md = tmp_path / "dangling.md"
    dangling_md.symlink_to(tmp_path / "missing.md")
    with pytest.raises(ValidationError, match="cannot be a symlink"):
        _read_markdown_bytes(dangling_md, kind="item")

    sym_txt = tmp_path / "sym.txt"
    sym_txt.symlink_to(target)
    with pytest.raises(ValidationError, match="cannot be a symlink"):
        _read_markdown_bytes(sym_txt, kind="item")

    reg_txt = tmp_path / "reg.txt"
    reg_txt.write_text("hi", encoding="utf-8")
    with pytest.raises(ValidationError, match="must end with '.md'"):
        _read_markdown_bytes(reg_txt, kind="item")

    dir_md = tmp_path / "dir.md"
    dir_md.mkdir()
    with pytest.raises(ValidationError, match="must be a regular file"):
        _read_markdown_bytes(dir_md, kind="item")

    fifo_md = tmp_path / "fifo.md"
    os.mkfifo(fifo_md)
    with pytest.raises(ValidationError, match="must be a regular file"):
        _read_markdown_bytes(fifo_md, kind="item")

    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(ValidationError, match="cannot read item file"):
        _read_markdown_bytes(loop_a / "item.md", kind="item")


def test_scandir_pool_loading_and_snapshot_dotfile_and_path_semantics(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state_dir = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    p2 = _write_item(synced, S2)
    p1 = _write_item(synced, S1)

    loaded = load_pool_items(synced, Pool.SYNCED)
    assert [it.id for it in loaded] == [S1, S2]
    assert [it.path for it in loaded] == [p1, p2]

    snap = load_pool_snapshot(
        synced, Pool.SYNCED, synced_root=None, state_dir=state_dir
    )
    assert set(snap.items) == {S1, S2}
    assert snap.items[S1].path == p1
    assert snap.items[S2].path == p2

    items_dir = synced / "v3" / "items"
    (items_dir / ".md").write_text("stray dotfile", encoding="utf-8")
    valid, warnings = _scan_pool_safe(items_dir, Pool.SYNCED)
    assert list(valid) == [S1, S2]
    assert warnings == []

    with pytest.raises(ValidationError, match="must end with '.md'"):
        load_pool_items(synced, Pool.SYNCED)

    (items_dir / ".md").unlink()
    (items_dir / "..md").write_text("invalid id", encoding="utf-8")
    valid_dotdot, warnings_dotdot = _scan_pool_safe(items_dir, Pool.SYNCED)
    assert list(valid_dotdot) == [S1, S2]
    assert len(warnings_dotdot) == 1
    assert "synced/..md:" in warnings_dotdot[0]
