"""Design Tree snapshots for the messages view."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing

import pytest

from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_design_tree import read_design_tree


@pytest.fixture
def db() -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE TABLE fork_tree_chat_nodes (
                id TEXT PRIMARY KEY, thread_id TEXT, seq INTEGER, role TEXT,
                text TEXT, quote TEXT, parents_json TEXT, updated_seq INTEGER,
                consolidated_from_json TEXT, consolidated_by_id TEXT
            )""")
        yield db


def test_nested_summaries_keep_every_card_and_direct_links(
    db: sqlite3.Connection,
) -> None:
    body = "  **方案**  \n\n```tree-chart\n{}\n```\n"
    db.executemany(
        "INSERT INTO fork_tree_chat_nodes VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            ("b", "t", 2, "assistant", "Detail", None, '["a"]', None, None, "s1"),
            ("a", "t", 1, "user", body, None, "[]", 9, None, "s1"),
            ("s1", "t", 3, "assistant", "First", None, "[]", 3, '["a","b"]', "s2"),
            ("c", "t", 4, "user", "Question", "one\ntwo", '["s1"]', None, None, "s2"),
            ("s2", "t", 6, "assistant", "Second", None, "[]", 6, '["s1","c"]', None),
            ("d", "t", 7, "user", "Follow up", None, '["s2","b"]', None, None, None),
            ("e", "other", 1, "user", "Unrelated", None, "[]", None, None, None),
        ],
    )
    db.execute("PRAGMA query_only = ON")
    assert read_design_tree(db, "t") == (
        "## Design Tree\n\n"
        f"### User `a`\n\n{body}\n\n"
        "### Assistant `b` · Reply to `a`\n\nDetail\n\n"
        "### Assistant `s1` · Consolidates `a`, `b`\n\nFirst\n\n"
        "### User `c` · Reply to `s1`\n\n> one\n> two\n\nQuestion\n\n"
        "### Assistant `s2` · Consolidates `s1`, `c`\n\nSecond\n\n"
        "### User `d` · Reply to `s2`, `b`\n\nFollow up"
    )
    assert read_design_tree(db, "missing") == ""


def test_database_without_design_tree() -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        assert read_design_tree(db, "t") == ""


def test_before_consolidation_support() -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE TABLE fork_tree_chat_nodes (
                id TEXT, thread_id TEXT, seq INTEGER, role TEXT,
                text TEXT, quote TEXT, parents_json TEXT
            )""")
        db.execute("""INSERT INTO fork_tree_chat_nodes VALUES
               ('a', 't', 1, 'user', 'Legacy', NULL, '[]')""")
        assert read_design_tree(db, "t") == "## Design Tree\n\n### User `a`\n\nLegacy"


@pytest.mark.parametrize("references", ["[", '"a"', "[null]"])
def test_malformed_links_do_not_silently_disappear(
    db: sqlite3.Connection, references: str
) -> None:
    db.execute(
        """INSERT INTO fork_tree_chat_nodes VALUES
           ('a', 't', 1, 'assistant', 'Summary', NULL, '[]', NULL, ?, NULL)""",
        (references,),
    )
    with pytest.raises(SessionViewError, match="Design Tree"):
        read_design_tree(db, "t")
