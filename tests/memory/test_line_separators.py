"""Only a newline ends a line: text may hold the other Unicode line breaks."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest
import yaml

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    Pool,
    append_item,
    init_v3_pool,
    load_pool_items,
    mint_repo_source,
    resolve_source,
)
from agentkit.memory._compactor_context import RunAccumulator
from agentkit.memory._compactor_tool_state import fold_telemetry_events
from agentkit.memory._locks import iter_jsonl
from agentkit.memory._session_state import _append_jsonl
from agentkit.memory._stats_signals import _iter_jsonl_since

SEPARATORS = pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\x85", "\x0c"])


@SEPARATORS
def test_sources_after_a_separator_resolve(tmp_path: Path, mark: str) -> None:
    path = tmp_path / "chat.jsonl"
    path.write_text(f"header\none{mark}two\nthe rule\nthe end\n", encoding="utf-8")
    batch = FileSessionTarget.from_input(path).read()
    assert batch is not None
    session = batch.source_locator(3, 3, "the rule")
    found = resolve_source(session, transcript_roots=[tmp_path])
    assert found.verified and found.excerpt == "the rule"

    repo = mint_repo_source("chat.jsonl", 2, 3, f"one{mark}two\nthe rule")
    assert resolve_source(repo, repo_root=tmp_path).verified


@SEPARATORS
def test_sources_that_count_separators_stay_valid(tmp_path: Path, mark: str) -> None:
    (tmp_path / "notes.md").write_text(f"one{mark}two\nthe rule\nthe end\n", "utf-8")
    for start, end, text in ((3, 3, "the rule"), (4, 4, "the end"), (2, 2, "two")):
        old = mint_repo_source("notes.md", start, end, text)
        found = resolve_source(old, repo_root=tmp_path)
        assert found.verified and found.excerpt == text
    wrong = mint_repo_source("notes.md", 2, 2, "another rule")
    assert resolve_source(wrong, repo_root=tmp_path).reason == "digest_mismatch"


@SEPARATORS
def test_a_card_with_a_separator_can_be_written(tmp_path: Path, mark: str) -> None:
    init_v3_pool(tmp_path / "local", Pool.LOCAL)
    source = mint_repo_source("notes.md", 1, 1, "text")
    append_item(
        tmp_path / "local",
        Pool.LOCAL,
        state_dir=tmp_path / "state",
        host_tag="a1",
        keywords=f"note: a{mark}b",
        summary=f"one{mark}two 😀",
        sources=[source],
        body="Body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    (item,) = load_pool_items(tmp_path / "local", Pool.LOCAL)
    assert (item.keywords, item.summary) == (f"note: a{mark}b", f"one{mark}two 😀")
    header = item.path.read_text("utf-8").split("---\n")[1]
    assert yaml.safe_load(header)["summary"] == item.summary


@SEPARATORS
def test_log_rows_with_a_separator_stay_whole(tmp_path: Path, mark: str) -> None:
    row = {
        "kind": "apply",
        "notes": [f"one{mark}two"],
        "channels_deleted": [],
        "patrol_channel_rev": None,
    }
    _append_jsonl(tmp_path, "log.jsonl", row)
    assert list(iter_jsonl(tmp_path / "log.jsonl")) == [row]
    assert fold_telemetry_events(tmp_path / "log.jsonl", RunAccumulator()).is_applied


def test_iter_jsonl_streaming_reverse_and_since(tmp_path: Path) -> None:
    log = tmp_path / "events.jsonl"
    rows = [
        {"ts": "2026-01-01T00:00:00Z", "n": 1, "text": f"a\u2028b{'é' * 40000}"},
        {"ts": "2026-01-10T00:00:00Z", "n": 2, "text": "c\u2029d"},
        {"ts": "2026-01-20T00:00:00Z", "n": 3, "text": "e"},
    ]
    raw_lines = [
        json.dumps(rows[0]),
        "not-json",
        "[1, 2]",
        json.dumps(rows[1]),
        "",
        json.dumps(rows[2]),
    ]
    log.write_text("\n".join(raw_lines), encoding="utf-8")
    assert list(iter_jsonl(log)) == rows
    assert list(iter_jsonl(log, reverse=True)) == list(reversed(rows))
    cutoff = datetime.datetime(2026, 1, 10, tzinfo=datetime.UTC).timestamp()
    assert [r["n"] for _, r in _iter_jsonl_since(log, cutoff)] == [3, 2]
    ooo_log = tmp_path / "ooo.jsonl"
    ooo_rows = [
        {"ts": "2026-01-09T23:55:00Z", "n": 0},
        {"ts": "2026-01-10T00:00:05Z", "n": 1},
        {"ts": "2026-01-09T23:59:55Z", "n": 2},
        {"ts": "2026-01-10T00:00:20Z", "n": 3},
    ]
    ooo_log.write_text(
        "".join(json.dumps(r) + "\n" for r in ooo_rows), encoding="utf-8"
    )
    assert [r["n"] for _, r in _iter_jsonl_since(ooo_log, cutoff)] == [3, 1]
    link = tmp_path / "link.jsonl"
    link.symlink_to(log)
    assert list(iter_jsonl(link)) == []
    assert list(iter_jsonl(tmp_path / "missing.jsonl", reverse=True)) == []
    assert list(iter_jsonl(tmp_path, reverse=True)) == []
