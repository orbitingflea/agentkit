"""A helper follows the place of the source, not a line number that it saved."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.helper._transcript import StreamSnapshot, Work, read_snapshot


def _add(path: Path, *texts: str) -> None:
    with path.open("a") as fh:
        for text in texts:
            fh.write(json.dumps({"role": "user", "content": text}) + "\n")


def _read(target: FileSessionTarget, mark: Any, helper: Any) -> StreamSnapshot | Work:
    path = Path(target.path)
    return read_snapshot(target, mark, helper, path, {}, now=path.stat().st_mtime + 99)


def test_a_wrong_saved_line_number_hides_no_new_event(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    _add(path, "old")
    target = FileSessionTarget.from_input(path)
    cursor = target.read_tail().end_cursor
    _add(path, "new one", "new two")
    mark = {"target": target, "cursor": cursor, "line": 99, "committed_line": 99}
    snapshot = _read(target, mark, {"stateless": True})
    assert isinstance(snapshot, StreamSnapshot)
    assert (snapshot.read_from, snapshot.mark_seen) == (1, 1)
    assert "new one" in snapshot.delta(snapshot.read_from)


def test_a_line_that_is_finished_during_the_read_is_read_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text('{"role":"user"')
    target = FileSessionTarget.from_input(path)
    helper = {"work_tokens": 10, "idle_s": 1}
    with pytest.raises(ValueError, match="unfinished record"):
        _read(target, {}, helper)
    read_tail = FileSessionTarget.read_tail
    monkeypatch.setattr(
        FileSessionTarget,
        "read_tail",
        lambda self, **options: replace(read_tail(self, **options), has_more=True),
    )
    assert _read(target, {}, helper) is Work.WAIT
