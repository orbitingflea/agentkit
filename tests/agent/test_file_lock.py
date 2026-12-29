from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentkit.agent._file_lock import (
    link_directory,
    remove_lock_file,
    remove_path,
    try_lock_file,
)


def test_lock_file_has_one_holder_and_can_be_taken_again(tmp_path: Path) -> None:
    path = tmp_path / "a.lock"
    first = try_lock_file(path)
    assert first is not None
    assert try_lock_file(path) is None
    remove_lock_file(first, path)
    assert not path.exists()
    second = try_lock_file(path)
    assert second is not None
    remove_lock_file(second, path)


@pytest.mark.parametrize("removed", ["tree/link", "tree"])
def test_remove_path_keeps_the_target_of_a_link(tmp_path: Path, removed: str) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "kept").touch()
    link = tmp_path / "tree" / "link"
    link.parent.mkdir()
    link_directory(target, link)
    assert (link / "kept").exists()
    remove_path(tmp_path / removed)
    assert not os.path.lexists(tmp_path / removed)
    assert (target / "kept").exists()
