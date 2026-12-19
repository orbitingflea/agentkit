"""Tests for plain-folder tree staging, symlink guards, and attachment inputs."""

from __future__ import annotations

import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import (
    CODE_MOUNT,
    Attachment,
    AttachmentInput,
    InputError,
    PathTarget,
)
from agentkit.review._workspace import FrozenWorkspace, freeze_workspace, resolve_inputs


@contextmanager
def _freeze(
    tmp_path: Path,
    src: Path,
    attachments: Mapping[str, AttachmentInput] | None = None,
    *,
    stage: str = "stage",
) -> Generator[FrozenWorkspace]:
    cfg = tmp_path / "agentkit.review.toml"
    cfg.write_text("", encoding="utf-8")
    with freeze_workspace(
        PathTarget(path=src, project_file=cfg),
        attachments or {},
        staging_dir=tmp_path / stage,
    ) as ws:
        yield ws


def test_plain_folder_preserves_empty_dirs_without_fake_git(tmp_path: Path) -> None:
    src, att_dir = tmp_path / "plain", tmp_path / "extra_dir"
    (src / "empty_sub").mkdir(parents=True)
    (src / "doc.md").write_text("hello\n", encoding="utf-8")
    att_dir.mkdir()
    (att_dir / "log.txt").write_text("ok\n", encoding="utf-8")

    with _freeze(tmp_path, src, {"logs": att_dir}) as ws:
        code_dir = ws.mounts[CODE_MOUNT]
        assert not (code_dir / ".git").exists()
        assert (code_dir / "empty_sub").is_dir()
        assert (code_dir / "doc.md").read_text("utf-8") == "hello\n"
        assert (ws.mounts[ws.attachments["logs"]] / "log.txt").is_file()


def test_escaping_symlink_and_case_colliding_attachments_refused(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("nope\n", encoding="utf-8")
    src = tmp_path / "folder"
    src.mkdir()
    os.symlink(outside, src / "escape")
    with pytest.raises(InputError, match="escaping symlink"), _freeze(tmp_path, src):
        pass

    good = tmp_path / "good"
    good.mkdir()
    (good / "a.txt").write_text("ok\n", encoding="utf-8")
    with (
        pytest.raises(InputError, match="collide"),
        _freeze(tmp_path, good, {"Notes": "one", "notes": "two"}),
    ):
        pass


def test_inspected_attachments_mount_and_affect_input_id(tmp_path: Path) -> None:
    src = tmp_path / "plain"
    src.mkdir()
    (src / "doc.md").write_text("hello\n", encoding="utf-8")
    body = tmp_path / "pr-body.md"
    body.write_text("PR body text\n", encoding="utf-8")

    with _freeze(tmp_path, src, {"pr-body.md": body, "title": "Fix bug"}) as ws:
        plain_id = ws.input_id
        assert ws.inspected_attachments == frozenset()

    for inspect, stage in ((False, "stage_false"), (True, "stage_inspected")):
        atts: dict[str, AttachmentInput] = {
            "pr-body.md": Attachment(body, inspect=inspect),
            "title": Attachment("Fix bug", inspect=inspect),
        }
        with _freeze(tmp_path, src, atts, stage=stage) as ws:
            assert (ws.input_id != plain_id) is inspect
            expected = frozenset({"pr-body.md", "title"}) if inspect else frozenset()
            assert ws.inspected_attachments == expected
            if inspect:
                m = ws.mounts
                body_p = m[ws.attachments["pr-body.md"]]
                assert body_p.read_text("utf-8") == "PR body text\n"
                assert m[ws.attachments["title"]].read_text("utf-8") == "Fix bug"
                resolved = resolve_inputs(PathTarget(path=src), atts)
                assert Path(os.path.realpath(body)) in resolved.input_roots

    with (
        pytest.raises(InputError, match="collide"),
        _freeze(tmp_path, src, {"Body": "a", "body": Attachment("b", inspect=True)}),
    ):
        pass
    bad_inspect: Any = "yes"
    with (
        pytest.raises(InputError, match="inspect must be a bool"),
        _freeze(tmp_path, src, {"bad": Attachment("x", inspect=bad_inspect)}),
    ):
        pass


def test_unreadable_subdir_raises_input_error(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root bypasses chmod 0000")
    src, att = tmp_path / "src", tmp_path / "att"
    (src / "secret").mkdir(parents=True)
    (src / "ok.txt").write_text("ok\n", encoding="utf-8")
    (src / "secret" / "hidden.txt").write_text("top-secret\n", encoding="utf-8")
    (src / ".git").mkdir()
    (att / "locked").mkdir(parents=True)
    (att / "locked" / "x.txt").write_text("x\n", encoding="utf-8")

    locked = (src / "secret", att / "locked", src / ".git")
    for d in locked:
        os.chmod(d, 0o000)
    try:
        with pytest.raises(InputError), _freeze(tmp_path, src):
            pass
        os.chmod(src / "secret", 0o700)
        with _freeze(tmp_path, src) as ws:
            assert ws.changed_paths == ("ok.txt", "secret/hidden.txt")
        os.chmod(src / "ok.txt", 0o000)
        with pytest.raises(InputError), _freeze(tmp_path, src):
            pass
        os.chmod(src / "ok.txt", 0o600)
        with pytest.raises(InputError), _freeze(tmp_path, src, {"extra": att}):
            pass
    finally:
        for d in locked:
            os.chmod(d, 0o700)
        os.chmod(src / "ok.txt", 0o600)


def test_dir_symlinks_tracked_in_changed_paths_digests_and_input_id(
    tmp_path: Path,
) -> None:
    def make_tree(root: Path) -> Path:
        for name in ("a", "b"):
            (root / name).mkdir(parents=True)
            (root / name / "f.txt").write_text("same\n", encoding="utf-8")
        os.symlink("a", root / "alias")
        return root / "alias"

    src_link = make_tree(tmp_path / "src")
    att_link = make_tree(tmp_path / "att")

    with _freeze(tmp_path, tmp_path / "src", {"extra": tmp_path / "att"}) as ws1:
        assert ws1.changed_paths == ("a/f.txt", "alias", "b/f.txt")
        staged = ws1.mounts[CODE_MOUNT] / "alias"
        assert staged.is_symlink() and os.readlink(staged) == "a"
        id1, att_digest1 = ws1.input_id, ws1.attachment_digests["extra"]

    src_link.unlink()
    os.symlink("b", src_link)
    with _freeze(tmp_path, tmp_path / "src", {"extra": tmp_path / "att"}) as ws2:
        assert ws2.input_id != id1
        assert ws2.attachment_digests["extra"] == att_digest1
        id2 = ws2.input_id

    att_link.unlink()
    os.symlink("b", att_link)
    with _freeze(tmp_path, tmp_path / "src", {"extra": tmp_path / "att"}) as ws3:
        assert ws3.attachment_digests["extra"] != att_digest1
        assert ws3.input_id != id2


@pytest.mark.parametrize(
    ("links", "should_fail"),
    [
        ({"sub/up": "..", "sub/escape": "up/../../nonexistent_outside"}, True),
        ({"dangling_escape": "../nonexistent_outside"}, True),
        ({"dir_escape": "../outside_dir"}, True),
        ({"reenter": "../case/doc.md"}, True),
        ({"sub/up": "..", "sub/reenter": "up/../case/doc.md"}, True),
        ({"a": "b", "b": "a"}, True),
        ({"sub/up": "..", "sub/dangling_ok": "../missing_inside"}, False),
    ],
)
def test_symlink_escape_guards_on_dangling_chains_and_reentry(
    tmp_path: Path, links: dict[str, str], should_fail: bool
) -> None:
    (tmp_path / "outside_dir").mkdir()
    src = tmp_path / "case"
    (src / "sub").mkdir(parents=True)
    (src / "doc.md").write_text("ok\n", encoding="utf-8")
    for rel, target in links.items():
        os.symlink(target, src / rel)

    if should_fail:
        with (
            pytest.raises(InputError, match="escaping symlink"),
            _freeze(tmp_path, src),
        ):
            pass
    else:
        with _freeze(tmp_path, src) as ws:
            assert set(links).issubset(ws.changed_paths)


def test_resolve_inputs_rejects_symlink_loops_before_staging(tmp_path: Path) -> None:
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    os.symlink(loop_b, loop_a)
    os.symlink(loop_a, loop_b)
    good = tmp_path / "good"
    good.mkdir()
    stage_dir = tmp_path / "never_created_stage"

    with pytest.raises(InputError, match="cannot stat path"):
        resolve_inputs(PathTarget(path=loop_a), {})
    with pytest.raises(InputError, match="cannot stat attachment path"):
        resolve_inputs(PathTarget(path=good), {"bad": loop_a})
    with (
        pytest.raises(InputError, match="cannot stat path"),
        freeze_workspace(PathTarget(path=loop_a), staging_dir=stage_dir),
    ):
        pass
    assert not stage_dir.exists()
