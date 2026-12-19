"""Ephemeral owner-only payload snapshots for hash-bound privacy-recheck by verdict_id."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import stat
import time
import uuid
from pathlib import Path

from agentkit.agent import SecretScrubber

from agentkit.review import (
    CODE_MOUNT,
    Attachment,
    AttachmentInput,
    GitTarget,
    PathTarget,
    ReviewTarget,
)
from agentkit.review._config import PRIVACY_RECHECK_DIR_NAME
from agentkit.review._workspace import FrozenWorkspace, GitSource, ResolvedInputs
from agentkit.review._workspace.inputs import ATTACHMENT_NAME_RE
from agentkit.review._workspace.tree import walk_tree

_SNAPSHOT_SENTINEL = ".agentkit-review-snapshot"
_MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
_SNAPSHOT_TTL_SECONDS = 24 * 3600
_VERDICT_ID_RE = re.compile(r"^[0-9a-f]{1,64}$")
_TMP_DIR_RE = re.compile(r"^\.tmp-[0-9a-f]{1,64}-[0-9a-f]{8}$")


def _write_private_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def _copy_for_snapshot(
    src: Path, dst: Path, scrubber: SecretScrubber, remaining: list[int]
) -> bool:
    st = os.lstat(src)
    if stat.S_ISREG(st.st_mode):
        if st.st_size > remaining[0]:
            return False
        data = src.read_bytes()
        if len(data) > remaining[0] or scrubber.scrub_bytes(data) != data:
            return False
        _write_private_bytes(dst, data)
        remaining[0] -= len(data)
        return True
    if not stat.S_ISDIR(st.st_mode):
        return False
    dst.mkdir(mode=0o700, parents=True, exist_ok=True)
    for entry in walk_tree(src):
        target_p = dst / entry.rel
        if entry.kind == "dir":
            target_p.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif entry.kind == "symlink":
            os.symlink(entry.link_target, target_p)
        elif entry.kind == "file":
            if entry.size > remaining[0]:
                return False
            data = entry.path.read_bytes()
            if len(data) > remaining[0] or scrubber.scrub_bytes(data) != data:
                return False
            _write_private_bytes(target_p, data)
            remaining[0] -= len(data)
        else:
            return False
    return True


def snapshot_root(db_path: Path) -> Path:
    return db_path.parent / PRIVACY_RECHECK_DIR_NAME


def _is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _is_owned_snapshot_dir(entry: Path) -> bool:
    name = entry.name
    if not (_VERDICT_ID_RE.fullmatch(name) or _TMP_DIR_RE.fullmatch(name)):
        return False
    try:
        if not stat.S_ISDIR(os.lstat(entry).st_mode):
            return False
        return stat.S_ISREG(os.lstat(entry / _SNAPSHOT_SENTINEL).st_mode)
    except OSError:
        return False


def _prune_stale_snapshots(root: Path) -> None:
    cutoff = time.time() - _SNAPSHOT_TTL_SECONDS
    if not _is_real_dir(root):
        return
    with contextlib.suppress(OSError):
        for entry in root.iterdir():
            with contextlib.suppress(OSError):
                if _is_owned_snapshot_dir(entry) and os.lstat(entry).st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)


def save_recheck_snapshot(
    db_path: Path,
    verdict_id: str,
    resolved: ResolvedInputs,
    ws: FrozenWorkspace,
    repo_slug: str | None,
    scrubber: SecretScrubber,
) -> None:
    """Atomically store an ephemeral owner-only recheck snapshot unless capped or containing host secrets."""
    if not _VERDICT_ID_RE.fullmatch(verdict_id):
        return
    root = snapshot_root(db_path)
    if root.is_symlink() or (root.exists() and not _is_real_dir(root)):
        return
    _prune_stale_snapshots(root)
    final_dir = root / verdict_id
    if final_dir.exists() or final_dir.is_symlink():
        return
    tmp_dir = root / f".tmp-{verdict_id}-{uuid.uuid4().hex[:8]}"
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not _is_real_dir(root):
            return
        os.chmod(root, 0o700)
        tmp_dir.mkdir(mode=0o700)
        _write_private_bytes(tmp_dir / _SNAPSHOT_SENTINEL, b"")
        remaining = [_MAX_SNAPSHOT_BYTES]
        att_records: list[dict[str, object]] = []
        for name in sorted(ws.attachments):
            src_att = ws.mounts[ws.attachments[name]]
            dst_att = tmp_dir / "attachments" / name
            if not _copy_for_snapshot(src_att, dst_att, scrubber, remaining):
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return
            att_records.append(
                {
                    "name": name,
                    "inspect": name in ws.inspected_attachments,
                }
            )
        if ws.loader == "git":
            assert isinstance(resolved.source, GitSource)
            manifest: dict[str, object] = {
                "loader": "git",
                "repo": str(resolved.source.repo.given),
                "base": ws.base_commit,
                "head": ws.head_commit,
                "repo_slug": repo_slug,
                "attachments": att_records,
            }
        else:
            if not _copy_for_snapshot(
                ws.mounts[CODE_MOUNT], tmp_dir / "code", scrubber, remaining
            ):
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return
            manifest = {
                "loader": "files",
                "repo_slug": repo_slug,
                "attachments": att_records,
            }
        _write_private_bytes(
            tmp_dir / "manifest.json",
            json.dumps(manifest, sort_keys=True, ensure_ascii=True).encode("ascii"),
        )
        try:
            os.rename(tmp_dir, final_dir)
        except OSError:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except OSError:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def load_recheck_snapshot(
    db_path: Path, verdict_id: str
) -> tuple[ReviewTarget, dict[str, AttachmentInput]] | None:
    """Load the saved target and attachments for a fast-blocked verdict_id, or None."""
    if not _VERDICT_ID_RE.fullmatch(verdict_id):
        return None
    root = snapshot_root(db_path)
    if not _is_real_dir(root):
        return None
    _prune_stale_snapshots(root)
    snap_dir = root / verdict_id
    if not _is_owned_snapshot_dir(snap_dir):
        return None
    try:
        if os.lstat(snap_dir).st_mtime < time.time() - _SNAPSHOT_TTL_SECONDS:
            shutil.rmtree(snap_dir, ignore_errors=True)
            return None
        manifest_path = snap_dir / "manifest.json"
        if not stat.S_ISREG(os.lstat(manifest_path).st_mode):
            return None
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    attachments: dict[str, AttachmentInput] = {}
    raw_atts = doc.get("attachments", [])
    if not isinstance(raw_atts, list):
        return None
    for item in raw_atts:
        if not isinstance(item, dict):
            return None
        name = item.get("name")
        inspect = item.get("inspect", False)
        if (
            not isinstance(name, str)
            or not ATTACHMENT_NAME_RE.fullmatch(name)
            or not isinstance(inspect, bool)
        ):
            return None
        att_path = snap_dir / "attachments" / name
        try:
            att_mode = os.lstat(att_path).st_mode
        except OSError:
            return None
        if not (stat.S_ISREG(att_mode) or stat.S_ISDIR(att_mode)):
            return None
        attachments[name] = Attachment(att_path, inspect=inspect)
    loader = doc.get("loader")
    if loader == "git":
        repo = doc.get("repo")
        base = doc.get("base")
        head = doc.get("head")
        if (
            not isinstance(repo, str)
            or not isinstance(base, str)
            or not isinstance(head, str)
            or not Path(repo).exists()
        ):
            return None
        return GitTarget(repo=Path(repo), base=base, head=head), attachments
    if loader == "files":
        code_dir = snap_dir / "code"
        if not _is_real_dir(code_dir):
            return None
        return PathTarget(path=code_dir), attachments
    return None


def delete_recheck_snapshot(db_path: Path, verdict_id: str) -> None:
    """Remove the ephemeral snapshot directory for verdict_id once finalized."""
    if not _VERDICT_ID_RE.fullmatch(verdict_id):
        return
    root = snapshot_root(db_path)
    if not _is_real_dir(root):
        return
    snap_dir = root / verdict_id
    if _is_owned_snapshot_dir(snap_dir):
        shutil.rmtree(snap_dir, ignore_errors=True)
