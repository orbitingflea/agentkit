"""Freeze resolved git or plain-path targets and attachments into a FrozenWorkspace."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import sys
import threading
from collections.abc import Generator, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from agentkit.review import (
    CODE_MOUNT,
    InputError,
    LoaderKind,
)
from agentkit.review._git import run_git
from agentkit.review._workspace.history import copy_history
from agentkit.review._workspace.inputs import GitSource, ResolvedInputs
from agentkit.review._workspace.stage import _ancestor_dir_ids
from agentkit.review._workspace.tree import (
    _copy_file_reflink,
    _copy_plain_tree,
    _lock_readonly,
)

if sys.platform == "win32":
    from agentkit.review._workspace.stage_windows import open_stage
else:
    from agentkit.review._workspace.reflink import _checkout_reflink
    from agentkit.review._workspace.stage import open_stage

_DIFF_ARGS = (
    "--binary",
    "--full-index",
    "--no-renames",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)


class _DeferredGitCode:
    """Thread-safe one-shot materializer for a deferred GitTarget /code mount."""

    __slots__ = (
        "_code_dir",
        "_diff_bytes",
        "_done",
        "_error",
        "_lock",
        "_source",
        "reflink_used",
    )

    def __init__(self, source: GitSource, code_dir: Path, diff_bytes: bytes) -> None:
        self._source = source
        self._code_dir = code_dir
        self._diff_bytes = diff_bytes
        self._lock = threading.Lock()
        self._done = False
        self._error: BaseException | None = None
        self.reflink_used = False

    def ensure(self) -> None:
        with self._lock:
            if self._done:
                if self._error is not None:
                    raise self._error
                return
            try:
                self.reflink_used = _materialize_git_tree(
                    self._source, self._code_dir, self._diff_bytes
                )
            except BaseException as exc:
                self._error = exc
                self._done = True
                raise
            self._done = True


@dataclass(frozen=True, slots=True)
class FrozenWorkspace:
    """Frozen read-only inputs for one review run, mapped to virtual mounts."""

    root: Path
    loader: LoaderKind
    input_id: str
    mounts: Mapping[PurePosixPath, Path]
    base_commit: str | None
    diff_base: str | None
    head_commit: str | None
    commits: tuple[str, ...]
    changed_paths: tuple[str, ...]
    diff_bytes: bytes
    attachments: Mapping[str, PurePosixPath]
    attachment_digests: Mapping[str, str]
    reflink_used: bool = False
    inspected_attachments: frozenset[str] = frozenset()
    _code_stager: _DeferredGitCode | None = field(
        default=None, repr=False, compare=False
    )

    def ensure_code(self) -> None:
        """Build and lock /code once when deferred for a GitTarget workspace."""
        if self._code_stager is not None:
            self._code_stager.ensure()


def _read_git_change(
    source: GitSource,
    max_bytes: int,
) -> tuple[tuple[str, ...], tuple[str, ...], bytes]:
    repo = source.repo
    diff_base = source.diff_base
    head_commit = source.head_commit

    log_out = run_git(
        repo.git_dir,
        "rev-list",
        "--reverse",
        "--date-order",
        "--no-commit-header",
        "--encoding=UTF-8",
        "--format=%H %s",
        head_commit,
        f"^{diff_base}",
    ).stdout
    commits = tuple(
        line for line in log_out.decode("utf-8", "replace").split("\n") if line
    )
    diff_bytes = run_git(
        repo.git_dir,
        "diff-tree",
        "-r",
        "-p",
        *_DIFF_ARGS,
        diff_base,
        head_commit,
    ).stdout
    if len(diff_bytes) > max_bytes:
        raise InputError(f"diff exceeds max_bytes {max_bytes}")
    names_raw = run_git(
        repo.git_dir,
        "diff-tree",
        "-r",
        "-z",
        "--name-only",
        "--no-renames",
        diff_base,
        head_commit,
    ).stdout
    changed = tuple(sorted(os.fsdecode(p) for p in names_raw.split(b"\0") if p))
    return commits, changed, diff_bytes


def _materialize_git_tree(
    source: GitSource,
    stage_code: Path,
    diff_bytes: bytes,
) -> bool:
    repo = source.repo
    diff_base = source.diff_base

    stage_code.mkdir(parents=True, exist_ok=True)
    dest_git = stage_code / ".git"
    run_git(
        stage_code,
        "init",
        "-q",
        "--bare",
        f"--object-format={repo.object_format}",
        "--template=",
        str(dest_git),
        safe_config=False,
    )
    for key, val in (
        ("gc.auto", "0"),
        ("core.logAllRefUpdates", "false"),
        ("core.hooksPath", "/dev/null"),
        ("core.checkStat", "minimal"),
        ("core.trustCtime", "false"),
    ):
        run_git(dest_git, "config", key, val, safe_config=False)

    reflink_used = copy_history(repo, diff_base, dest_git)
    dest_env = {"GIT_DIR": str(dest_git)}
    run_git(
        dest_git,
        "update-ref",
        "--no-deref",
        "HEAD",
        diff_base,
        extra_env=dest_env,
        safe_config=False,
    )
    run_git(
        dest_git,
        "config",
        "core.bare",
        "false",
        extra_env=dest_env,
        safe_config=False,
    )
    checkout_reflinked = sys.platform != "win32" and _checkout_reflink(
        repo, diff_base, stage_code, dest_git
    )
    if not checkout_reflinked:
        run_git(
            stage_code,
            "checkout",
            "-q",
            "-f",
            "--detach",
            diff_base,
            extra_env={**dest_env, "GIT_WORK_TREE": str(stage_code)},
        )
    reflink_used = reflink_used or checkout_reflinked
    if diff_bytes:
        run_git(
            stage_code,
            "apply",
            "--index",
            "--binary",
            "--whitespace=nowarn",
            "-",
            stdin=diff_bytes,
        )
    run_git(stage_code, "update-index", "-q", "--refresh", check=False)
    _lock_readonly(stage_code)
    return reflink_used


def _compute_input_id(
    loader: LoaderKind,
    base_commit: str | None,
    diff_base: str | None,
    head_commit: str | None,
    commits: tuple[str, ...],
    diff_or_tree_digest: bytes,
    attachment_digests: Mapping[str, str],
    inspected_attachments: frozenset[str] = frozenset(),
) -> str:
    payload: dict[str, object] = {
        "attachments": dict(sorted(attachment_digests.items())),
        "base_commit": base_commit,
        "commits": list(commits),
        "diff_base": diff_base,
        "head_commit": head_commit,
        "loader": loader,
    }
    if inspected_attachments:
        payload["inspected_attachments"] = sorted(inspected_attachments)
    header = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    h = hashlib.sha256(b"agentkit-review-input/1\n")
    h.update(len(header).to_bytes(8, "big"))
    h.update(header)
    h.update(diff_or_tree_digest)
    return h.hexdigest()


@contextlib.contextmanager
def freeze_workspace(
    resolved: ResolvedInputs,
    *,
    staging_dir: Path,
    max_bytes: int = 536_870_912,
    defer_git_code: bool = False,
    protected_paths: Iterable[Path] = (),
) -> Generator[FrozenWorkspace, None, None]:
    """Create and lock /code and /attachments/<name> mounts; clean up on exit."""
    protected_dirs = _ancestor_dir_ids((*resolved.raw_input_paths, *protected_paths))
    staging_dir.mkdir(parents=True, exist_ok=True)

    with open_stage(staging_dir, protected_dirs=protected_dirs) as stage:
        code_dir = stage / "code"
        att_dir = stage / "attachments"
        mounts: dict[PurePosixPath, Path] = {CODE_MOUNT: code_dir}
        att_mounts: dict[str, PurePosixPath] = {}
        att_digests: dict[str, str] = {}
        inspected: set[str] = set()
        code_stager: _DeferredGitCode | None = None

        if isinstance(resolved.source, GitSource):
            git_src = resolved.source
            commits, changed, diff_bytes = _read_git_change(git_src, max_bytes)
            base_commit: str | None = git_src.base_commit
            diff_base: str | None = git_src.diff_base
            head_commit: str | None = git_src.head_commit
            loader: LoaderKind = "git"
            digest_payload = diff_bytes
            code_stager = _DeferredGitCode(git_src, code_dir, diff_bytes)
            reflink_used = False
        else:
            file_list, tree_digest, reflink_used = _copy_plain_tree(
                resolved.source.real_path,
                code_dir,
                max_bytes=max_bytes,
                allow_git_skip=True,
            )
            _lock_readonly(code_dir)
            base_commit = diff_base = head_commit = None
            commits = ()
            changed = tuple(file_list)
            diff_bytes = b""
            loader = "files"
            digest_payload = tree_digest.encode("ascii")

        if resolved.attachments:
            att_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(att_dir, 0o700)
        for name, att in resolved.attachments.items():
            dst = att_dir / name
            if isinstance(att.source, Path):
                st = os.lstat(att.source)
                if stat.S_ISREG(st.st_mode):
                    if st.st_size > max_bytes:
                        raise InputError(f"attachment {name!r} exceeds max_bytes")
                    att_digest = _copy_file_reflink(
                        att.source,
                        dst,
                        max_bytes=max_bytes,
                        limit_error=f"attachment {name!r} exceeds max_bytes",
                    )
                elif stat.S_ISDIR(st.st_mode):
                    _, att_digest, _ = _copy_plain_tree(
                        att.source, dst, max_bytes=max_bytes, allow_git_skip=False
                    )
                else:
                    raise InputError(f"attachment {name!r} is not a file or folder")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = att.source.encode("utf-8")
                if len(data) > max_bytes:
                    raise InputError(f"attachment {name!r} exceeds max_bytes")
                dst.write_bytes(data)
                att_hasher = hashlib.sha256(b"F\0")
                att_hasher.update(data)
                att_digest = att_hasher.hexdigest()
            att_mounts[name] = att.mount
            att_digests[name] = att_digest
            mounts[att.mount] = dst
            if att.inspect:
                inspected.add(name)

        if att_dir.exists():
            _lock_readonly(att_dir)

        if code_stager is not None and not defer_git_code:
            code_stager.ensure()
            reflink_used = code_stager.reflink_used

        inspected_frozen = frozenset(inspected)
        input_id = _compute_input_id(
            loader,
            base_commit,
            diff_base,
            head_commit,
            commits,
            digest_payload,
            att_digests,
            inspected_frozen,
        )
        yield FrozenWorkspace(
            root=stage,
            loader=loader,
            input_id=input_id,
            mounts=MappingProxyType(mounts),
            base_commit=base_commit,
            diff_base=diff_base,
            head_commit=head_commit,
            commits=commits,
            changed_paths=changed,
            diff_bytes=diff_bytes,
            attachments=MappingProxyType(att_mounts),
            attachment_digests=MappingProxyType(att_digests),
            reflink_used=reflink_used,
            inspected_attachments=inspected_frozen,
            _code_stager=code_stager,
        )
