"""Crash-safe transactional `publish()` with CAS, H1–H5 lint, and H7 conflict gate."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentkit.memory import (
    CHANNELS_DIRNAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    V3_DIRNAME,
    AgentKitMemoryError,
    ConflictError,
    GateError,
    Pool,
    ValidationError,
)
from agentkit.memory._conflicts import RedirectEntry, parse_redirects_text
from agentkit.memory._git_commit import GitCommitResult, commit_v3_snapshot
from agentkit.memory._journal import (
    build_journal_op,
    commit_and_apply_journal_locked,
    write_locked_pool,
)
from agentkit.memory._lint import snapshot_pool_v3_files
from agentkit.memory._locks import (
    ensure_real_state_dir,
    sha256_bytes,
    sha256_file_if_exists,
)
from agentkit.memory._publish_gates import (
    evaluate_conflict_gate,
    select_blocking_lint_issues,
    validate_redirects_transition,
)
from agentkit.memory._store import verify_v3_store


@dataclass(frozen=True, slots=True)
class FileOp:
    """One file create/replace/delete inside `<pool_root>/v3/`."""

    rel_path: str
    content: bytes | None
    create_only: bool = False


@dataclass(frozen=True, slots=True)
class PublishRequest:
    """Transactional write request for one pool executed via `publish()`."""

    pool: Pool
    pool_root: Path
    state_dir: Path
    ops: tuple[FileOp, ...]
    read_deps: Mapping[str, str | None] = field(default_factory=dict)
    synced_read_deps: Mapping[str, str | None] = field(default_factory=dict)
    synced_root: Path | None = None
    receipt_log: Path | None = None
    resolved_pairs: tuple[tuple[str, str], ...] = ()
    commit_message: str = ""
    allow_legacy_sources: bool = True
    auto_commit: bool = True
    auto_push: bool = False


@dataclass(frozen=True, slots=True)
class PublishResult:
    """Outcome of a transactional `publish()` call."""

    status: Literal["applied", "noop"]
    changed_paths: tuple[str, ...] = ()
    deleted_paths: tuple[str, ...] = ()
    git: GitCommitResult | None = None
    warnings: tuple[str, ...] = ()


def _validate_rel_v3_path(rel_path: str) -> str:
    if "\x00" in rel_path:
        raise ValidationError(f"publish op path contains NUL byte: {rel_path!r}")
    clean = rel_path.strip().replace("\\", "/")
    raw_parts = clean.split("/")
    if (
        not clean
        or clean.startswith("/")
        or len(raw_parts) < 2
        or raw_parts[0] != V3_DIRNAME
        or any(part in {"", ".", ".."} for part in raw_parts)
    ):
        raise ValidationError(
            f"publish op path must be a normalized relative path inside v3/: {rel_path!r}"
        )
    if len(raw_parts) == 2 and raw_parts[1] in {ITEMS_DIRNAME, CHANNELS_DIRNAME}:
        raise ValidationError(
            f"publish op path cannot target directory {clean!r}: {rel_path!r}"
        )
    return "/".join(raw_parts)


def publish(
    req: PublishRequest,
    *,
    _on_after_journal_commit: Callable[[Path], None] | None = None,
    _on_before_apply_op: Callable[[str], None] | None = None,
) -> PublishResult:
    """Execute one crash-safe transactional write on `req.pool` under `apply-<pool>.lock`."""
    if req.synced_read_deps:
        if req.pool is not Pool.LOCAL:
            raise ValidationError(
                "synced_read_deps is only valid for local pool publishes"
            )
        if req.synced_root is None:
            raise ValidationError(
                "synced_root is required when synced_read_deps is provided"
            )

    real_state = ensure_real_state_dir(req.state_dir)
    need_synced_sh = req.pool is Pool.LOCAL and req.synced_root is not None

    changed_paths: list[str] = []
    deleted_paths: list[str] = []

    with write_locked_pool(real_state, req.pool, lock_synced_sh=need_synced_sh):
        verify_v3_store(req.pool_root, req.pool)

        synced_files: dict[str, bytes] = {}
        synced_live_revs: dict[str, str] = {}
        synced_redirects: dict[str, RedirectEntry] = {}
        synced_loaded = False
        if need_synced_sh and req.synced_root is not None:
            for s_rel, expected_sha in req.synced_read_deps.items():
                clean_s = _validate_rel_v3_path(s_rel)
                actual_sha = sha256_file_if_exists(req.synced_root / clean_s)
                if actual_sha != expected_sha:
                    raise ConflictError(
                        f"synced CAS mismatch on {clean_s}: expected {expected_sha!r}, got {actual_sha!r}"
                    )
            s_files, s_fs_issues = snapshot_pool_v3_files(req.synced_root, Pool.SYNCED)
            synced_files = s_files
            try:
                verify_v3_store(req.synced_root, Pool.SYNCED)
                synced_loaded = not s_fs_issues
            except (AgentKitMemoryError, OSError):
                synced_loaded = False
            prefix = f"{V3_DIRNAME}/{ITEMS_DIRNAME}/"
            for rel, data in s_files.items():
                if rel.startswith(prefix) and rel.endswith(".md"):
                    iid = Path(rel).stem
                    synced_live_revs[iid] = sha256_bytes(data) or ""
            s_redir_raw = s_files.get(f"{V3_DIRNAME}/{REDIRECTS_FILENAME}")
            if s_redir_raw is not None:
                try:
                    synced_redirects = {
                        e.old_id: e
                        for e in parse_redirects_text(
                            s_redir_raw.decode("utf-8"), pool=Pool.SYNCED
                        )
                    }
                except (UnicodeDecodeError, ValidationError):
                    synced_redirects = {}
                    synced_loaded = False

        for rel, expected_sha in req.read_deps.items():
            clean_rel = _validate_rel_v3_path(rel)
            actual_sha = sha256_file_if_exists(req.pool_root / clean_rel)
            if actual_sha != expected_sha:
                raise ConflictError(
                    f"CAS mismatch on {clean_rel}: expected {expected_sha!r}, got {actual_sha!r}"
                )

        before_files, fs_issues = snapshot_pool_v3_files(req.pool_root, req.pool)
        if fs_issues:
            raise GateError(
                "store filesystem hazard(s): "
                + "; ".join(f"{i.file}: {i.message}" for i in fs_issues)
            )

        after_files: dict[str, bytes] = dict(before_files)
        journal_ops: list[dict[str, Any]] = []
        seen_op_paths: set[str] = set()
        for op in req.ops:
            clean_rel = _validate_rel_v3_path(op.rel_path)
            if clean_rel in seen_op_paths:
                raise ValidationError(f"duplicate publish op path: {clean_rel}")
            seen_op_paths.add(clean_rel)
            old_bytes = before_files.get(clean_rel)
            old_sha = sha256_bytes(old_bytes)
            if op.create_only and old_sha is not None:
                raise ConflictError(f"create_only target already exists: {clean_rel}")
            new_sha = sha256_bytes(op.content)
            if old_sha == new_sha:
                continue
            if op.content is None:
                after_files.pop(clean_rel, None)
                deleted_paths.append(clean_rel)
            else:
                after_files[clean_rel] = op.content
                changed_paths.append(clean_rel)
            journal_ops.append(
                build_journal_op(
                    clean_rel,
                    old_sha256=old_sha,
                    content=op.content,
                    create_only=op.create_only,
                )
            )

        if not journal_ops:
            return PublishResult(status="noop")

        lint_issues = select_blocking_lint_issues(
            pool=req.pool,
            before_files=before_files,
            after_files=after_files,
            touched_rels=(*changed_paths, *deleted_paths),
            allow_legacy_sources=req.allow_legacy_sources,
        )
        if lint_issues:
            detail = "; ".join(f"{i.file}: {i.message}" for i in lint_issues[:5])
            raise GateError(
                f"H1–H5 post-op lint failed ({len(lint_issues)} issues): {detail}"
            )

        validate_redirects_transition(req.pool, before_files, after_files)

        evaluate_conflict_gate(
            pool=req.pool,
            before_files=before_files,
            after_files=after_files,
            synced_live_revs=synced_live_revs,
            synced_redirects=synced_redirects,
            receipt_log=req.receipt_log,
            resolved_pairs=req.resolved_pairs,
            synced_files=synced_files,
            synced_loaded=synced_loaded,
        )

        commit_and_apply_journal_locked(
            state_dir=real_state,
            pool=req.pool,
            pool_root=req.pool_root,
            ops=journal_ops,
            on_after_journal_commit=_on_after_journal_commit,
            on_before_apply_op=_on_before_apply_op,
        )

    git_res: GitCommitResult | None = None
    warnings: list[str] = []
    if req.auto_commit:
        git_res = commit_v3_snapshot(
            req.pool_root,
            req.pool,
            state_dir=real_state,
            message=req.commit_message,
            auto_push=req.auto_push,
        )
        warnings.extend(git_res.warnings)

    return PublishResult(
        status="applied",
        changed_paths=tuple(sorted(changed_paths)),
        deleted_paths=tuple(sorted(deleted_paths)),
        git=git_res,
        warnings=tuple(warnings),
    )
