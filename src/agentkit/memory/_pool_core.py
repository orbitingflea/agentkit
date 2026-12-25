"""Decisions of shared memory pool sync, made by the proved program in `memory-pool-sync/`."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from shutil import which as _which
from subprocess import PIPE as _PIPE
from subprocess import Popen as _Popen
from urllib.parse import quote, unquote

from agentkit.memory import V3_DIRNAME, AgentKitMemoryError

PROGRAM = "agentkit-memory-pool-sync"
COPY_MARKER = ".read-only-copy"

_ACCESS_DECISIONS = frozenset(
    {
        "init_owned",
        "fetch_copy",
        "append_local",
        "queue_and_sync",
        "allow_owned",
        "run_sync",
        "allow_owner_update",
        "noop",
        "deny_already_owned",
        "deny_copy_without_url",
        "deny_read_only_copy",
        "deny_not_initialized",
    }
)
_SERVE_DECISIONS = frozenset(
    {
        "serve",
        "deny_read_only_copy",
        "deny_store_invalid",
        "deny_fs_hazard",
        "deny_pool_invalid",
    }
)
_COPY_UPDATE_DECISIONS = frozenset(
    {
        "commit_journal",
        "noop",
        "deny_already_owned",
        "deny_copy_without_url",
        "deny_fs_hazard",
        "deny_invalid_path",
    }
)
_INGEST_DECISIONS = frozenset(
    {
        "append_and_write_receipt",
        "write_receipt_and_accept",
        "upgrade_receipt_and_accept",
        "accept_already_received",
        "reject_id_collision",
        "reject_corrupt_receipt",
    }
)
_MISSING_SOURCE_DECISIONS = frozenset({"delete_unstored", "keep_unverified"})


def _program() -> str:
    program = os.environ.get("AGENTKIT_MEMORY_POOL_SYNC_BIN") or _which(PROGRAM)
    if not program:
        raise AgentKitMemoryError(f"{PROGRAM} is not installed")
    return program


def _flag(value: bool) -> str:
    return "1" if value else "0"


def _ask(fields: Sequence[str]) -> list[str]:
    question = ("\t".join(fields) + "\n").encode("utf-8")
    try:
        with _Popen([_program()], stdin=_PIPE, stdout=_PIPE, stderr=_PIPE) as proc:
            stdout, stderr = proc.communicate(question)
            returncode = proc.returncode
    except OSError as exc:
        raise AgentKitMemoryError(f"could not run {PROGRAM}: {exc}") from exc
    if returncode != 0:
        detail = (stderr or b"").decode(errors="replace").strip()
        raise AgentKitMemoryError(f"{PROGRAM} failed with {returncode}: {detail}")
    return (stdout or b"").decode("utf-8").removesuffix("\n").split("\t")


def _expect_tag(answer: Sequence[str], allowed: frozenset[str]) -> str:
    if len(answer) == 1 and answer[0] in allowed:
        return answer[0]
    raise AgentKitMemoryError(f"unknown answer from {PROGRAM}: {list(answer)}")


def pool_disk_state(pool_root: Path | None) -> str:
    """Inspect whether `pool_root` is `copy`, `owned`, or `empty` on disk."""
    if pool_root is None:
        return "empty"
    if (pool_root / COPY_MARKER).is_file():
        return "copy"
    if (pool_root / V3_DIRNAME).exists():
        return "owned"
    return "empty"


def resolve_synced_url(
    effective_synced: Path | None,
    configured_synced: Path | None,
    configured_url: str | None,
) -> str | None:
    """Keep `configured_url` iff `effective_synced` resolves to `configured_synced`."""
    eff = (
        quote(os.path.realpath(effective_synced), safe="/:")
        if effective_synced is not None
        else ""
    )
    cfg = (
        quote(os.path.realpath(configured_synced), safe="/:")
        if configured_synced is not None
        else ""
    )
    url = quote(configured_url, safe="/:") if configured_url else ""
    answer = _ask(("resolve_url", eff, cfg, url))
    if answer == ["none"]:
        return None
    if len(answer) == 2 and answer[0] == "url":
        return unquote(answer[1])
    raise AgentKitMemoryError(f"unknown answer from {PROGRAM}: {answer}")


def decide_access(pool_root: Path | None, *, has_url: bool, action: str) -> str:
    """Return the proved pool-role decision for `action` on `pool_root`."""
    answer = _ask(("access", pool_disk_state(pool_root), _flag(has_url), action))
    return _expect_tag(answer, _ACCESS_DECISIONS)


def decide_serve(
    pool_root: Path,
    *,
    store_valid: bool,
    has_fs_issues: bool,
    has_lint_issues: bool,
) -> str:
    """Return the proved owner snapshot-serving decision for `pool_root`."""
    answer = _ask(
        (
            "serve",
            pool_disk_state(pool_root),
            _flag(store_valid),
            _flag(has_fs_issues),
            _flag(has_lint_issues),
        )
    )
    return _expect_tag(answer, _SERVE_DECISIONS)


def decide_copy_update(
    pool_root: Path,
    *,
    has_url: bool,
    has_fs_issues: bool,
    paths_valid: bool,
    has_changes: bool,
) -> str:
    """Return the proved copy journal-update decision for `pool_root`."""
    answer = _ask(
        (
            "copy_update",
            pool_disk_state(pool_root),
            _flag(has_url),
            _flag(has_fs_issues),
            _flag(paths_valid),
            _flag(has_changes),
        )
    )
    return _expect_tag(answer, _COPY_UPDATE_DECISIONS)


def decide_ingest(
    *,
    receipt_kind: str,
    receipt_sha256: str,
    item_state: str,
    incoming_sha256: str,
) -> str:
    """Return the proved owner card-ingest decision."""
    answer = _ask(("ingest", receipt_kind, receipt_sha256, item_state, incoming_sha256))
    return _expect_tag(answer, _INGEST_DECISIONS)


def decide_missing_source(
    *,
    receipt_kind: str,
    all_not_in_store: bool,
    all_refs_covered: bool,
) -> str:
    """Return the proved missing-source deletion decision."""
    answer = _ask(
        (
            "missing_source",
            receipt_kind,
            _flag(all_not_in_store),
            _flag(all_refs_covered),
        )
    )
    return _expect_tag(answer, _MISSING_SOURCE_DECISIONS)
