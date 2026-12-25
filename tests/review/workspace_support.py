"""Freeze an unresolved target, as most workspace tests need."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from pathlib import Path

from agentkit.review import AttachmentInput, ReviewTarget
from agentkit.review import _workspace as workspace


def freeze_workspace(
    target: ReviewTarget,
    attachments: Mapping[str, AttachmentInput] | None = None,
    *,
    staging_dir: Path,
    max_bytes: int = 536_870_912,
) -> AbstractContextManager[workspace.FrozenWorkspace]:
    resolved = workspace.resolve_inputs(target, attachments or {})
    return workspace.freeze_workspace(
        resolved, staging_dir=staging_dir, max_bytes=max_bytes
    )
