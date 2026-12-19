"""Freeze git or plain-path targets and attachments into read-only mounts."""

from __future__ import annotations

from agentkit.review._workspace.frozen import FrozenWorkspace, freeze_workspace
from agentkit.review._workspace.inputs import (
    GitSource,
    PathSource,
    ResolvedAttachment,
    ResolvedInputs,
    resolve_inputs,
    validate_attachment_name,
)
from agentkit.review._workspace.stage import StageBusy

__all__ = [
    "FrozenWorkspace",
    "GitSource",
    "PathSource",
    "ResolvedAttachment",
    "ResolvedInputs",
    "StageBusy",
    "freeze_workspace",
    "resolve_inputs",
    "validate_attachment_name",
]
