"""Freeze git or plain-path targets and attachments into read-only mounts."""

from __future__ import annotations

import sys

from agentkit.review._workspace.frozen import FrozenWorkspace, freeze_workspace
from agentkit.review._workspace.inputs import (
    GitSource,
    ResolvedInputs,
    resolve_inputs,
)
from agentkit.review._workspace.stage import (
    PR_REPO_STAGE_PREFIX,
    PUSH_GATE_STAGE_PREFIX,
    StageBusy,
)

if sys.platform == "win32":
    from agentkit.review._workspace.stage_windows import open_stage
else:
    from agentkit.review._workspace.stage import open_stage

__all__ = [
    "PR_REPO_STAGE_PREFIX",
    "PUSH_GATE_STAGE_PREFIX",
    "FrozenWorkspace",
    "GitSource",
    "ResolvedInputs",
    "StageBusy",
    "freeze_workspace",
    "open_stage",
    "resolve_inputs",
]
