# run() entrypoint and Session re-export for agentkit.

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

from agentkit.agent._errors import ConfigError
from agentkit.agent._host import run_host
from agentkit.agent._limits import check_input_limit
from agentkit.agent._sandbox import run_sandboxed
from agentkit.agent._scrub import SecretScrubber
from agentkit.agent._session import Session
from agentkit.agent._store import DEFAULT_LEDGER, _Default
from agentkit.agent._turn import (
    call_custom,
    check_common,
    check_system_prompt,
    prepare_env,
    record_and_save,
    tools_kind,
)
from agentkit.agent._types import (
    FULL_TOOLS,
    CallResult,
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    LaunchLane,
    OneShotRequest,
    SandboxWorkspace,
    Tools,
    Workspace,
    WorkspaceKind,
    _check_name,
    check_tags,
)

__all__ = ["Session", "run"]


def run(
    prompt: str,
    *,
    config: LaunchConfig,
    workspace: Workspace,
    tools: Tools = FULL_TOOLS,
    source: str = "agentkit",
    tags: Mapping[str, str] | None = None,
    ledger_path: Path | Literal[_Default.LEDGER] | None = DEFAULT_LEDGER,
    scrubber: SecretScrubber | None = None,
    store_prompt: bool = True,
    system_prompt: str | None = None,
    lane: LaunchLane | None = None,
) -> CallResult:
    """Run one stateless turn on a sandbox or host workspace and save unless ``ledger_path=None``."""
    _check_name(prompt, "prompt", empty_ok=True)
    check_common(config, tools, ledger_path, scrubber, store_prompt)
    if lane is not None:
        config = replace(config, lane=lane)
    if not isinstance(workspace, (SandboxWorkspace, HostWorkspace)):
        raise ConfigError("workspace must be a SandboxWorkspace or HostWorkspace")
    check_system_prompt(system_prompt, config.runner)
    _check_name(source, "source")
    frozen_tags = check_tags({} if tags is None else tags, "tags")
    scrub = scrubber if scrubber is not None else SecretScrubber()
    prepare_env(config, scrub)
    call_id = uuid.uuid4().hex
    req = OneShotRequest(
        call_id,
        config,
        workspace,
        tools,
        prompt,
        float(config.timeout_seconds),
        system_prompt=system_prompt,
    )
    started = time.monotonic()
    runner = config.runner
    blocked = check_input_limit(
        config.model,
        config.max_input_tokens,
        prompt,
        system_prompt=system_prompt,
        tools=tools,
        include_cli_overhead=not isinstance(runner, CustomRunner),
        home_isolated=isinstance(workspace, SandboxWorkspace)
        and not isinstance(runner, CustomRunner),
    )
    if blocked is not None:
        result = blocked
    elif isinstance(runner, CustomRunner):
        result = call_custom(runner, req, scrub)
    elif isinstance(workspace, HostWorkspace):
        result = run_host(req)
    else:
        result = run_sandboxed(req)
    elapsed = int((time.monotonic() - started) * 1000)
    kind: WorkspaceKind = "host" if isinstance(workspace, HostWorkspace) else "sandbox"
    return record_and_save(
        call_id=call_id,
        prompt=prompt,
        config=config,
        workspace_kind=kind,
        tools_kind=tools_kind(tools),
        source=source,
        tags=frozen_tags,
        ledger_path=ledger_path,
        scrub=scrub,
        result=result,
        elapsed=elapsed,
        usage=result.usage,
        sid=result.native_session_id,
        store_prompt=store_prompt,
    )
