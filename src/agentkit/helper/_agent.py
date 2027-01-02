"""Lazy importer of agentkit launcher: prompt sanitization, open_session, and run_once."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentkit.helper import Config
from agentkit.helper._config import allow_read_files, helper_max_input_tokens
from agentkit.helper._launch import LaunchDistribution

_BAD_PROMPT_RE = re.compile(r"[\x00\ud800-\udfff]")


def sanitize_prompt(text: str) -> str:
    return _BAD_PROMPT_RE.sub("\ufffd", text)


def _build_launch(
    h: Config, mcp: Config, cwd: Path, tools: Any
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    from agentkit import agent as aa

    d = {"HOME": str(Path.home())}
    w = aa.HostWorkspace(cwd, False)
    s = {k: aa.McpServer(v["command"], d | v.get("env", {})) for k, v in mcp.items()}
    allow = aa.AllowlistTools(s, tools, allow_read_files(h))
    launch_kw = dict(h["launch"])
    lc = aa.LaunchConfig(**launch_kw)
    return aa, lc, w, allow, launch_kw


def resolve_max_input_tokens(
    dist: LaunchDistribution, helper_cfg: Config
) -> int | None:
    from agentkit.agent._limits import resolve_max_input_tokens as aa_resolve

    vals: list[int] = []
    explicit_disabled = False
    for opt in dist:
        if opt.weight <= 0.0:
            continue
        raw, model = opt.config.get("max_input_tokens"), opt.config.get("model")
        exp = (
            raw
            if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw < 2**63
            else None
        )
        if exp == 0:
            explicit_disabled = True
            continue
        res = aa_resolve(model, exp) if isinstance(model, str) and model else exp
        if isinstance(res, int) and res > 0:
            vals.append(res)
    if vals:
        return min(vals)
    return None if explicit_disabled else helper_max_input_tokens(helper_cfg)


def resolve_prompt_overhead_tokens(
    dist: LaunchDistribution,
    helper_cfg: Config,
    tools: Sequence[str] = (),
) -> int:
    """Return the worst-case launcher overhead tokens for any positive-weight option."""
    from agentkit.agent import _limits as aa_limits

    cli_overhead = getattr(aa_limits, "CLI_OVERHEAD_TOKENS", 4_000)
    sys_overhead = getattr(aa_limits, "CUSTOM_SYSTEM_PROMPT_OVERHEAD_TOKENS", 1_000)
    readonly_overhead = getattr(aa_limits, "ALLOWLIST_READONLY_OVERHEAD_TOKENS", 4_000)
    mcp_overhead = getattr(aa_limits, "ALLOWLIST_MCP_TOOL_OVERHEAD_TOKENS", 500)
    extra = (
        readonly_overhead if allow_read_files(helper_cfg) else 0
    ) + mcp_overhead * len(tools)
    overheads: list[int] = []
    for opt in dist:
        if opt.weight <= 0.0:
            continue
        runner = opt.config.get("runner")
        if runner in ("codex", "agy"):
            overheads.append(cli_overhead + 2 + extra)
        elif isinstance(runner, str):
            overheads.append(sys_overhead + extra)
        else:
            overheads.append(0)
    return max(overheads, default=0)


def open_session(
    h: Config,
    mcp: Config,
    cwd: Path,
    tools: Any,
    old: Any,
    *,
    prior_context_tokens: int = 0,
) -> Any:
    aa, lc, w, allow, launch_kw = _build_launch(h, mcp, cwd, tools)
    kw: dict[str, Any] = {
        "resume_id": old,
        "source": "agentkit-helper",
        "store_prompt": False,
        "expire_idle": True,
    }
    if launch_kw.get("lane") is None:
        kw["lane"] = "short"
    if old is not None and prior_context_tokens > 0:
        kw["prior_context_tokens"] = prior_context_tokens
    return aa.Session(lc, w, allow, **kw)


def run_once(
    h: Config,
    mcp: Config,
    cwd: Path,
    tools: Any,
    prompt: str,
    *,
    system_prompt: str | None = None,
) -> Any:
    aa, lc, w, allow, _ = _build_launch(h, mcp, cwd, tools)
    return aa.run(
        prompt,
        config=lc,
        workspace=w,
        tools=allow,
        source="agentkit-helper",
        store_prompt=False,
        system_prompt=system_prompt,
    )
