"""Lazy importer of agentkit launcher: prompt sanitization, open_session, and run_once."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.helper import Config, LaunchBudget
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


def _option_max_input_tokens(
    opt_config: Mapping[str, Any],
    aa_resolve: Callable[[str, int | None], int | None],
) -> tuple[int | None, bool]:
    raw, model = opt_config.get("max_input_tokens"), opt_config.get("model")
    exp = (
        raw
        if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw < 2**63
        else None
    )
    if exp == 0:
        return None, True
    res = aa_resolve(model, exp) if isinstance(model, str) and model else exp
    return (res if isinstance(res, int) and res > 0 else None), False


def resolve_max_input_tokens(
    dist: LaunchDistribution, helper_cfg: Config
) -> int | None:
    from agentkit.agent._limits import resolve_max_input_tokens as aa_resolve

    vals: list[int] = []
    explicit_disabled = False
    for opt in dist:
        if opt.weight <= 0.0:
            continue
        res, disabled = _option_max_input_tokens(opt.config, aa_resolve)
        if disabled:
            explicit_disabled = True
        elif res is not None:
            vals.append(res)
    if vals:
        return min(vals)
    return None if explicit_disabled else helper_max_input_tokens(helper_cfg)


def resolve_prompt_budget(
    dist: LaunchDistribution,
    helper_cfg: Config,
    tools: Sequence[str] = (),
) -> LaunchBudget:
    """Return worst-case available prompt tokens across positive-weight launch options."""
    from agentkit.agent import _limits as aa_limits

    aa_resolve = aa_limits.resolve_max_input_tokens
    cli_overhead = getattr(aa_limits, "CLI_OVERHEAD_TOKENS", 4_000)
    sys_overhead = getattr(aa_limits, "CUSTOM_SYSTEM_PROMPT_OVERHEAD_TOKENS", 1_000)
    readonly_overhead = getattr(aa_limits, "ALLOWLIST_READONLY_OVERHEAD_TOKENS", 4_000)
    mcp_overhead = getattr(aa_limits, "ALLOWLIST_MCP_TOOL_OVERHEAD_TOKENS", 500)
    extra = (
        readonly_overhead if allow_read_files(helper_cfg) else 0
    ) + mcp_overhead * len(tools)

    active: list[tuple[Mapping[str, Any], int | None]] = []
    any_limit = False
    explicit_disabled = False
    for opt in dist:
        if opt.weight <= 0.0:
            continue
        res, disabled = _option_max_input_tokens(opt.config, aa_resolve)
        if disabled:
            explicit_disabled = True
        elif res is not None:
            any_limit = True
        active.append((opt.config, res))

    fallback = (
        None if any_limit or explicit_disabled else helper_max_input_tokens(helper_cfg)
    )
    with_sys: list[int] = []
    without_sys: list[int] = []
    for cfg, limit in active:
        eff_limit = fallback if limit is None else limit
        if eff_limit is None:
            continue
        runner = cfg.get("runner")
        if runner in ("codex", "agy"):
            with_sys_oh = cli_overhead + 2 + extra
            without_sys_oh = cli_overhead + extra
        elif isinstance(runner, str):
            with_sys_oh = sys_overhead + extra
            without_sys_oh = cli_overhead + extra
        else:
            with_sys_oh = 0
            without_sys_oh = 0
        with_sys.append(max(0, eff_limit - with_sys_oh))
        without_sys.append(max(0, eff_limit - without_sys_oh))
    return LaunchBudget(
        with_system_prompt=min(with_sys) if with_sys else None,
        without_system_prompt=min(without_sys) if without_sys else None,
    )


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
