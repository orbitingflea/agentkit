"""Lazy importer of agentkit launcher: prompt sanitization, open_session, and run_once."""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path
from typing import Any

from agentkit.helper import Config
from agentkit.helper._config import (
    allow_read_files,
    helper_max_input_tokens,
    safe_mcp_env_val,
)
from agentkit.helper._launch import LaunchDistribution, resolve_launch

_BAD_PROMPT_RE = re.compile(r"[\x00\ud800-\udfff]")
_MIN_AGENTKIT_COMMIT = "598570c7"


def sanitize_prompt(text: str) -> str:
    return _BAD_PROMPT_RE.sub("\ufffd", text)


def _build_launch(
    h: Config, mcp: Config, cwd: Path, tools: Any
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    import agentkit.agent as aa

    d = {"HOME": str(Path.home())}
    if (xd := os.environ.get("XDG_DATA_HOME")) is not None and safe_mcp_env_val(xd):
        d["XDG_DATA_HOME"] = xd
    w = aa.HostWorkspace(cwd, False)
    s = {k: aa.McpServer(v["command"], d | v.get("env", {})) for k, v in mcp.items()}
    allow = aa.AllowlistTools(s, tools, allow_read_files(h))
    launch_kw = resolve_launch(h["launch"])
    lc = aa.LaunchConfig(**launch_kw)
    return aa, lc, w, allow, launch_kw


def resolve_max_input_tokens(
    dist: LaunchDistribution, helper_cfg: Config
) -> int | None:
    try:
        from agentkit.agent._limits import resolve_max_input_tokens as aa_resolve
    except ImportError:
        aa_resolve = None
    vals: list[int] = []
    explicit_disabled = False
    for opt in dist.options:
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
        res: int | None = exp
        if aa_resolve is not None and isinstance(model, str) and model:
            try:
                res = aa_resolve(model, exp)
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                res = exp
        if isinstance(res, int) and res > 0:
            vals.append(res)
    if vals:
        return min(vals)
    return None if explicit_disabled else helper_max_input_tokens(helper_cfg)


def _require_kwargs(target: Any, label: str, *names: str) -> None:
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    kw_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    missing = [n for n in names if n not in params or params[n].kind not in kw_kinds]
    if missing:
        raise RuntimeError(
            f"installed agentkit ({label}) does not support {', '.join(missing)}; "
            f"upgrade agentkit to commit {_MIN_AGENTKIT_COMMIT} or newer"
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
    }
    if launch_kw.get("lane") is None:
        kw["lane"] = "short"
    if old is not None and prior_context_tokens > 0:
        kw["prior_context_tokens"] = prior_context_tokens
    _require_kwargs(aa.Session, "Session", *kw)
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
    kw: dict[str, Any] = {
        "config": lc,
        "workspace": w,
        "tools": allow,
        "source": "agentkit-helper",
        "store_prompt": False,
        "system_prompt": system_prompt,
    }
    _require_kwargs(aa.run, "run", *kw)
    return aa.run(prompt, **kw)
