"""Runtime constants, helper/concurrency config validation, and MCP env wiring."""

from __future__ import annotations

import logging
import os
from typing import Any

from agentkit.helper import Config

IDLE_S = 3300
MAX_TURNS = 20
MAX_CONTEXT = 150_000
RETRY_S = 60
MAX_TRIES = 3
BATCH_TTL_S = 3300
DEAD_PRUNE_S = 7 * 86400
TMP_PRUNE_S = 3600
IDLE_STATE_PRUNE_S = 30 * 86400
DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_MAX_ROUNDS = 1
DEFAULT_REQUEST_PARALLELISM = 1


def _warn_invalid(field: str, raw: Any, default: int) -> int:
    try:
        shown = repr(raw)[:100]
    except ValueError:
        shown = f"<{type(raw).__name__}>"
    logging.getLogger(__name__).warning(
        "invalid %s %s; falling back to %d", field, shown, default
    )
    return default


def allow_read_files(h: Config) -> bool:
    if h.get("workspace") != "transcript":
        return False
    return True if "read_files" not in h else h["read_files"] is True


def _positive_int(helper_cfg: Config, field: str, default: int) -> int:
    raw = helper_cfg.get(field)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 < raw < 2**63:
        return _warn_invalid(field, raw, default)
    return raw


def helper_max_context(helper_cfg: Config, default: int = MAX_CONTEXT) -> int:
    return _positive_int(helper_cfg, "max_context", default)


def helper_max_rounds(helper_cfg: Config, default: int = DEFAULT_MAX_ROUNDS) -> int:
    return _positive_int(helper_cfg, "max_rounds", default)


def helper_request_parallelism(
    helper_cfg: Config, default: int = DEFAULT_REQUEST_PARALLELISM
) -> int:
    return _positive_int(helper_cfg, "request_parallelism", default)


def helper_max_input_tokens(helper_cfg: Config) -> int | None:
    raw = helper_cfg.get("max_input_tokens")
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 < raw < 2**63:
        return raw
    return None


def max_concurrency(conf: Config) -> int:
    raw = conf.get("max_concurrency")
    if raw is None:
        return DEFAULT_MAX_CONCURRENCY
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return _warn_invalid("max_concurrency", raw, DEFAULT_MAX_CONCURRENCY)
    return raw


def valid_env_name(name: object) -> bool:
    if not isinstance(name, str) or not name or "=" in name or "\x00" in name:
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def safe_mcp_env_val(val: str) -> bool:
    if "\x00" in val or "${" in val:
        return False
    try:
        val.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def forward_env_names(conf: Config) -> tuple[str, ...]:
    raw = conf.get("forward_env")
    if not isinstance(raw, list):
        return ()
    return tuple(dict.fromkeys(k for k in raw if valid_env_name(k)))


def effective_mcp(conf: Config) -> Config:
    mcp = conf.get("mcp", {})
    if not mcp:
        return mcp
    extra = {
        k: v
        for k in dict.fromkeys(("XDG_DATA_HOME", *forward_env_names(conf)))
        if (v := os.environ.get(k)) is not None and safe_mcp_env_val(v)
    }
    if not extra:
        return mcp
    return {
        name: {**row, "env": extra | row.get("env", {})} for name, row in mcp.items()
    }
