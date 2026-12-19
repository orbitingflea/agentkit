# Pre-flight input-token estimation and per-model cap resolution (stdlib only).

from __future__ import annotations

import fnmatch
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

from agentkit.agent._types import (
    FULL_TOOLS,
    AllowlistTools,
    RunnerResult,
    TokenUsage,
    Tools,
)

DEFAULT_MODEL_MAX_INPUT_TOKENS: Final[Mapping[str, int]] = MappingProxyType(
    {"claude-haiku-*": 95_000}
)
FULL_TOOLS_OVERHEAD_TOKENS: Final[int] = 24_000
FULL_TOOLS_SYSTEM_PROMPT_OVERHEAD_TOKENS: Final[int] = 21_000
CLI_OVERHEAD_TOKENS: Final[int] = 4_000
CUSTOM_SYSTEM_PROMPT_OVERHEAD_TOKENS: Final[int] = 1_000
ALLOWLIST_READONLY_OVERHEAD_TOKENS: Final[int] = 4_000
ALLOWLIST_MCP_TOOL_OVERHEAD_TOKENS: Final[int] = 500

_log = logging.getLogger("agentkit")


def default_host_config_path() -> Path | None:
    """Return ``~/.agentkit/config.json``, or None when the home folder cannot be resolved."""
    try:
        return Path.home() / ".agentkit" / "config.json"
    except RuntimeError:
        return None


def _load_model_max_input_tokens(config_path: Path | None = None) -> dict[str, int]:
    path = default_host_config_path() if config_path is None else config_path
    if path is None:
        return {}
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError) as exc:
        _log.warning("cannot read %s: %s", path, exc)
        return {}
    try:
        data: object = json.loads(raw_text)
    except (ValueError, RecursionError) as exc:
        _log.warning("invalid JSON in %s: %s", path, exc)
        return {}
    if not isinstance(data, dict):
        _log.warning("ignoring %s: root must be a JSON object", path)
        return {}
    raw_map = data.get("modelMaxInputTokens")
    if raw_map is None:
        return {}
    if not isinstance(raw_map, dict):
        _log.warning("ignoring modelMaxInputTokens in %s: must be a JSON object", path)
        return {}
    limits: dict[str, int] = {}
    for pattern, value in raw_map.items():
        if not isinstance(pattern, str) or not pattern:
            _log.warning(
                "ignoring modelMaxInputTokens key %r in %s: must be non-empty string",
                pattern,
                path,
            )
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < 2**63
        ):
            _log.warning(
                "ignoring modelMaxInputTokens[%r] in %s: must be int in [0, 2**63)",
                pattern,
                path,
            )
            continue
        limits[pattern] = value
    return limits


def _pattern_specificity(pattern: str) -> tuple[bool, int, int]:
    has_glob = False
    literal = 0
    tokens = 0
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch in "*?":
            has_glob = True
            tokens += 1
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] == "!":
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            close = pattern.find("]", j)
            if close != -1:
                has_glob = True
                tokens += 1
                i = close + 1
            else:
                literal += 1
                tokens += 1
                i += 1
        else:
            literal += 1
            tokens += 1
            i += 1
    return (not has_glob, literal, tokens)


def _match_glob_limit(model: str, table: Mapping[str, int]) -> int | None:
    lowered = model.lower()
    best_rank: tuple[bool, int, int] | None = None
    best_limit: int | None = None
    for pattern, limit in table.items():
        if not fnmatch.fnmatchcase(lowered, pattern.lower()):
            continue
        rank = _pattern_specificity(pattern)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_limit = limit
        elif (
            rank == best_rank
            and best_limit is not None
            and limit > 0
            and (best_limit == 0 or limit < best_limit)
        ):
            best_limit = limit
    return best_limit


def resolve_max_input_tokens(
    model: str,
    explicit: int | None,
    *,
    config_path: Path | None = None,
) -> int | None:
    """Resolve effective input-token cap: explicit -> host config -> built-in default -> None."""
    if explicit is not None:
        return None if explicit == 0 else explicit
    host_match = _match_glob_limit(model, _load_model_max_input_tokens(config_path))
    if host_match is not None:
        return None if host_match == 0 else host_match
    default_match = _match_glob_limit(model, DEFAULT_MODEL_MAX_INPUT_TOKENS)
    if default_match is not None:
        return None if default_match == 0 else default_match
    return None


def estimate_text_tokens(text: str) -> int:
    """Conservatively estimate BPE tokens for text using stdlib only.

    ASCII text is estimated at ceil(chars * 3 / 5) (0.60 tok/char, covering
    dense hex, JSON, code, and catalogs); non-ASCII text is estimated at
    ceil(utf8_bytes * 2 / 3) (~1.33/char Latin, 2.0/char CJK, 2.67/char emoji).
    """
    if not text:
        return 0
    if text.isascii():
        return (len(text) * 3 + 4) // 5
    ascii_chars = len(text.encode("ascii", "ignore"))
    non_ascii_bytes = len(text.encode("utf-8", "replace")) - ascii_chars
    return (ascii_chars * 3 + 4) // 5 + (non_ascii_bytes * 2 + 2) // 3


def _turn_overhead_tokens(tools: Tools, *, has_system_prompt: bool) -> int:
    if isinstance(tools, AllowlistTools):
        base = (
            CUSTOM_SYSTEM_PROMPT_OVERHEAD_TOKENS
            if has_system_prompt
            else CLI_OVERHEAD_TOKENS
        )
        if tools.allow_readonly_builtins:
            base += ALLOWLIST_READONLY_OVERHEAD_TOKENS
        return base + ALLOWLIST_MCP_TOOL_OVERHEAD_TOKENS * len(tools.allowed_mcp_tools)
    return (
        FULL_TOOLS_SYSTEM_PROMPT_OVERHEAD_TOKENS
        if has_system_prompt
        else FULL_TOOLS_OVERHEAD_TOKENS
    )


def estimate_input_tokens(
    prompt: str,
    *,
    system_prompt: str | None = None,
    prior_context_tokens: int = 0,
    tools: Tools = FULL_TOOLS,
    include_cli_overhead: bool = True,
) -> int:
    """Estimate total input tokens for a turn, adding CLI/tool overhead or prior session context."""
    prompt_tokens = estimate_text_tokens(prompt)
    if prior_context_tokens > 0:
        return prior_context_tokens + prompt_tokens
    overhead = (
        _turn_overhead_tokens(tools, has_system_prompt=system_prompt is not None)
        if include_cli_overhead
        else 0
    )
    if system_prompt is not None:
        return prompt_tokens + estimate_text_tokens(system_prompt) + overhead
    return prompt_tokens + overhead


def next_context_tokens(
    prev_context_tokens: int | None,
    usage: TokenUsage,
    *,
    prompt: str,
    reply: str | None,
    system_prompt: str | None = None,
    tools: Tools = FULL_TOOLS,
    include_cli_overhead: bool = True,
) -> int | None:
    """Return updated session context-token estimate after a successful turn."""
    if usage.context_tokens is not None and usage.context_tokens > 0:
        return usage.context_tokens
    reply_tokens = estimate_text_tokens(reply or "")
    if usage.input_tokens is not None and usage.cache_read_tokens is not None:
        new_input = usage.input_tokens + (usage.cache_write_tokens or 0)
        delta_total = new_input + usage.cache_read_tokens
        if delta_total > 0:
            if prev_context_tokens is not None and prev_context_tokens > 0:
                base = prev_context_tokens
            else:
                base = estimate_input_tokens(
                    "",
                    system_prompt=system_prompt,
                    tools=tools,
                    include_cli_overhead=include_cli_overhead,
                )
            turn_input = min(base + new_input, delta_total) if base > 0 else delta_total
            return turn_input + reply_tokens
    fallback = (
        estimate_input_tokens(
            prompt,
            system_prompt=system_prompt,
            prior_context_tokens=prev_context_tokens or 0,
            tools=tools,
            include_cli_overhead=include_cli_overhead,
        )
        + reply_tokens
    )
    return fallback if fallback > 0 else prev_context_tokens


def check_input_limit(
    model: str,
    explicit_max: int | None,
    prompt: str,
    *,
    system_prompt: str | None = None,
    prior_context_tokens: int = 0,
    tools: Tools = FULL_TOOLS,
    include_cli_overhead: bool = True,
    home_isolated: bool = False,
    config_path: Path | None = None,
) -> RunnerResult | None:
    """Return an ``input_too_large`` RunnerResult when estimated input exceeds the resolved cap."""
    limit = resolve_max_input_tokens(model, explicit_max, config_path=config_path)
    if limit is None:
        return None
    estimated = estimate_input_tokens(
        prompt,
        system_prompt=system_prompt,
        prior_context_tokens=prior_context_tokens,
        tools=tools,
        include_cli_overhead=include_cli_overhead,
    )
    if estimated <= limit:
        return None
    return RunnerResult(
        error_kind="input_too_large",
        error_message=(
            f"estimated input tokens ({estimated}) exceed max_input_tokens ({limit})"
            f" for model {model}"
        ),
        home_isolated=home_isolated,
    )
