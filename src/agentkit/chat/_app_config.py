"""Shared JSON config loading and section parsers for CLI entry points."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from agentkit.chat._validate import check_seconds, positive_int
from agentkit.chat._validate import command as validate_command
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig

T3_ATTACH_KEYS = frozenset({"base_url", "timeout"})
T3_SPAWN_REQUIRED_KEYS = ("base_url", "project_id", "provider", "model")
T3_SPAWN_KEYS = frozenset(
    {
        *T3_SPAWN_REQUIRED_KEYS,
        "model_options",
        "runtime_mode",
        "interaction_mode",
        "title_prefix",
        "timeout",
        "tags",
    }
)
AUTOTITLE_BASE_KEYS = frozenset(
    {
        "command",
        "milestones",
        "quiet_seconds",
        "interval",
        "timeout",
        "max_title_chars",
    }
)
AUTOTITLE_KEYS = AUTOTITLE_BASE_KEYS | frozenset({"title_hold"})
STATUS_FEED_KEYS = frozenset(
    {"command", "startup_timeout", "restart_delay", "max_restart_delay"}
)
TASKBOARD_KEYS = frozenset({"command", "command_name", "timeout", "page_size"})
_VOICE_INT_KEYS = frozenset({"sample_rate", "frame_ms"})
_VOICE_ZERO_KEYS = frozenset({"pre_roll_s", "early_chunk_s"})

_TASKBOARD_COMMAND_NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")

__all__ = [
    "AUTOTITLE_BASE_KEYS",
    "AUTOTITLE_KEYS",
    "STATUS_FEED_KEYS",
    "T3_ATTACH_KEYS",
    "T3_SPAWN_KEYS",
    "T3_SPAWN_REQUIRED_KEYS",
    "TASKBOARD_KEYS",
    "load_object",
    "parse_autotitle",
    "parse_status_feed",
    "parse_t3code",
    "parse_taskboard",
    "parse_voice",
    "reject_unknown_keys",
    "require_path",
]


def load_object(path: str | Path) -> dict[str, Any]:
    """Read `path` as UTF-8 JSON and require a top-level JSON object."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid config JSON: {exc}") from None
    if not isinstance(data, dict):
        raise TypeError("config must be a JSON object")
    return data


_SECRET_WORDS = ("token", "secret", "api_key", "password")


def reject_unknown_keys(
    data: Mapping[str, Any],
    allowed: Collection[str],
    where: str,
    *,
    secret_hint: str | None = None,
) -> None:
    """Raise `ValueError` if `data` has keys outside `allowed`.

    When `secret_hint` is given and an unknown key names a secret, the error
    instructs the user to supply secrets outside the config file.
    """
    unknown = sorted(set(data) - set(allowed))
    if secret_hint is not None and any(
        word in key.lower() for key in unknown for word in _SECRET_WORDS
    ):
        raise ValueError(f"{where} must not hold secrets; {secret_hint}")
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")


def require_path(data: Mapping[str, Any], key: str, *, where: str = "config") -> str:
    """Require `data[key]` to be a non-empty string path."""
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}.{key} must be a non-empty string")
    return value


def _check_command_list(value: object, where: str) -> list[str]:
    if not (isinstance(value, list) and value):
        raise ValueError(f"{where} must be a non-empty list of non-empty strings")
    try:
        return list(validate_command(value, where))
    except (TypeError, ValueError):
        raise ValueError(
            f"{where} must be a non-empty list of non-empty strings"
        ) from None


def parse_t3code(
    value: object,
    *,
    attach_only: bool = False,
    secret_hint: str | None = None,
    where: str = "config.t3code",
) -> dict[str, Any]:
    """Validate a `t3code` config section for attach-only or full-spawn mode."""
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    allowed = T3_ATTACH_KEYS if attach_only else T3_SPAWN_KEYS
    reject_unknown_keys(value, allowed, where, secret_hint=secret_hint)
    if attach_only:
        base_url = value.get("base_url")
        if not isinstance(base_url, str) or not base_url:
            raise ValueError(f"{where}.base_url must be a non-empty string")
        timeout = check_seconds(
            value.get("timeout", 30.0), f"{where}.timeout", allow_zero=False
        )
        return {"base_url": base_url, "timeout": timeout}
    missing = [key for key in T3_SPAWN_REQUIRED_KEYS if key not in value]
    if missing:
        raise ValueError(f"{where} is missing {', '.join(missing)}")
    if not isinstance(value["base_url"], str) or not value["base_url"]:
        raise ValueError(f"{where}.base_url must be a non-empty string")
    options = value.get("model_options")
    if options is not None and not (
        isinstance(options, dict)
        and all(isinstance(v, (str, bool)) for v in options.values())
    ):
        raise TypeError(f"{where}.model_options must map names to strings or booleans")
    if "timeout" in value:
        check_seconds(value["timeout"], f"{where}.timeout", allow_zero=False)
    return dict(value)


def parse_autotitle(
    value: object,
    *,
    allow_title_hold: bool = True,
    secret_hint: str | None = None,
    where: str = "config.autotitle",
) -> dict[str, Any] | None:
    """Validate an optional `autotitle` config section (`None`/`False` disables)."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    allowed = AUTOTITLE_KEYS if allow_title_hold else AUTOTITLE_BASE_KEYS
    reject_unknown_keys(value, allowed, where, secret_hint=secret_hint)
    if "command" not in value:
        raise ValueError(f"{where}.command is required")
    _check_command_list(value["command"], f"{where}.command")
    if "milestones" in value:
        milestones = value["milestones"]
        if not isinstance(milestones, list) or not milestones:
            raise ValueError(
                f"{where}.milestones must be a non-empty list of positive integers"
            )
        for item in milestones:
            try:
                positive_int(item, f"{where}.milestones")
            except (TypeError, ValueError):
                raise ValueError(
                    f"{where}.milestones must be a non-empty list of positive integers"
                ) from None
    if "max_title_chars" in value:
        try:
            positive_int(value["max_title_chars"], f"{where}.max_title_chars")
        except (TypeError, ValueError):
            raise ValueError(
                f"{where}.max_title_chars must be a positive integer"
            ) from None
    for key, allow_zero in (
        ("quiet_seconds", True),
        ("title_hold", True),
        ("interval", False),
        ("timeout", False),
    ):
        if key in value:
            check_seconds(value[key], f"{where}.{key}", allow_zero=allow_zero)
    return dict(value)


def parse_status_feed(
    value: object,
    *,
    secret_hint: str | None = None,
    where: str = "config.status_feed",
) -> dict[str, Any] | None:
    """Validate an optional `status_feed` config section (`None`/`False` disables)."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    reject_unknown_keys(value, STATUS_FEED_KEYS, where, secret_hint=secret_hint)
    _check_command_list(value.get("command"), f"{where}.command")
    for key in ("startup_timeout", "restart_delay", "max_restart_delay"):
        if key in value:
            check_seconds(value[key], f"{where}.{key}", allow_zero=False)
    restart_delay = float(value.get("restart_delay", 1.0))
    max_restart_delay = float(value.get("max_restart_delay", 30.0))
    if max_restart_delay < restart_delay:
        raise ValueError(f"{where}.max_restart_delay must be >= restart_delay")
    return dict(value)


def parse_taskboard(
    value: object,
    *,
    secret_hint: str | None = None,
    where: str = "config.taskboard",
) -> dict[str, Any] | None:
    """Validate an optional `taskboard` config section (`None`/`False` disables)."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    reject_unknown_keys(value, TASKBOARD_KEYS, where, secret_hint=secret_hint)
    _check_command_list(value.get("command"), f"{where}.command")
    if "command_name" in value:
        name = value["command_name"]
        if not isinstance(name, str) or not _TASKBOARD_COMMAND_NAME_RE.fullmatch(name):
            raise ValueError(f"{where}.command_name must match ^[a-z0-9_-]{{1,32}}$")
    if "timeout" in value:
        check_seconds(value["timeout"], f"{where}.timeout", allow_zero=False)
    if "page_size" in value:
        try:
            positive_int(value["page_size"], f"{where}.page_size", max_value=8)
        except (TypeError, ValueError):
            raise ValueError(
                f"{where}.page_size must be an integer between 1 and 8"
            ) from None
    return dict(value)


def parse_voice(value: object, *, where: str = "config.voice") -> VoiceSegmenterConfig:
    """Validate a `voice` config section."""
    if value is None:
        return VoiceSegmenterConfig()
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    reject_unknown_keys(value, VoiceSegmenterConfig.__dataclass_fields__, where)
    settings: dict[str, Any] = {
        key: (
            positive_int(raw, f"{where}.{key}")
            if key in _VOICE_INT_KEYS
            else float(
                check_seconds(raw, f"{where}.{key}", allow_zero=key in _VOICE_ZERO_KEYS)
            )
        )
        for key, raw in value.items()
    }
    return VoiceSegmenterConfig(**settings)
