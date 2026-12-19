"""Validated immutable settings, `.zuliprc` loader, and stream/project helpers."""

from __future__ import annotations

import configparser
import re
import time
import urllib.parse
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentkit.chat._validate import check_seconds, positive_int, require_str, segment

ENV_ZULIP_CONFIG = "AGENTKIT_CHAT_ZULIP_CONFIG"
ENV_ZULIP_RC = "AGENTKIT_CHAT_ZULIP_RC"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"

DEFAULT_ADOPT_HISTORY = 30
MAX_ADOPT_HISTORY = 200
DEFAULT_SEND_TIMEOUT = 30.0
DEFAULT_POLL_TIMEOUT = 90.0
DEFAULT_LOCAL_ECHO_TIMEOUT = 2.0

RespondMode = Literal["mention", "all"]
_STREAM_CONFIG_KEYS = frozenset({"id", "respond", "all_topics"})

__all__ = [
    "DEFAULT_ADOPT_HISTORY",
    "DEFAULT_LOCAL_ECHO_TIMEOUT",
    "DEFAULT_POLL_TIMEOUT",
    "DEFAULT_SEND_TIMEOUT",
    "ENV_T3_TOKEN",
    "ENV_ZULIP_CONFIG",
    "ENV_ZULIP_RC",
    "MAX_ADOPT_HISTORY",
    "RespondMode",
    "StreamConfig",
    "ZulipCredentials",
    "ZulipSettings",
    "check_positive_int",
    "check_positive_ints",
    "load_zuliprc",
    "parse_stream_configs",
    "parse_stream_project",
    "resolve_read_stream_policy",
    "resolve_stream_policy",
    "stream_project",
    "validate_read_stream_policy_config",
    "validate_site_url",
    "validate_stream_policy_config",
]


def check_positive_int(value: object, field: str) -> int:
    try:
        return positive_int(value, field)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a positive integer") from None


def check_positive_ints(
    values: object, field: str, *, allow_empty: bool = False
) -> frozenset[int]:
    qual = "" if allow_empty else "non-empty "
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Collection):
        raise TypeError(f"{field} must be a {qual}collection of positive integers")
    parsed: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field} must be a {qual}collection of positive integers")
        parsed.append(value)
    if not parsed and not allow_empty:
        raise ValueError(f"{field} must be a {qual}collection of positive integers")
    return frozenset(parsed)


def validate_site_url(value: object, field: str = "site") -> str:
    """Validate a Zulip `http(s)` site URL without query or fragment."""
    cleaned = require_str(value, field, non_empty=True).strip().rstrip("/")
    parts = urllib.parse.urlsplit(cleaned)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.query
        or parts.fragment
    ):
        raise ValueError(f"{field} must be an http(s) URL")
    return cleaned


@dataclass(frozen=True, slots=True)
class ZulipCredentials:
    """Zulip bot credentials loaded from a `.zuliprc` file."""

    site: str
    email: str
    api_key: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "site", validate_site_url(self.site, "site"))
        object.__setattr__(
            self, "email", require_str(self.email, "email", non_empty=True).strip()
        )
        key = require_str(self.api_key, "api_key", non_empty=True).strip()
        if not key:
            raise ValueError("api_key must be non-empty")
        object.__setattr__(self, "api_key", key)

    def __repr__(self) -> str:
        return (
            f"ZulipCredentials(site={self.site!r}, email={self.email!r}, "
            "api_key='<redacted>')"
        )


def load_zuliprc(path: str | Path) -> ZulipCredentials:
    """Parse a standard `[api]` `.zuliprc` file into validated `ZulipCredentials`."""
    rc_path = Path(path)
    raw = rc_path.read_text(encoding="utf-8")
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(raw)
    except configparser.Error as exc:
        raise ValueError(f"invalid zuliprc format: {exc}") from None
    if not parser.has_section("api"):
        raise ValueError("zuliprc is missing [api] section")
    section = parser["api"]
    site = section.get("site", "").strip()
    email = section.get("email", "").strip()
    key = section.get("key", "").strip()
    missing = [
        name
        for name, val in (("site", site), ("email", email), ("key", key))
        if not val
    ]
    if missing:
        raise ValueError(f"zuliprc [api] is missing {', '.join(missing)}")
    return ZulipCredentials(site=site, email=email, api_key=key)


@dataclass(frozen=True, slots=True)
class StreamConfig:
    """Per-channel Zulip trigger policy."""

    stream_id: int
    respond: RespondMode = "all"
    all_topics: bool = False

    def __post_init__(self) -> None:
        check_positive_int(self.stream_id, "stream_id")
        if self.respond not in ("mention", "all"):
            raise ValueError("respond must be 'mention' or 'all'")
        if not isinstance(self.all_topics, bool):
            raise TypeError("all_topics must be a bool")
        if self.all_topics and self.respond != "all":
            raise ValueError("all_topics=True requires respond='all'")

    @classmethod
    def from_item(cls, item: object, where: str = "streams") -> StreamConfig:
        if isinstance(item, cls):
            return item
        if isinstance(item, int) and not isinstance(item, bool):
            return cls(stream_id=check_positive_int(item, where))
        if isinstance(item, Mapping):
            unknown = sorted(set(item) - _STREAM_CONFIG_KEYS)
            if unknown:
                raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")
            if "id" not in item:
                raise ValueError(f"{where} entry is missing id")
            sid = check_positive_int(item["id"], f"{where}.id")
            respond = item.get("respond", "all")
            if respond not in ("mention", "all"):
                raise ValueError(f"{where}.respond must be 'mention' or 'all'")
            all_topics = item.get("all_topics", False)
            if not isinstance(all_topics, bool):
                raise TypeError(f"{where}.all_topics must be a bool")
            return cls(stream_id=sid, respond=respond, all_topics=all_topics)
        raise ValueError(
            f"{where} entries must be positive integers or stream config objects"
        )


def parse_stream_configs(
    items: object, field: str = "streams", *, allow_empty: bool = False
) -> tuple[StreamConfig, ...]:
    qual = "" if allow_empty else "non-empty "
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise TypeError(f"{field} must be a {qual}list of stream IDs or objects")
    if not items and not allow_empty:
        raise ValueError(f"{field} must be a non-empty list of stream IDs or objects")
    parsed: list[StreamConfig] = []
    seen: set[int] = set()
    for raw in items:
        cfg = StreamConfig.from_item(raw, where=field)
        if cfg.stream_id in seen:
            raise ValueError(f"{field} contains duplicate stream_id: {cfg.stream_id}")
        seen.add(cfg.stream_id)
        parsed.append(cfg)
    return tuple(parsed)


def validate_stream_policy_config(
    *,
    streams: object = (),
    listen_public_streams: object = False,
    listen_private_streams: object = False,
    blocked_stream_ids: object = None,
    prefix: str = "",
) -> tuple[tuple[StreamConfig, ...], bool, bool, frozenset[int]]:
    """Validate default stream switches, explicit `streams`, and `blocked_stream_ids`."""
    p = f"{prefix}." if prefix else ""
    if not isinstance(listen_public_streams, bool):
        raise TypeError(f"{p}listen_public_streams must be a bool")
    if not isinstance(listen_private_streams, bool):
        raise TypeError(f"{p}listen_private_streams must be a bool")
    has_default = listen_public_streams or listen_private_streams
    parsed_streams = parse_stream_configs(
        streams, f"{p}streams", allow_empty=has_default
    )
    if not parsed_streams and not has_default:
        raise ValueError(
            f"{p}streams must be non-empty unless {p}listen_public_streams "
            f"or {p}listen_private_streams is True"
        )
    blocked: frozenset[int] = (
        frozenset()
        if blocked_stream_ids is None
        else check_positive_ints(
            blocked_stream_ids, f"{p}blocked_stream_ids", allow_empty=True
        )
    )
    overlap = sorted({cfg.stream_id for cfg in parsed_streams} & blocked)
    if overlap:
        ids_str = ", ".join(map(str, overlap))
        raise ValueError(
            f"{p}streams and {p}blocked_stream_ids must not overlap: {ids_str}"
        )
    return parsed_streams, listen_public_streams, listen_private_streams, blocked


def resolve_stream_policy(
    settings: ZulipSettings,
    stream_id: int,
    *,
    subscribed: bool,
    invite_only: bool | None,
) -> StreamConfig | None:
    """Return the effective `StreamConfig` for `stream_id`, or `None` if ignored."""
    if stream_id <= 0 or stream_id in settings.blocked_stream_ids:
        return None
    if (explicit := settings.streams.get(stream_id)) is not None:
        return explicit
    if not subscribed or invite_only is None:
        return None
    if invite_only:
        return StreamConfig(stream_id) if settings.listen_private_streams else None
    return StreamConfig(stream_id) if settings.listen_public_streams else None


def validate_read_stream_policy_config(
    *,
    read_streams: object = (),
    read_public_streams: object = False,
    read_private_streams: object = False,
    blocked_read_stream_ids: object = None,
    prefix: str = "",
) -> tuple[frozenset[int], bool, bool, frozenset[int]]:
    """Validate read-only stream switches, explicit `read_streams`, and blocklist."""
    p = f"{prefix}." if prefix else ""
    if not isinstance(read_public_streams, bool):
        raise TypeError(f"{p}read_public_streams must be a bool")
    if not isinstance(read_private_streams, bool):
        raise TypeError(f"{p}read_private_streams must be a bool")
    parsed_read = check_positive_ints(
        read_streams, f"{p}read_streams", allow_empty=True
    )
    blocked: frozenset[int] = (
        frozenset()
        if blocked_read_stream_ids is None
        else check_positive_ints(
            blocked_read_stream_ids, f"{p}blocked_read_stream_ids", allow_empty=True
        )
    )
    overlap = sorted(parsed_read & blocked)
    if overlap:
        ids_str = ", ".join(map(str, overlap))
        raise ValueError(
            f"{p}read_streams and {p}blocked_read_stream_ids must not overlap: {ids_str}"
        )
    return parsed_read, read_public_streams, read_private_streams, blocked


def resolve_read_stream_policy(
    settings: ZulipSettings,
    stream_id: int,
    *,
    subscribed: bool,
    invite_only: bool | None,
) -> bool:
    """Return True when `stream_id` matches the read-only stream policy."""
    if stream_id <= 0 or stream_id in settings.blocked_read_stream_ids:
        return False
    if stream_id in settings.read_streams:
        return True
    if not subscribed or invite_only is None:
        return False
    if invite_only:
        return settings.read_private_streams
    return settings.read_public_streams


def stream_project(project_prefix: str, stream_id: int) -> str:
    return f"{project_prefix}-{stream_id}"


def parse_stream_project(
    project_prefix: str, allowed_stream_ids: frozenset[int], project: str
) -> int:
    """Return the `stream_id` for `project`, or raise `ValueError` if outside scope."""
    match = re.fullmatch(rf"{re.escape(project_prefix)}-([0-9]+)", project)
    if match is None:
        raise ValueError(f"Zulip project is not in an allowed stream: {project!r}")
    stream_id = int(match.group(1))
    if stream_id not in allowed_stream_ids:
        raise ValueError(f"Zulip project is not in an allowed stream: {project!r}")
    return stream_id


@dataclass(frozen=True, slots=True)
class ZulipSettings:
    """Validated immutable configuration for `ZulipAdapter`."""

    credentials: ZulipCredentials
    streams: Mapping[int, StreamConfig]
    stream_ids: frozenset[int]
    allowed_user_ids: frozenset[int] | None
    allow_guests: bool
    project: str
    adopt_history: int
    send_timeout: float
    poll_timeout: float
    clock: Callable[[], float]
    operator_user_id: int | None = None
    local_echo_timeout: float = DEFAULT_LOCAL_ECHO_TIMEOUT
    listen_public_streams: bool = False
    listen_private_streams: bool = False
    blocked_stream_ids: frozenset[int] = frozenset()
    read_public_streams: bool = False
    read_private_streams: bool = False
    read_streams: frozenset[int] = frozenset()
    blocked_read_stream_ids: frozenset[int] = frozenset()

    @property
    def has_read_only_policy(self) -> bool:
        return bool(
            self.read_public_streams or self.read_private_streams or self.read_streams
        )

    @classmethod
    def from_kwargs(
        cls,
        *,
        credentials: ZulipCredentials,
        streams: Sequence[int | StreamConfig | Mapping[str, Any]] = (),
        listen_public_streams: bool = False,
        listen_private_streams: bool = False,
        blocked_stream_ids: Collection[int] | None = None,
        read_public_streams: bool = False,
        read_private_streams: bool = False,
        read_streams: Collection[int] = (),
        blocked_read_stream_ids: Collection[int] | None = (),
        allowed_user_ids: Collection[int] | None = None,
        allow_guests: bool = False,
        project: str = "zulip",
        adopt_history: int = DEFAULT_ADOPT_HISTORY,
        send_timeout: float = DEFAULT_SEND_TIMEOUT,
        poll_timeout: float = DEFAULT_POLL_TIMEOUT,
        operator_user_id: int | None = None,
        local_echo_timeout: float = DEFAULT_LOCAL_ECHO_TIMEOUT,
        clock: Callable[[], float] = time.time,
    ) -> ZulipSettings:
        if not isinstance(credentials, ZulipCredentials):
            raise TypeError("credentials must be a ZulipCredentials instance")
        if not isinstance(allow_guests, bool):
            raise TypeError("allow_guests must be a bool")
        checked_project = segment(
            require_str(project, "project", non_empty=True), "project"
        )
        if (
            isinstance(adopt_history, bool)
            or not isinstance(adopt_history, int)
            or not 0 <= adopt_history <= MAX_ADOPT_HISTORY
        ):
            raise ValueError(
                f"adopt_history must be an integer between 0 and {MAX_ADOPT_HISTORY}"
            )
        checked_send = check_seconds(send_timeout, "send_timeout", allow_zero=False)
        checked_poll = check_seconds(poll_timeout, "poll_timeout", allow_zero=False)
        checked_echo = check_seconds(
            local_echo_timeout, "local_echo_timeout", allow_zero=True
        )
        checked_operator = (
            None
            if operator_user_id is None
            else check_positive_int(operator_user_id, "operator_user_id")
        )
        parsed_streams, listen_pub, listen_priv, checked_blocked = (
            validate_stream_policy_config(
                streams=streams,
                listen_public_streams=listen_public_streams,
                listen_private_streams=listen_private_streams,
                blocked_stream_ids=blocked_stream_ids,
            )
        )
        checked_read_streams, read_pub, read_priv, checked_blocked_read = (
            validate_read_stream_policy_config(
                read_streams=read_streams,
                read_public_streams=read_public_streams,
                read_private_streams=read_private_streams,
                blocked_read_stream_ids=blocked_read_stream_ids,
            )
        )
        stream_map = {cfg.stream_id: cfg for cfg in parsed_streams}
        checked_users = (
            None
            if allowed_user_ids is None
            else check_positive_ints(allowed_user_ids, "allowed_user_ids")
        )
        return cls(
            credentials=credentials,
            streams=stream_map,
            stream_ids=frozenset(stream_map),
            allowed_user_ids=checked_users,
            allow_guests=allow_guests,
            project=checked_project,
            adopt_history=adopt_history,
            send_timeout=checked_send,
            poll_timeout=checked_poll,
            clock=clock,
            operator_user_id=checked_operator,
            local_echo_timeout=checked_echo,
            listen_public_streams=listen_pub,
            listen_private_streams=listen_priv,
            blocked_stream_ids=checked_blocked,
            read_public_streams=read_pub,
            read_private_streams=read_priv,
            read_streams=checked_read_streams,
            blocked_read_stream_ids=checked_blocked_read,
        )
