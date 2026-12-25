"""Pure Discord wire formatting, chunk splitting, snowflake, and inbound parsing helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from agentkit.chat._discord_names import DISCORD_MAX_THREAD_NAME, type_value
from agentkit.chat._prompts import snippet
from agentkit.chat._types import Message
from agentkit.chat._validate import require_str

if TYPE_CHECKING:
    from agentkit.chat._core import Core

DISCORD_MAX_CONTENT = 2000
DISCORD_MAX_FILES = 10
USER_MESSAGE_TYPES = frozenset({0, 19})  # MessageType.default, MessageType.reply
REPLY_MESSAGE_TYPE = 19  # MessageType.reply
PARENT_CHANNEL_TYPES = frozenset({0, 5})  # text, news channels
DISCORD_EPOCH_MS = 1420070400000
SNOWFLAKE_OVERLAP = 1000 << 22  # 1 second in Discord snowflake units


@dataclass(frozen=True, slots=True)
class Inbound:
    guild_id: int
    body: str
    fields: dict[str, str]
    mentioned: bool
    clean: str
    author_name: str
    replied_to_bot: bool = False
    reply_ref_unresolved: bool = False


def strip_bot_mention(text: str, bot_id: int) -> str:
    return re.sub(rf"<@!?{bot_id}>", "", text).strip()


def thread_title(text: str, *, fallback: str = "chat") -> str:
    for candidate in (text, fallback):
        title = " ".join(candidate.split())[:DISCORD_MAX_THREAD_NAME].rstrip()
        if title:
            return title
    return "chat"


def split_message(text: str, *, limit: int = DISCORD_MAX_CONTENT) -> list[str]:
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
            while len(line) > limit:
                chunks.append(line[:limit])
                line = line[limit:]
        current += line
    chunks.append(current)
    # Discord rejects whitespace-only message content.
    return [chunk for chunk in chunks if chunk.strip()]


def can_edit_chunks(msg_id: str, text: str, *, allow_append: bool = False) -> bool:
    """Return whether `text` can replace Discord post `msg_id` in place."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        message_ids = parse_message_ids(msg_id)
    except ValueError:
        return False
    return allow_append or len(split_message(text)) <= len(message_ids)


@dataclass(frozen=True, slots=True)
class EditPlan:
    """Planned Discord chunk edits (run first) and dropped message IDs (run second)."""

    edits: tuple[tuple[int, str], ...]
    drops: tuple[int, ...]

    @property
    def kept_ids(self) -> tuple[int, ...]:
        return tuple(mid for mid, _ in self.edits)


def plan_edit(
    old_ids: Sequence[int], chunks: Sequence[str], *, has_files: bool = False
) -> EditPlan:
    """Plan Discord chunk edits and drops.

    Always keeps `old_ids[0]` (reply anchor); also keeps `old_ids[-1]` when
    `has_files=True` so uploaded attachments stay intact. Edits run before drops.
    """
    if not old_ids:
        raise ValueError("old_ids must be non-empty")
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if len(chunks) > len(old_ids):
        raise ValueError(
            f"Discord edit text needs {len(chunks)} messages, "
            f"exceeding the original {len(old_ids)}"
        )
    if not has_files or len(old_ids) == 1:
        kept = tuple(old_ids[: len(chunks)])
        return EditPlan(
            edits=tuple(zip(kept, chunks, strict=True)),
            drops=tuple(old_ids[len(chunks) :]),
        )
    if len(chunks) == 1:
        return EditPlan(
            edits=((old_ids[0], chunks[0]), (old_ids[-1], "")),
            drops=tuple(old_ids[1:-1]),
        )
    kept = (*old_ids[: len(chunks) - 1], old_ids[-1])
    return EditPlan(
        edits=tuple(zip(kept, chunks, strict=True)),
        drops=tuple(old_ids[len(chunks) - 1 : -1]),
    )


def format_inbound(
    author: str,
    text: str,
    attachment_urls: Sequence[str] = (),
    *,
    author_id: int | None = None,
) -> str:
    lines = [text] if text else []
    lines.extend(f"[attachment] {url}" for url in attachment_urls)
    if not lines:
        return ""
    body = "\n".join(lines)
    if author_id is not None:
        mention = f"<@{author_id}>"
        return f"[{author} {mention}] {body}" if author else f"[{mention}] {body}"
    return f"[{author}] {body}" if author else body


def reply_fields(
    message: Any, *, allowed_user_ids: frozenset[int] | None = None
) -> dict[str, str]:
    fields = {"ext_id": str(message.id)}
    ref = getattr(message, "reference", None)
    ref_id = getattr(ref, "message_id", None)
    if type_value(message.type) != REPLY_MESSAGE_TYPE or not ref_id:
        return fields
    fields["reply_to_ext_id"] = str(ref_id)
    # A deleted target resolves to DeletedReferencedMessage, which has no author.
    resolved = getattr(ref, "resolved", None)
    author = getattr(resolved, "author", None)
    if author is None:
        return fields
    if (
        allowed_user_ids is not None
        and not getattr(author, "bot", False)
        and getattr(author, "id", None) not in allowed_user_ids
    ):
        return fields
    excerpt = snippet(getattr(resolved, "content", "") or "")
    if not excerpt and getattr(resolved, "attachments", None):
        excerpt = "[attachment]"
    if excerpt:
        name = getattr(author, "display_name", "") or ""
        fields["reply_fallback"] = f'{name} "{excerpt}"'.lstrip()
    return fields


def _reply_target_state(message: Any, bot_id: int) -> tuple[bool, bool]:
    ref = getattr(message, "reference", None)
    ref_id = getattr(ref, "message_id", None)
    if type_value(message.type) != REPLY_MESSAGE_TYPE or not ref_id:
        return False, False
    resolved = getattr(ref, "resolved", None)
    author = getattr(resolved, "author", None)
    if author is None:
        return False, True
    return getattr(author, "id", None) == bot_id, False


def parse_inbound(
    message: Any,
    bot_id: int,
    *,
    guild_ids: frozenset[int],
    allowed_user_ids: frozenset[int] | None,
    guild: Any = None,
) -> Inbound | None:
    effective_guild = message.guild if message.guild is not None else guild
    author = message.author
    if (
        effective_guild is None
        or effective_guild.id not in guild_ids
        or author.bot
        or (allowed_user_ids is not None and author.id not in allowed_user_ids)
        or type_value(message.type) not in USER_MESSAGE_TYPES
    ):
        return None
    mentioned = any(user.id == bot_id for user in message.mentions)
    clean = strip_bot_mention(message.content or "", bot_id)
    author_name = author.display_name or ""
    urls = [item.url for item in message.attachments if item.url]
    body = format_inbound(author_name, clean, urls, author_id=author.id)
    if not body:
        return None
    fields = reply_fields(message, allowed_user_ids=allowed_user_ids)
    replied_to_bot, reply_ref_unresolved = _reply_target_state(message, bot_id)
    return Inbound(
        guild_id=effective_guild.id,
        body=body,
        fields=fields,
        mentioned=mentioned,
        clean=clean,
        author_name=author_name,
        replied_to_bot=replied_to_bot,
        reply_ref_unresolved=reply_ref_unresolved,
    )


def is_snowflake(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit() and int(value) > 0


def parse_snowflake(value: str, field: str) -> int:
    if not (isinstance(value, str) and is_snowflake(value)):
        raise ValueError(f"Invalid Discord {field}: {value!r}")
    return int(value)


def parse_message_ids(value: str) -> list[int]:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid Discord message id: {value!r}")
    return [parse_snowflake(part, "message id") for part in value.split(",")]


def require_text(text: str) -> str:
    if not require_str(text, "text", non_empty=False).strip():
        raise ValueError("Discord message text must not be blank")
    return text


def user_snowflakes(records: Sequence[tuple[Message, str]]) -> list[int]:
    return [
        int(part)
        for msg, ext_id in records
        if msg.role == "user"
        for part in ext_id.split(",")
        if is_snowflake(part)
    ]


def snowflake_timestamp(snowflake_id: int) -> float:
    return ((snowflake_id >> 22) + DISCORD_EPOCH_MS) / 1000.0


def parse_archive_timestamp(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def is_agent_ext_id(records: Sequence[tuple[Message, str]], ext_id: str) -> bool:
    return bool(ext_id) and any(
        msg.role == "agent" and ext_id in rec_ext.split(",")
        for msg, rec_ext in records
        if rec_ext
    )


def is_reply_to_agent(core: Core, project: str, key: str, ext_id: str) -> bool:
    return bool(ext_id) and is_agent_ext_id(
        core.list_message_records(project, key), ext_id
    )


def close_thread_if_older(
    core: Core, project: str, key: str, archive_ts: float | None
) -> bool:
    if archive_ts is not None:
        user_ids = user_snowflakes(core.list_message_records(project, key))
        if any(
            sid >= (1 << 22) and snowflake_timestamp(sid) >= archive_ts
            for sid in user_ids
        ):
            return False
    core.on_close(project, key)
    return True
