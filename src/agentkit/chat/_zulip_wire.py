"""Pure Zulip wire formatting, mention guards, topic helpers, and chunk planning."""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from agentkit._markdown import render
from agentkit.chat._validate import require_str

ZULIP_DEFAULT_MAX_CONTENT = 10_000
ZULIP_DEFAULT_MAX_TOPIC = 60
ZULIP_DEFAULT_MAX_UPLOAD_MIB = 25
RESOLVED_TOPIC_PREFIX = "\u2714 "  # "✔ "
REPLY_ARROW = "\u21aa"  # "↪"

_UNSAFE_NAME_CHARS_RE = re.compile(r"[\]\r\n\u2028\u2029]+")
_NEAR_MSG_ID_RE = re.compile(r"/near/([0-9]+)(?![0-9])")
_SPEAKER_HEADER_RE = re.compile(r"^\[@\*\*([^*\r\n]+)\|([0-9]+)\*\*(?: \(bot\))?\]")
_REPLY_PREFIX_LINE_RE = re.compile(
    r"^(?:@_\*\*[^*\r\n]+\|[0-9]+\*\* )?\[\u21aa\]\([^)\r\n]+/near/[0-9]+\)$"
)
_UPLOAD_LINK_LINE_RE = re.compile(
    r"^\[(?:\\.|[^\]\r\n])+\]\((?:https?://[^)\s]+)?/user_uploads/[^)\s]+\)$"
)
_REL_UPLOAD_LINK_RE = re.compile(r"\]\((/user_uploads/[^)\s]+)\)")
_WILDCARD_MENTION_RE = re.compile(
    r"@\*\*(all|everyone|stream|channel|topic)\*\*", re.IGNORECASE
)
# Active user-group mention `@*group*` or `@*group|123*` (must not match `@**...**`).
_GROUP_MENTION_RE = re.compile(r"@\*(?!\*)([^*\r\n]+?)\*(?!\*)")
# Match fenced code blocks, inline code spans, or pass-through text.
_CODE_SPAN_RE = re.compile(
    r"(?P<fence>^[ \t]{0,3}(?:`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]{0,3}(?:`{3,}|~{3,})[ \t]*$)"
    r"|(?P<inline>(`+)(?!`)(?:(?!\3)[\s\S])+?\3(?!`))",
    re.MULTILINE,
)

__all__ = [
    "REPLY_ARROW",
    "RESOLVED_TOPIC_PREFIX",
    "ZULIP_DEFAULT_MAX_CONTENT",
    "ZULIP_DEFAULT_MAX_TOPIC",
    "ZULIP_DEFAULT_MAX_UPLOAD_MIB",
    "EditPlan",
    "absolutize_upload_urls",
    "encode_hash_component",
    "extract_near_message_ids",
    "extract_reply_prefix",
    "extract_upload_links",
    "format_inbound",
    "format_reply_prefix",
    "format_speaker_header",
    "format_upload_link",
    "format_user_mention",
    "has_user_mention",
    "is_direct_bot_mention",
    "is_empty_topic",
    "is_positive_id",
    "is_resolved_topic",
    "merge_tombstone_key",
    "message_permalink",
    "neutralize_outbound_mentions",
    "normalize_topic",
    "parse_message_ids",
    "parse_speaker_header",
    "pick_topic_name",
    "plan_edit",
    "require_text",
    "sanitize_display_name",
    "split_message",
    "topic_fold",
    "topic_title",
]


def is_positive_id(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit() and int(value) > 0


def parse_message_ids(value: str) -> list[int]:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid Zulip message id: {value!r}")
    ids: list[int] = []
    for part in value.split(","):
        if not is_positive_id(part):
            raise ValueError(f"Invalid Zulip message id: {value!r}")
        ids.append(int(part))
    return ids


def require_text(text: str) -> str:
    if not require_str(text, "text", non_empty=False).strip():
        raise ValueError("Zulip message text must not be blank")
    return text


def normalize_topic(
    raw_topic: str, empty_topic_display_name: str = "general chat"
) -> str:
    """Normalize an empty topic name to the realm's non-empty display name."""
    if raw_topic:
        return raw_topic
    return empty_topic_display_name or "general chat"


def is_empty_topic(topic: str, empty_topic_display_name: str = "general chat") -> bool:
    """Return True when `topic` is the realm's empty/default topic (or resolved form)."""
    if not topic:
        return True
    default_fold = topic_fold(empty_topic_display_name or "general chat")
    if topic_fold(topic) == default_fold:
        return True
    if is_resolved_topic(topic):
        base = topic.removeprefix(RESOLVED_TOPIC_PREFIX)
        return not base or topic_fold(base) == default_fold
    return False


def is_resolved_topic(topic: str) -> bool:
    return topic.startswith(RESOLVED_TOPIC_PREFIX)


def topic_title(topic: str) -> str:
    """Return the human display title for a topic (without leading `✔ `)."""
    stripped = topic.removeprefix(RESOLVED_TOPIC_PREFIX).strip()
    return stripped or topic


def topic_fold(topic: str) -> str:
    """Case-folded topic key matching Zulip's case-insensitive topic identity."""
    return topic.casefold()


def merge_tombstone_key(old_key: str, msg_id: int) -> str:
    """Return a printable, CLI-addressable tombstone key for a merged source topic."""
    return f"{old_key} [merged-{msg_id}]"


def sanitize_display_name(name: str) -> str:
    """Strip `]` and line breaks so display names cannot forge `[...]` headers."""
    cleaned = _UNSAFE_NAME_CHARS_RE.sub(" ", name)
    return " ".join(cleaned.split())


def format_speaker_header(full_name: str, user_id: int, *, is_bot: bool = False) -> str:
    """Format an unforgeable speaker prefix with Zulip's immutable-ID mention token."""
    clean = sanitize_display_name(full_name) or f"User {user_id}"
    suffix = " (bot)" if is_bot else ""
    return render("chat/zulip#speaker", display=clean, id=user_id, suffix=suffix)


def format_inbound(
    full_name: str,
    user_id: int,
    content: str,
    *,
    is_bot: bool = False,
    site: str = "",
) -> str:
    """Prefix raw Zulip Markdown `content` with the speaker header (empty if blank)."""
    if not content or not content.strip():
        return ""
    body = absolutize_upload_urls(content, site) if site else content
    return f"{format_speaker_header(full_name, user_id, is_bot=is_bot)} {body}"


def parse_speaker_header(text: str) -> tuple[int, str] | None:
    """Extract `(user_id, full_name)` from a leading `[@**Name|id**]` speaker header."""
    match = _SPEAKER_HEADER_RE.match(text)
    if match is None:
        return None
    uid = int(match.group(2))
    return (uid, match.group(1)) if uid > 0 else None


def absolutize_upload_urls(content: str, site: str) -> str:
    """Rewrite relative `](/user_uploads/...)` Markdown links to absolute site URLs."""
    base = site.strip().rstrip("/")
    if not base or "/user_uploads/" not in content:
        return content
    return _REL_UPLOAD_LINK_RE.sub(
        lambda m: render("chat/zulip#destination", url=base + m.group(1)), content
    )


def encode_hash_component(text: str) -> str:
    """Encode a Zulip `#narrow` fragment segment using Zulip's `.XX` hex escaping."""
    return urllib.parse.quote(text, safe="-_~").replace(".", "%2E").replace("%", ".")


def message_permalink(
    site: str, stream_id: int, stream_name: str, topic: str, msg_id: int
) -> str:
    """Build a Zulip `#narrow/.../near/<msg_id>` permalink for a channel message."""
    base = site.rstrip("/")
    chan = (
        f"{stream_id}-{encode_hash_component(stream_name)}"
        if stream_name
        else str(stream_id)
    )
    return f"{base}/#narrow/channel/{chan}/topic/{encode_hash_component(topic)}/near/{msg_id}"


def format_reply_prefix(
    permalink: str, *, sender_id: int | None = None, sender_name: str = ""
) -> str:
    """Format an outbound Zulip quote-reply header line with a silent mention and link."""
    if sender_id is not None and sender_id > 0:
        clean = sanitize_display_name(sender_name) or f"User {sender_id}"
        return render(
            "chat/zulip#reply",
            display=clean,
            id=sender_id,
            arrow=REPLY_ARROW,
            url=permalink,
        )
    return render("chat/zulip#arrow", arrow=REPLY_ARROW, url=permalink)


def extract_reply_prefix(content: str) -> str | None:
    """Return the leading quote-reply header line if `content` starts with one."""
    if not content:
        return None
    first = content.splitlines()[0]
    return first if _REPLY_PREFIX_LINE_RE.match(first) else None


def format_user_mention(user_id: int, full_name: str = "") -> str:
    """Format an active Zulip user mention `@**Full Name|user_id**`."""
    clean = sanitize_display_name(full_name) or f"User {user_id}"
    return render("chat/zulip#mention", display=clean, id=user_id)


def format_upload_link(filename: str, url: str) -> str:
    """Format a Markdown link `[filename](url)` for a Zulip `/user_uploads` upload."""
    safe_name = filename.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    safe_url = url.replace("\r", "").replace("\n", "").strip()
    return render("chat/zulip#upload", filename=safe_name, url=safe_url)


def extract_upload_links(content: str) -> tuple[str, ...]:
    """Extract trailing `[name](/user_uploads/...)` lines appended by file uploads."""
    if not content:
        return ()
    found: list[str] = []
    for line in reversed(content.splitlines()):
        stripped = line.strip()
        if not stripped:
            if found:
                break
            continue
        if _UPLOAD_LINK_LINE_RE.match(stripped):
            found.append(stripped)
        else:
            break
    found.reverse()
    return tuple(found)


def pick_topic_name(
    title: str,
    existing_folds: Collection[str],
    *,
    max_length: int = ZULIP_DEFAULT_MAX_TOPIC,
) -> str:
    """Choose a unique, bounded-length Zulip topic name for `title`."""
    clean = " ".join(title.split())
    if not clean:
        raise ValueError("title must be non-empty")
    limit = max(1, max_length)
    base = clean[:limit].rstrip() or clean[:limit]
    if topic_fold(base) not in existing_folds:
        return base
    seq = 2
    while True:
        suffix = f" ({seq})"
        head_len = max(1, limit - len(suffix))
        head = clean[:head_len].rstrip() or clean[:head_len]
        cand = f"{head}{suffix}"
        if len(cand) > limit:
            cand = cand[:limit]
        if topic_fold(cand) not in existing_folds:
            return cand
        seq += 1


def extract_near_message_ids(content: str) -> tuple[int, ...]:
    """Extract unique positive Zulip message IDs referenced via `/near/<id>` links."""
    seen: list[int] = []
    for match in _NEAR_MSG_ID_RE.finditer(content):
        mid = int(match.group(1))
        if mid > 0 and mid not in seen:
            seen.append(mid)
    return tuple(seen)


def has_user_mention(content: str, user_id: int, full_name: str = "") -> bool:
    """Return True when `content` has an active `@**...**` mention for `user_id`."""
    if re.search(rf"@\*\*[^*\r\n]*\|{user_id}\*\*", content):
        return True
    if full_name:
        escaped = re.escape(full_name)
        if re.search(rf"@\*\*{escaped}\*\*", content):
            return True
    return False


def is_direct_bot_mention(
    flags: Collection[str],
    content: str,
    bot_user_id: int,
    bot_full_name: str = "",
) -> bool:
    """Return True when the bot was directly `@mentioned` (excluding wildcard pings)."""
    if "mentioned" not in flags:
        return False
    if "wildcard_mentioned" not in flags:
        return True
    # Both flags can appear together on older servers or mixed messages; require an
    # explicit non-silent bot mention token so bare `@**all**` never triggers.
    return has_user_mention(content, bot_user_id, bot_full_name)


def _neutralize_plain_segment(text: str) -> str:
    text = _WILDCARD_MENTION_RE.sub(
        lambda m: render("chat/zulip#silent", name=m.group(1)), text
    )
    return _GROUP_MENTION_RE.sub(
        lambda m: render("chat/zulip#silent_group", name=m.group(1)), text
    )


def neutralize_outbound_mentions(text: str) -> str:
    """Convert active wildcard and group mentions outside code spans to silent form."""
    out: list[str] = []
    pos = 0
    for match in _CODE_SPAN_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            out.append(_neutralize_plain_segment(text[pos:start]))
        out.append(text[start:end])
        pos = end
    if pos < len(text):
        out.append(_neutralize_plain_segment(text[pos:]))
    return "".join(out)


def split_message(text: str, *, limit: int = ZULIP_DEFAULT_MAX_CONTENT) -> list[str]:
    """Split outbound text into non-blank chunks of at most `limit` characters."""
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
    return [chunk for chunk in chunks if chunk.strip()]


@dataclass(frozen=True, slots=True)
class EditPlan:
    """Planned Zulip chunk edits (run first) and dropped message IDs (run second)."""

    edits: tuple[tuple[int, str], ...]
    drops: tuple[int, ...]

    @property
    def kept_ids(self) -> tuple[int, ...]:
        return tuple(mid for mid, _ in self.edits)


def plan_edit(old_ids: Sequence[int], chunks: Sequence[str]) -> EditPlan:
    """Plan Zulip chunk edits and drops (never grows beyond `len(old_ids)`)."""
    if not old_ids:
        raise ValueError("old_ids must be non-empty")
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if len(chunks) > len(old_ids):
        raise ValueError(
            f"Zulip edit text needs {len(chunks)} messages, "
            f"exceeding the original {len(old_ids)}"
        )
    kept = tuple(old_ids[: len(chunks)])
    return EditPlan(
        edits=tuple(zip(kept, chunks, strict=True)),
        drops=tuple(old_ids[len(chunks) :]),
    )
