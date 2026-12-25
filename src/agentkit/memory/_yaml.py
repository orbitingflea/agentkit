"""Strict YAML-subset frontmatter parser/formatter and UTC date/timestamp validators."""

from __future__ import annotations

import datetime
import json
import re

from agentkit.memory import ValidationError

_KEY_LINE_RE: re.Pattern[str] = re.compile(r"^([a-z][a-z0-9_]*):(.*)$")
_LIST_ITEM_RE: re.Pattern[str] = re.compile(r"^(\s*)-\s+(.*)$")
_DATE_RE: re.Pattern[str] = re.compile(r"^\d{4}-\d{2}-\d{2}\Z")
_YAML_DATE_OR_TS_RE: re.Pattern[str] = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[Tt\s].*)?\Z")
_YAML_LEADING_CHARS: frozenset[str] = frozenset("[{>|&*!?@`#%\"'-")
_YAML_RESERVED_LITERALS: frozenset[str] = frozenset(
    {"null", "Null", "NULL", "~", "true", "True", "TRUE", "false", "False", "FALSE"}
)
_YAML_LINE_ENDS = {ord(c): json.dumps(c)[1:-1] for c in "\x85\u2028\u2029"}


def parse_yaml_scalar(raw: str) -> str:
    """Parse one single-line YAML string scalar strictly compatible with PyYAML."""
    text = raw.strip()
    if not text:
        raise ValidationError("empty scalar value")
    if text.startswith('"'):
        if len(text) < 2 or not text.endswith('"'):
            raise ValidationError(f"unterminated double-quoted scalar: {raw!r}")
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"invalid double-quoted scalar {raw!r}: {exc}"
            ) from exc
        if not isinstance(decoded, str):
            raise ValidationError(
                f"expected string scalar, got {type(decoded).__name__}"
            )
        return decoded
    if text.startswith("'"):
        if len(text) < 2 or not text.endswith("'"):
            raise ValidationError(f"unterminated single-quoted scalar: {raw!r}")
        inner = text[1:-1]
        idx = 0
        out: list[str] = []
        while idx < len(inner):
            ch = inner[idx]
            if ch == "'":
                if idx + 1 >= len(inner) or inner[idx + 1] != "'":
                    raise ValidationError(f"unescaped single quote in scalar: {raw!r}")
                out.append("'")
                idx += 2
            else:
                out.append(ch)
                idx += 1
        return "".join(out)
    if text[0] in _YAML_LEADING_CHARS or text in {"---", "..."}:
        raise ValidationError(f"scalar requires quotes in YAML: {raw!r}")
    if text in _YAML_RESERVED_LITERALS:
        raise ValidationError(f"reserved YAML literal must be quoted: {raw!r}")
    if ": " in text or text.endswith(":"):
        raise ValidationError(f"unquoted colon sequence breaks YAML parsers: {raw!r}")
    if " #" in text or "\t#" in text:
        raise ValidationError(f"inline comment sequence requires quotes: {raw!r}")
    return text


def format_yaml_scalar(value: str) -> str:
    """Format one single-line string scalar safely for standard YAML parsers."""
    if "\n" in value or "\r" in value:
        raise ValidationError("frontmatter scalar must be single-line")
    if (
        not value
        or value[0] in _YAML_LEADING_CHARS
        or value in {"---", "..."}
        or value in _YAML_RESERVED_LITERALS
        or _YAML_DATE_OR_TS_RE.match(value) is not None
        or ": " in value
        or value.endswith(":")
        or " #" in value
        or "\t#" in value
        or value != value.strip()
        or len(value.splitlines()) > 1
    ):
        return json.dumps(value, ensure_ascii=False).translate(_YAML_LINE_ENDS)
    return value


def validate_iso_date(value: str, *, field: str = "date") -> str:
    """Validate a strict `YYYY-MM-DD` calendar date string."""
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise ValidationError(f"{field} must be YYYY-MM-DD, got {value!r}")
    try:
        datetime.date.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(f"invalid calendar date in {field}: {value!r}") from exc
    return value


def validate_as_of(value: str) -> str:
    """Validate `as_of` (`YYYY-MM-DD` or `'unknown'`)."""
    if value == "unknown":
        return value
    return validate_iso_date(value, field="as_of")


def validate_recorded_at(value: str) -> str:
    """Validate `recorded_at` as a timezone-aware UTC RFC 3339 timestamp."""
    if not isinstance(value, str) or "T" not in value:
        raise ValidationError(f"recorded_at must be an RFC 3339 timestamp: {value!r}")
    try:
        parsed = datetime.datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(
            f"invalid recorded_at timestamp {value!r}: {exc}"
        ) from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"recorded_at must include UTC timezone: {value!r}")
    return value


def utc_now_rfc3339() -> str:
    """Return the current UTC timestamp in second-precision RFC 3339 format."""
    return (
        datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def parse_iso_epoch(raw: object) -> float | None:
    """Parse an ISO-8601/RFC-3339 timestamp string into UTC epoch seconds, or None."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    return dt.timestamp()


def split_frontmatter(raw: str) -> tuple[str, str]:
    """Split a Markdown file into YAML frontmatter text and remaining body text."""
    normalized = raw.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        raise ValidationError("missing opening '---' YAML frontmatter delimiter")
    rest = normalized[4:]
    marker = "\n---\n"
    idx = rest.find(marker)
    if idx != -1:
        return rest[:idx], rest[idx + len(marker) :]
    if rest.endswith("\n---"):
        return rest[:-4], ""
    raise ValidationError("missing closing '---' YAML frontmatter delimiter")


def parse_frontmatter_fields(
    fm_text: str,
    *,
    allowed_keys: frozenset[str],
    list_keys: frozenset[str] = frozenset(),
) -> dict[str, str | list[str]]:
    """Parse strict YAML-subset frontmatter key/value and block-list fields."""
    fields: dict[str, str | list[str]] = {}
    active_list_key: str | None = None
    active_list_indent: int | None = None

    for line_no, line in enumerate(fm_text.split("\n"), start=2):
        if not line.strip():
            continue
        if "\t" in line[: len(line) - len(line.lstrip())]:
            raise ValidationError(
                f"line {line_no}: tabs are forbidden in YAML indentation"
            )
        list_match = _LIST_ITEM_RE.match(line)
        if list_match and active_list_key is not None:
            indent = len(list_match.group(1))
            if active_list_indent is None:
                active_list_indent = indent
            elif indent != active_list_indent:
                raise ValidationError(
                    f"line {line_no}: inconsistent list indentation for {active_list_key!r}"
                )
            entry = parse_yaml_scalar(list_match.group(2))
            target_list = fields[active_list_key]
            assert isinstance(target_list, list)
            target_list.append(entry)
            continue

        key_match = _KEY_LINE_RE.match(line)
        if not key_match:
            raise ValidationError(
                f"line {line_no}: unparseable frontmatter line {line!r}"
            )
        key, rest = key_match.group(1), key_match.group(2).strip()
        if key == "version":
            raise ValidationError(
                "frontmatter must not include agent-managed 'version'; "
                "revision tracking stays hidden behind tooling"
            )
        if key == "revises":
            raise ValidationError(
                "frontmatter must not include 'revises'; conflicts live exclusively in conflicts.json"
            )
        if key == "channels":
            raise ValidationError(
                "frontmatter must not include 'channels'; routing lives exclusively in channels/*.md"
            )
        if key in fields:
            raise ValidationError(f"line {line_no}: duplicate frontmatter key {key!r}")
        if key not in allowed_keys:
            raise ValidationError(f"line {line_no}: unexpected frontmatter key {key!r}")
        if key in list_keys:
            if rest:
                raise ValidationError(
                    f"line {line_no}: {key!r} must be a YAML block list (one '- ...' per line)"
                )
            fields[key] = []
            active_list_key = key
            active_list_indent = None
        else:
            fields[key] = parse_yaml_scalar(rest)
            active_list_key = None
            active_list_indent = None
    return fields
