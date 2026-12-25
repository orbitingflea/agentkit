"""Stdlib-only YAML frontmatter parser for OKF v0.2 documents."""

from __future__ import annotations

import json
import re
from typing import Any

from agentkit.doc._types import ValidationError

_BLOCK_SCALAR_RE = re.compile(r"^([|>])([-+])?(\d*)$")
_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)\Z")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?\Z")


def split_frontmatter(raw: str) -> tuple[str | None, str]:
    """Split optional YAML frontmatter delimited by '---' lines from a Markdown document."""
    text = raw.removeprefix("\ufeff").replace("\r\n", "\n")
    if text == "---":
        raise ValidationError("unterminated YAML frontmatter")
    if not text.startswith("---\n"):
        return None, text
    rest = text[4:]
    if rest.startswith("---\n"):
        return "", rest[4:]
    if rest == "---":
        return "", ""
    idx = rest.find("\n---\n")
    if idx != -1:
        return rest[:idx], rest[idx + 5 :]
    if rest.endswith("\n---"):
        return rest[:-4], ""
    raise ValidationError("unterminated YAML frontmatter")


def _strip_comment(text: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "#" and (idx == 0 or text[idx - 1].isspace()):
            return text[:idx].rstrip()
    return text.rstrip()


def _parse_single_quoted(text: str) -> str:
    if len(text) < 2 or not text.endswith("'"):
        raise ValidationError(f"unterminated single-quoted scalar: {text!r}")
    inner = text[1:-1]
    out: list[str] = []
    idx = 0
    while idx < len(inner):
        ch = inner[idx]
        if ch == "'":
            if idx + 1 >= len(inner) or inner[idx + 1] != "'":
                raise ValidationError(f"unescaped single quote in scalar: {text!r}")
            out.append("'")
            idx += 2
        else:
            out.append(ch)
            idx += 1
    return "".join(out)


def _parse_double_quoted(text: str) -> str:
    if len(text) < 2 or not text.endswith('"'):
        raise ValidationError(f"unterminated double-quoted scalar: {text!r}")
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid double-quoted scalar {text!r}: {exc}") from exc
    if not isinstance(decoded, str):
        raise ValidationError(f"expected string scalar: {text!r}")
    return decoded


def _find_key_colon(text: str) -> int:
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if idx + 1 < len(text) and text[idx + 1] == "'":
                    idx += 2
                    continue
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif (
                ch == ":"
                and depth == 0
                and (idx + 1 == len(text) or text[idx + 1].isspace())
            ):
                return idx
        idx += 1
    return -1


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    start = 0
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    while idx < len(inner):
        ch = inner[idx]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if idx + 1 < len(inner) and inner[idx + 1] == "'":
                    idx += 1
                else:
                    in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth < 0:
                    raise ValidationError(f"unmatched closing bracket in {inner!r}")
            elif ch == "," and depth == 0:
                items.append(inner[start:idx].strip())
                start = idx + 1
        idx += 1
    if in_single or in_double or depth != 0:
        raise ValidationError(f"unterminated flow collection: {inner!r}")
    tail = inner[start:].strip()
    if tail:
        items.append(tail)
    return items


def _parse_scalar_or_flow(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return None
    if text.startswith('"'):
        return _parse_double_quoted(text)
    if text.startswith("'"):
        return _parse_single_quoted(text)
    if text.startswith("["):
        if not text.endswith("]"):
            raise ValidationError(f"unterminated flow sequence: {text!r}")
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar_or_flow(part) for part in _split_flow_items(inner)]
    if text.startswith("{"):
        if not text.endswith("}"):
            raise ValidationError(f"unterminated flow mapping: {text!r}")
        inner = text[1:-1].strip()
        if not inner:
            return {}
        mapping: dict[str, Any] = {}
        for part in _split_flow_items(inner):
            colon = _find_key_colon(part)
            if colon <= 0:
                raise ValidationError(f"invalid flow mapping entry: {part!r}")
            key = _parse_key(part[:colon])
            if key in mapping:
                raise ValidationError(f"duplicate frontmatter key: {key!r}")
            mapping[key] = _parse_scalar_or_flow(part[colon + 1 :])
        return mapping
    if text in ("null", "Null", "NULL", "~"):
        return None
    if text in ("true", "True", "TRUE"):
        return True
    if text in ("false", "False", "FALSE"):
        return False
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text):
        return float(text)
    return text


def _parse_key(raw: str) -> str:
    text = raw.strip()
    if not text:
        raise ValidationError("empty mapping key")
    if text.startswith('"'):
        return _parse_double_quoted(text)
    if text.startswith("'"):
        return _parse_single_quoted(text)
    return text


class _YamlParser:
    def __init__(self, text: str) -> None:
        self._lines: list[tuple[int, int, str]] = []
        self._raw_lines = text.split("\n")
        for idx, line in enumerate(self._raw_lines, start=2):
            leading = len(line) - len(line.lstrip(" \t"))
            if "\t" in line[:leading]:
                raise ValidationError(
                    f"line {idx}: tabs are forbidden in YAML indentation"
                )
            stripped = _strip_comment(line[leading:])
            if stripped:
                self._lines.append((idx, leading, stripped))
        self._pos = 0

    def parse_root(self) -> dict[str, Any]:
        if not self._lines:
            return {}
        line_no, indent, content = self._lines[0]
        if indent != 0:
            raise ValidationError(f"line {line_no}: unexpected top-level indentation")
        if content == "-" or content.startswith("- "):
            raise ValidationError(
                f"line {line_no}: frontmatter root must be a YAML mapping"
            )
        result = self._parse_mapping(0)
        if self._pos != len(self._lines):
            extra_line = self._lines[self._pos][0]
            raise ValidationError(
                f"line {extra_line}: unexpected trailing frontmatter content"
            )
        return result

    def _parse_block_scalar(
        self, header: str, parent_indent: int, start_line_no: int
    ) -> str:
        match = _BLOCK_SCALAR_RE.match(header)
        if match is None:
            raise ValidationError(
                f"line {start_line_no}: invalid block scalar header {header!r}"
            )
        style, chomp = match.group(1), match.group(2) or ""
        raw_start_idx = start_line_no - 1
        collected: list[str] = []
        block_indent: int | None = None
        end_idx = raw_start_idx
        while end_idx < len(self._raw_lines):
            raw_line = self._raw_lines[end_idx]
            if not raw_line.strip():
                collected.append("")
                end_idx += 1
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = indent
            collected.append(
                raw_line[block_indent:] if len(raw_line) >= block_indent else ""
            )
            end_idx += 1
        stop_line_no = end_idx + 1
        while (
            self._pos < len(self._lines) and self._lines[self._pos][0] <= stop_line_no
        ):
            self._pos += 1
        while collected and collected[-1] == "" and chomp != "+":
            collected.pop()
        if style == ">":
            text = " ".join(part if part else "\n" for part in collected).replace(
                " \n ", "\n"
            )
        else:
            text = "\n".join(collected)
        if chomp == "-":
            return text.rstrip("\n")
        return text

    def _parse_value(self, parent_indent: int) -> Any:
        if self._pos >= len(self._lines):
            return None
        _, indent, content = self._lines[self._pos]
        if indent <= parent_indent:
            return None
        if content == "-" or content.startswith("- "):
            return self._parse_sequence(indent)
        if _find_key_colon(content) > 0:
            return self._parse_mapping(indent)
        self._pos += 1
        return _parse_scalar_or_flow(content)

    def _parse_mapping(self, base_indent: int) -> dict[str, Any]:
        mapping: dict[str, Any] = {}
        while self._pos < len(self._lines):
            line_no, indent, content = self._lines[self._pos]
            if indent < base_indent:
                break
            if indent > base_indent:
                raise ValidationError(
                    f"line {line_no}: unexpected indentation in mapping"
                )
            if content == "-" or content.startswith("- "):
                break
            colon = _find_key_colon(content)
            if colon <= 0:
                raise ValidationError(
                    f"line {line_no}: expected 'key: value', got {content!r}"
                )
            key = _parse_key(content[:colon])
            if key in mapping:
                raise ValidationError(
                    f"line {line_no}: duplicate frontmatter key {key!r}"
                )
            rest = content[colon + 1 :].strip()
            self._pos += 1
            if rest and rest[0] in "|>" and _BLOCK_SCALAR_RE.match(rest):
                mapping[key] = self._parse_block_scalar(rest, base_indent, line_no)
            elif rest:
                mapping[key] = _parse_scalar_or_flow(rest)
            else:
                mapping[key] = self._parse_nested_for_key(base_indent)
        return mapping

    def _parse_nested_for_key(self, key_indent: int) -> Any:
        if self._pos >= len(self._lines):
            return None
        _, indent, content = self._lines[self._pos]
        if indent < key_indent:
            return None
        if indent == key_indent:
            if content == "-" or content.startswith("- "):
                return self._parse_sequence(indent)
            return None
        return self._parse_value(key_indent)

    def _parse_sequence(self, base_indent: int) -> list[Any]:
        items: list[Any] = []
        while self._pos < len(self._lines):
            line_no, indent, content = self._lines[self._pos]
            if indent < base_indent:
                break
            if indent > base_indent:
                raise ValidationError(
                    f"line {line_no}: unexpected indentation in sequence"
                )
            if content != "-" and not content.startswith("- "):
                break
            rest = content[2:].lstrip() if content.startswith("- ") else ""
            item_indent = (
                indent + 2 + (len(content[2:]) - len(rest)) if rest else indent + 2
            )
            self._pos += 1
            if not rest:
                items.append(self._parse_value(base_indent))
                continue
            if rest[0] in "|>" and _BLOCK_SCALAR_RE.match(rest):
                items.append(self._parse_block_scalar(rest, base_indent, line_no))
                continue
            colon = _find_key_colon(rest)
            if colon > 0 and not rest.startswith(("{", "[")):
                item_map: dict[str, Any] = {}
                key = _parse_key(rest[:colon])
                val_raw = rest[colon + 1 :].strip()
                if val_raw and val_raw[0] in "|>" and _BLOCK_SCALAR_RE.match(val_raw):
                    item_map[key] = self._parse_block_scalar(
                        val_raw, item_indent, line_no
                    )
                elif val_raw:
                    item_map[key] = _parse_scalar_or_flow(val_raw)
                else:
                    item_map[key] = self._parse_nested_for_key(item_indent)
                if (
                    self._pos < len(self._lines)
                    and self._lines[self._pos][1] >= item_indent
                ):
                    nested = self._parse_mapping(self._lines[self._pos][1])
                    for k, v in nested.items():
                        if k in item_map:
                            raise ValidationError(
                                f"line {line_no}: duplicate frontmatter key {k!r}"
                            )
                        item_map[k] = v
                items.append(item_map)
            else:
                items.append(_parse_scalar_or_flow(rest))
        return items


def parse_yaml_mapping(fm_text: str) -> dict[str, Any]:
    """Parse a YAML frontmatter block into a dictionary."""
    return _YamlParser(fm_text).parse_root()
