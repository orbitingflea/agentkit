from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from agentkit.agent._parse import clean_text
from agentkit.agent._view_text import clean_json_value

VOICE_PENDING = "[Voice message: transcription pending]"
VOICE_FAILED = "[Voice message: transcription failed]"
TREE_TABLE = "fork_tree_chat_nodes"

_VOICE_STATUSES = frozenset({"pending", "completed", "failed"})
_INLINE_CODE_OR_VOICE_RE = re.compile(
    r"(?P<code>(?P<ticks>`+)[^\n`]*?(?P=ticks))"
    r"|!?\[(?P<label>[^\[\]\n]*)\]\(t3-context://v1/file/(?P<cid>[^)\s]+)\)"
)
_VOICE_LABEL_RE = re.compile(r"^(?:Voice(?: [1-9]\d*)?|recording-\d{13}\.wav)$")
_QUOTE_PREFIX_RE = re.compile(r"^(?:[ \t]{0,3}>[ \t]?)*")
_OPEN_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_PairsHook = Callable[[list[tuple[str, Any]]], dict[str, Any]]


def _str(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError
    return value


def _maybe_str(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError
    return value


def _context_ids_by_attachment(payload: Mapping[str, Any]) -> dict[str, str]:
    context = payload.get("context")
    if not isinstance(context, Mapping):
        return {}
    records = context.get("records")
    if not isinstance(records, list):
        return {}
    out: dict[str, str] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        attachment_id = record.get("attachmentId")
        context_id = record.get("contextId")
        if (
            isinstance(attachment_id, str)
            and attachment_id
            and isinstance(context_id, str)
            and context_id
        ):
            out[attachment_id] = context_id
    return out


def _matches_voice_label(link_label: str, file_name: str | None) -> bool:
    return bool(_VOICE_LABEL_RE.fullmatch(link_label)) or (
        bool(file_name) and link_label == file_name
    )


def _sub_outside_code(text: str, replace: Callable[[re.Match[str]], str]) -> str:
    fence: tuple[str, int, int] | None = None
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\r\n")
        prefix_match = _QUOTE_PREFIX_RE.match(raw)
        prefix = prefix_match.group(0) if prefix_match else ""
        depth = prefix.count(">")
        body = raw[len(prefix) :]
        if fence is not None and depth < fence[2]:
            fence = None
        if fence is not None:
            out.append(line)
            stripped = body.lstrip(" \t")
            closing = stripped.rstrip(" \t")
            if (
                depth == fence[2]
                and len(body) - len(stripped) <= 3
                and len(closing) >= fence[1]
                and set(closing) == {fence[0]}
            ):
                fence = None
            continue
        if open_match := _OPEN_FENCE_RE.match(body):
            marker, info = open_match.group(1), open_match.group(2)
            if marker[0] != "`" or "`" not in info:
                fence = (marker[0], len(marker), depth)
                out.append(line)
                continue
        out.append(_INLINE_CODE_OR_VOICE_RE.sub(replace, line))
    return "".join(out)


def _apply_voice_entries(
    text: str,
    entries: Sequence[object],
    by_attachment: Mapping[str, str] | None = None,
) -> str:
    lookup = by_attachment or {}
    keyed: dict[str, str] = {}
    unkeyed: list[tuple[str, str | None]] = []
    completed: list[str] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError
        status = _str(entry["status"])
        if status not in _VOICE_STATUSES:
            raise ValueError
        attachment_id = _maybe_str(entry.get("attachmentId"))
        file_name = _maybe_str(entry.get("fileName"))
        context_id = _maybe_str(entry.get("contextId")) or (
            lookup.get(attachment_id) if attachment_id else None
        )
        transcript = (_maybe_str(entry.get("text")) or "").strip()
        if status == "completed":
            if transcript:
                completed.append(transcript)
            continue
        label = VOICE_PENDING if status == "pending" else VOICE_FAILED
        if context_id:
            keyed[context_id] = label
        else:
            unkeyed.append((label, file_name))

    used_keys: set[str] = set()
    used_unkeyed: set[int] = set()

    def _replace(match: re.Match[str]) -> str:
        if match.group("code") is not None:
            return match.group(0)
        link_label, cid = match.group("label"), match.group("cid")
        if cid in keyed:
            used_keys.add(cid)
            return keyed[cid]
        for idx, (label, file_name) in enumerate(unkeyed):
            if idx not in used_unkeyed and _matches_voice_label(link_label, file_name):
                used_unkeyed.add(idx)
                return label
        return match.group(0)

    resolved = _sub_outside_code(text, _replace) if (keyed or unkeyed) else text
    remaining = [label for cid, label in keyed.items() if cid not in used_keys] + [
        label for idx, (label, _) in enumerate(unkeyed) if idx not in used_unkeyed
    ]
    existing_labels = {
        VOICE_PENDING: text.count(VOICE_PENDING),
        VOICE_FAILED: text.count(VOICE_FAILED),
    }
    extras: list[str] = [] if resolved.strip() else list(completed)
    for label in remaining:
        if existing_labels[label] > 0:
            existing_labels[label] -= 1
        else:
            extras.append(label)
    if not extras:
        return resolved
    return "\n".join(([resolved] if resolved.strip() else []) + extras)


def resolve_t3_voice_message(text: str, payload: Mapping[str, Any]) -> str:
    """Resolve archived T3 voiceTranscripts entries into user-visible message text."""
    entries = payload.get("voiceTranscripts")
    if entries is None:
        return text
    if not isinstance(entries, list):
        raise TypeError
    if not entries:
        return text
    return _apply_voice_entries(text, entries, _context_ids_by_attachment(payload))


def _decode_id_list(raw: object, pairs_hook: _PairsHook) -> tuple[str, ...]:
    if raw is None:
        return ()
    parsed = json.loads(_str(raw), object_pairs_hook=pairs_hook)
    if not isinstance(parsed, list):
        raise TypeError
    ids: list[str] = []
    for item in parsed:
        if not isinstance(item, str) or not item.strip():
            raise ValueError
        ids.append(clean_text(item))
    return tuple(ids)


def _decode_voice_json(raw: object, pairs_hook: _PairsHook) -> Mapping[str, Any] | None:
    if raw is None:
        return None
    parsed = json.loads(_str(raw), object_pairs_hook=pairs_hook)
    if not isinstance(parsed, Mapping):
        raise TypeError
    return clean_json_value(parsed)


class _TreeNode(NamedTuple):
    card_id: str
    seq: int
    role: str
    body: str
    quote: str | None
    parents: tuple[str, ...]
    merged: tuple[str, ...]
    consolidated_by: str | None


def _top_consolidator(card_id: str, by_id: Mapping[str, _TreeNode]) -> str | None:
    current: str | None = card_id
    seen: set[str] = set()
    while current is not None and current not in seen:
        seen.add(current)
        node = by_id.get(current)
        if node is None:
            return None
        if node.consolidated_by is None:
            return node.card_id
        current = node.consolidated_by
    return None


def decode_t3_design_tree(rows: list[dict[str, Any]], pairs_hook: _PairsHook) -> str:
    """Render visible fork_tree_chat_nodes rows into Design Tree Markdown."""
    if not rows:
        return ""
    nodes: list[_TreeNode] = []
    by_id: dict[str, _TreeNode] = {}
    for row in rows:
        card_id = clean_text(_str(row["id"]))
        if not card_id or card_id in by_id:
            raise ValueError
        seq = row["seq"]
        if type(seq) is not int:
            raise TypeError
        role = clean_text(_str(row["role"]))
        if not role:
            raise ValueError
        text = clean_text(_str(row["text"]))
        raw_quote = _maybe_str(row.get("quote"))
        quote = clean_text(raw_quote) if raw_quote else None
        parents = _decode_id_list(row.get("parents_json"), pairs_hook)
        merged = _decode_id_list(row.get("consolidated_from_json"), pairs_hook)
        raw_consolidated_by = _maybe_str(row.get("consolidated_by_id"))
        consolidated_by = (
            clean_text(raw_consolidated_by) if raw_consolidated_by else None
        )
        voice = _decode_voice_json(row.get("voice_json"), pairs_hook)
        if voice is not None and text.strip() in (VOICE_PENDING, VOICE_FAILED):
            text = ""
        body = _apply_voice_entries(text, (voice,)) if voice is not None else text
        node = _TreeNode(
            card_id=card_id,
            seq=seq,
            role=role,
            body=body,
            quote=quote,
            parents=parents,
            merged=merged,
            consolidated_by=consolidated_by,
        )
        nodes.append(node)
        by_id[card_id] = node

    hidden_target: dict[str, str] = {}
    for node in nodes:
        if node.consolidated_by is not None:
            target = _top_consolidator(node.card_id, by_id)
            if target is not None:
                hidden_target[node.card_id] = target

    visible = sorted(
        (node for node in nodes if node.consolidated_by is None),
        key=lambda node: (node.seq, node.card_id),
    )
    if not visible:
        return ""

    blocks = ["## Design Tree"]
    for node in visible:
        mapped_parents: list[str] = []
        for parent_id in node.parents:
            resolved_parent = hidden_target.get(parent_id, parent_id)
            target_node = by_id.get(resolved_parent)
            if (
                resolved_parent != node.card_id
                and target_node is not None
                and target_node.consolidated_by is None
                and resolved_parent not in mapped_parents
            ):
                mapped_parents.append(resolved_parent)
        heading = f"### {node.role.capitalize()} `{node.card_id}`"
        if mapped_parents:
            heading += " · Reply to " + ", ".join(f"`{pid}`" for pid in mapped_parents)
        if node.merged:
            heading += " · Consolidates " + ", ".join(f"`{cid}`" for cid in node.merged)
        blocks.append(heading)
        if node.quote:
            blocks.append("> " + node.quote.replace("\n", "\n> "))
        blocks.append(node.body)
    return "\n\n".join(blocks)
