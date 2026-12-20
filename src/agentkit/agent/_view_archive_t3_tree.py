"""T3 Code cold-archive Design Tree Markdown decoder."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, NamedTuple

from agentkit.agent._parse import clean_text
from agentkit.agent._view_text import require_str, strict_json_object
from agentkit.agent._view_voice import render_t3_tree_voice_text

_Row = dict[str, Any]


class _TreeNode(NamedTuple):
    card_id: str
    seq: int
    role: str
    body: str
    quote: str | None
    parents: tuple[str, ...]
    merged: tuple[str, ...]
    consolidated_by: str | None


def _id_list(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    parsed = json.loads(require_str(raw), object_pairs_hook=strict_json_object)
    if not isinstance(parsed, list):
        raise TypeError
    ids: list[str] = []
    for item in parsed:
        if not isinstance(item, str) or not item.strip():
            raise ValueError
        ids.append(clean_text(item))
    return tuple(ids)


def _visible_id(card_id: str, by_id: dict[str, _TreeNode]) -> str | None:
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


def _node_body(card_id: str, row: _Row, voices: Mapping[str, Mapping[str, Any]]) -> str:
    body = clean_text(require_str(row["text"]))
    raw_voice = row.get("voice_attachment_json")
    if raw_voice is None:
        return body
    voice = json.loads(require_str(raw_voice), object_pairs_hook=strict_json_object)
    if not isinstance(voice, dict):
        raise TypeError
    att_id = clean_text(require_str(voice["attachmentId"]))
    if not att_id:
        raise ValueError
    vt = voices.get(card_id)
    entry = vt.get(att_id) if isinstance(vt, Mapping) else None
    return clean_text(render_t3_tree_voice_text(body, entry))


def decode_t3_design_tree(
    rows: list[_Row], voices: Mapping[str, Mapping[str, Any]]
) -> str:
    """Decode archived fork_tree_chat_nodes rows into visible Design Tree Markdown."""
    nodes: list[_TreeNode] = []
    by_id: dict[str, _TreeNode] = {}
    for row in rows:
        card_id = clean_text(require_str(row["id"]))
        if not card_id or card_id in by_id:
            raise ValueError
        seq = row["seq"]
        if type(seq) is not int:
            raise TypeError
        role = clean_text(require_str(row["role"]))
        if not role:
            raise ValueError
        raw_quote = row.get("quote")
        quote = (
            clean_text(require_str(raw_quote)).strip() if raw_quote is not None else ""
        )
        raw_consolidated = row.get("consolidated_by_id")
        consolidated_by = (
            clean_text(require_str(raw_consolidated))
            if raw_consolidated is not None
            else ""
        )
        node = _TreeNode(
            card_id=card_id,
            seq=seq,
            role=role,
            body=_node_body(card_id, row, voices),
            quote=quote or None,
            parents=_id_list(row.get("parents_json")),
            merged=_id_list(row.get("consolidated_from_json")),
            consolidated_by=consolidated_by or None,
        )
        nodes.append(node)
        by_id[card_id] = node

    visible = sorted(
        (node for node in nodes if node.consolidated_by is None),
        key=lambda node: (node.seq, node.card_id),
    )
    if not visible:
        return ""
    blocks = ["## Design Tree"]
    for node in visible:
        mapped_parents = list(
            dict.fromkeys(
                target
                for parent_id in node.parents
                if (target := _visible_id(parent_id, by_id)) is not None
                and target != node.card_id
            )
        )
        heading = f"### {node.role.capitalize()} `{node.card_id}`"
        if mapped_parents:
            heading += " · Reply to " + ", ".join(f"`{pid}`" for pid in mapped_parents)
        if node.merged:
            heading += " · Consolidates " + ", ".join(f"`{cid}`" for cid in node.merged)
        blocks.append(heading)
        if node.quote:
            blocks.append("> " + node.quote.replace("\n", "\n> "))
        if node.body:
            blocks.append(node.body)
    return "\n\n".join(blocks)
