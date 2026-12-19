"""Export the stored cards of one T3 Design Tree in creation order."""

from __future__ import annotations

import json
import sqlite3

from agentkit.agent._errors import SessionViewError


def _references(raw: str | None) -> str:
    if raw is None:
        return ""
    ids = json.loads(raw)
    if not isinstance(ids, list) or not all(
        isinstance(item, str) and item.strip() for item in ids
    ):
        raise ValueError("Invalid Design Tree card references")
    return ", ".join(f"`{item}`" for item in ids)


def read_design_tree(db: sqlite3.Connection, thread_id: str) -> str:
    """Return the thread's full Markdown section, or an empty string for no tree."""
    try:
        columns = {
            row[1] for row in db.execute("PRAGMA table_info(fork_tree_chat_nodes)")
        }
        if not columns:
            return ""
        sources = (
            "consolidated_from_json" if "consolidated_from_json" in columns else "NULL"
        )
        rows = db.execute(
            f"""SELECT id, role, text, quote, parents_json, {sources}
                FROM fork_tree_chat_nodes WHERE thread_id = ? ORDER BY seq, id""",
            (thread_id,),
        )
        blocks = ["## Design Tree"]
        for card_id, role, text, quote, parents, merged in rows:
            heading = f"### {role.capitalize()} `{card_id}`"
            if replies := _references(parents):
                heading += f" · Reply to {replies}"
            if originals := _references(merged):
                heading += f" · Consolidates {originals}"
            blocks.append(heading)
            if quote:
                blocks.append("> " + quote.replace("\n", "\n> "))
            blocks.append(text)
        return "\n\n".join(blocks) if len(blocks) > 1 else ""
    except (sqlite3.Error, ValueError, RecursionError) as exc:
        raise SessionViewError("Could not read Design Tree snapshot") from exc
