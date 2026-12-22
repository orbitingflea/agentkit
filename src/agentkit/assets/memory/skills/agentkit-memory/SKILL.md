---
name: agentkit-memory
description: Use when reading memory items (`agentkit memory read`), inspecting channels or the L0 buffer (`agentkit memory list`), verifying primary sources (`agentkit memory source show`), moving facts to docs (`agentkit memory move`), or nudging background extraction (`agentkit memory nudge`).
---

# Agentkit memory

## Scope

`agentkit memory` stores durable cross-session non-code knowledge in two pools: `synced` (`s-<11-char base32>`) for shared facts and `local` (`l-<11-char base32>`) for machine-local facts. Workers use the CLI and leave pool files under `v3/` read-only.

## Structure

Each item under `<pool>/v3/items/<id>.md` carries:

- `id`: permanent host-namespaced identifier (`s-<11b32>` or `l-<11b32>`).
- `keywords`: context cues that match conversations, tools, or errors where the item applies.
- `summary`: one concise line stating the rule, preference, root cause, or operational fact.
- `as_of`: date (`YYYY-MM-DD` or `unknown`) of the newest asserting primary source.
- `sources`: anchored pointers to verbatim primary sources (transcripts, repository files, URLs, or issues).
- `body`: one atomic fact (`1..800` chars).

Items are filed into `1..2` topic channels under `<pool>/v3/channels/*.md` (including always-scanned `global`), while unfiled items surface immediately in the derived L0 buffer. Catalog lines appear as:

`- <id> [<as_of>]: <keywords> | <summary>` (or `[new <as_of>]` for buffered items).

Unresolved conflicts deliver as paired groups with dates and source pointers. Verify both sides via `agentkit memory source show` before acting on a conflicted rule.

## Commands

Read an injected item using the `<session_id>` from the `[agentkit-memory]` header:

```bash
agentkit memory read <id> --session <session_id>
```

Inspect the L0 buffer and channel summary, one channel, buffer only, or the full tree:

```bash
agentkit memory list
agentkit memory list --channel <slug>
agentkit memory list --buffer
agentkit memory list --tree
```

Verify the primary source excerpt behind an item or conflict:

```bash
agentkit memory source show <id>
```

Delete an item, or keep remaining facts, after a doc page states the fact (refuses unresolved conflicts):

```bash
agentkit memory move <id> --to <page>
agentkit memory move <id> --to <page> --keep-body <text> --keep-summary <text> --keep-keywords <text>
```

Queue a non-blocking extraction nudge when the user asks to remember, update, or forget something, or when a delegated task uncovers a durable non-code fact:

```bash
agentkit memory nudge --session <session_id> --reason "explicit user request"
```

## Talking to the User

The user cannot see memory items and is not aware of this system. Do not mention `agentkit memory`, internal item IDs, or memory hooks in replies to the user.
