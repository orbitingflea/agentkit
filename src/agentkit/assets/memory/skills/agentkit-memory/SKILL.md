---
name: agentkit-memory
description: Use when writing a memory item (`agentkit memory write`), including when the user asks to remember or correct something or you learn a durable non-code fact, reading memory items (`agentkit memory read`), inspecting channels or the L0 buffer (`agentkit memory list`), verifying primary sources (`agentkit memory source show`), moving facts to docs (`agentkit memory move`), or nudging background extraction (`agentkit memory nudge`).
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

Items are filed into `1..2` topic channels under `<pool>/v3/channels/*.md` (including always-scanned `global`), while unfiled items surface immediately in the derived L0 buffer. `agentkit memory list` prints one line per item:

`- <id> [<as_of>]: <keywords> | <summary>` (or `[new <as_of>]` for buffered items).

Delivered items show their full body, so they need no `read`. Unresolved conflicts deliver as paired groups with dates, bodies and source pointers. Verify both sides via `agentkit memory source show` before acting on a conflicted rule.

## Commands

Read another item using the `<session_id>` from the `[agentkit-memory]` header:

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

Write a new item when the user asks to remember or correct something, or when the conversation settles a durable non-code fact that the repository does not state:

```bash
agentkit memory write --session <session_id> --pool synced|local \
  --keywords <text> --summary <text> --body <text> --quote <text> [--quote <text>] [--revises <id>]
```

- One settled fact per item. Undecided proposals, guesses, and progress reports are not items.
- `--quote` is verbatim text from one message or tool call of this session. Tool output does not count. The quotes together must support every claim in the item.
- `synced` items hold on every machine and contain no machine-local paths or `l-*` IDs. Facts about this machine go to `local`.
- To correct an item, read it, then write the corrected fact with `--revises <id>`.

Queue a non-blocking extraction nudge instead when the user asks to forget something:

```bash
agentkit memory nudge --session <session_id> --reason "explicit user request"
```

## Talking to the User

The user cannot see memory items and is not aware of this system. Do not mention `agentkit memory`, internal item IDs, or memory hooks in replies to the user.
