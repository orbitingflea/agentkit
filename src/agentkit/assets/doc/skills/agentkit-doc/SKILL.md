---
name: agentkit-doc
description: OKF doc rules. Use when reading, writing, or organizing doc pages, or moving facts from memory to docs.
---

# Agentkit doc

Follow OKF v0.2 in [`OKF-SPEC.md`](OKF-SPEC.md). Give every page except `index.md` and `log.md` a `description`. For links, follow the rules in the docs folder's `index.md` instead of `OKF-SPEC.md`; if `index.md` states none, match existing links in the docs folder.

## Pages and memory

- Group facts on a page only when using one almost always requires the rest and they go stale together. Leave other facts in memory.
- Keep each fact in one place, either a page or a memory item. Link to it elsewhere.
- When moving memory into pages, decide per fact, not per topic. If a fact belongs on a page, update the page if needed, confirm the page states it, then remove it with `agentkit memory move <id> --to <page>` (pass `--keep-body`, `--keep-summary`, and `--keep-keywords` if anything else remains). Leave other facts and workflow rules in memory.
- When a newer-dated memory item conflicts with a page, trust the memory item.

## State and records

- Unless a page is `log.md` or has `type: Record`, describe only the current state, and update the page as soon as you confirm a change.
- Keep a past decision or result worth reusing as `type: Record` only when it meets the Pages and memory rules; otherwise leave it in memory. Correct the record's errors, but do not update it for later events. When a decision is replaced, set `status: deprecated` and link the replacement.

## Content

- Treat a list as complete only if it states `Complete as of <date>, checked against <source>`.
- Keep an exact value, name, or ID only if a reader needs it to act. Put evidence in `sources`, not the body.
