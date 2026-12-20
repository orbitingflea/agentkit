---
name: agentkit-store
description: Use when uploading or fetching arbitrary artifacts across machines/sandboxes (`agentkit store put` / `get`), resolving unified conversation IDs (`agentkit store resolve`), or reading remote session views (`agentkit store view`).
---

# Agentkit Store

`agentkit store` reads credentials automatically from `~/.agentkit/config.json`; never pass tokens on the command line.

## Arbitrary artifacts

```bash
agentkit store put <file-or-stdin> [--filename NAME] [--id art_...]   # prints art_<32hex>
agentkit store get <art_id> [-o <path>]                                # download bytes
agentkit store meta <art_id> [--json]                                  # metadata and aliases
```

Share the returned `art_<32hex>` ID with another machine or agent so it can fetch the artifact without extra permission setup.

## Cross-machine transcripts

```bash
agentkit store resolve <any-id> [--namespace t3|claude|codex|antigravity|chat]
agentkit store view <any-id> [--view messages|trace|activity] [--limit N]
agentkit store push-session <jsonl-path-or-t3-thread-id>
agentkit store sync
```
