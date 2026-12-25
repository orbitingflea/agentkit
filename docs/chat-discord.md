---
type: Guide
title: "Discord text bridge"
description: "Set up the Discord bot that connects server threads to agent sessions, and know how it behaves."
tags: [chat, discord]
sources:
  - id: adapter
    resource: "../src/agentkit/chat/discord.py"
    title: "Discord adapter"
  - id: ingest
    resource: "../src/agentkit/chat/_discord_ingest.py"
    title: "Discord inbound events"
  - id: names
    resource: "../src/agentkit/chat/_names_model.py"
    title: "Rename limits"
  - id: cli
    resource: "../src/agentkit/chat/_discord_cli.py"
    title: "Discord settings"
  - id: example
    resource: "../examples/discord.json"
    title: "Example Discord configuration"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T09:33:17+00:00
status: stable
---

# Discord text bridge

`Core`, `Router`, `T3Runtime` and the other shared parts are described in [agentkit chat](chat.md).

## Setup

To run the Discord bridge against a local T3 Code server:

1. In the Discord Developer Portal, enable the **Message Content** privileged intent for your bot and invite it to a private server with permissions to read messages, read message history, send messages, send messages in threads, attach files, create public threads, and manage threads.
2. Copy [examples/discord.json](../examples/discord.json) and fill in `data_dir`, `socket_path`, `guild_ids`, `allowed_user_ids`, `default_channel_id`, and `t3code`.[^example] Keep `guild_ids` and `allowed_user_ids` scoped to trusted servers and users.
3. Keep or remove the three optional sections in the template: `status_feed` streams task state prefixes (`--require-root` expects an existing task directory created by `agentkit task create`), `taskboard` registers the `/taskboard` slash command, and `autotitle` names new threads (the template command runs `agentkit run` with the `claude` CLI, `ANTHROPIC_API_KEY`, and Bubblewrap on Linux).
4. Export `AGENTKIT_CHAT_DISCORD_TOKEN` (and `AGENTKIT_CHAT_T3_TOKEN` when T3 Code requires authentication) and run `agentkit chat discord --config <path>` (or set `AGENTKIT_CHAT_DISCORD_CONFIG`).

## Behavior

- `DiscordAdapter(token=..., guild_ids=..., allowed_user_ids=None, respond="all", project=..., default_channel_id=None, title_hold=0.0, taskboard=None)` bridges Discord Gateway events to `Router` and `Core` via `adapter.bind(router)`. `guild_ids` defines the visibility boundary (`owns_project`); each parent channel maps to `<project>-<guild_id>-<channel_id>` and private threads are ignored.
- `@mention` in a text or announcement channel opens a public thread; in tracked threads, `respond="all"` (default) routes every follow-up in arrival order without re-mentioning, whereas `respond="mention"` stores plain follow-ups as passive context (`addressed=False`) and wakes the agent only on `@bot` mentions or direct replies to bot messages. Startup and reconnect reconciliation catches up missed messages above each thread's `adoption_floor`, reconciles active thread titles via `NameSync`, and closes offline-archived threads; live renames and archive/unarchive events arrive through `on_raw_thread_update`. Outbound `send` splits messages past 2000 characters, allows user pings, disables `@everyone` and role pings, and preserves reply targets and attachment chunks during multi-chunk edits.[^adapter][^ingest]
- `NameSync` serializes title and status renames from the ledger `<data_dir>/names.json`, within Discord's 2-renames-per-10-minutes limit. `set_status` renders `blocked` (`🔔`), `in_progress` (`⏩`), and `done` (`✅`) prefixes after stillness delays whereas Core titles stay free of bot prefixes.[^names]
- `agentkit chat discord` runs `DiscordAdapter`, `Core`, `Router`, `T3Runtime`, `T3Bridge`, `T3FailureWatcher`, and the configured optional `status_feed`, `autotitle`, and `taskboard` in one process.[^cli]

[^adapter]: Discord adapter
[^ingest]: Discord inbound events
[^names]: Rename limits
[^cli]: Discord settings
[^example]: Example Discord configuration
