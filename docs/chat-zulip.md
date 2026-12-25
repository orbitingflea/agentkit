---
type: Guide
title: "Zulip bridge"
description: "Choose which Zulip channels the agent listens to or only reads, and know how topics map to threads."
tags: [chat, zulip]
sources:
  - id: adapter
    resource: "../src/agentkit/chat/zulip.py"
    title: "Zulip adapter"
  - id: settings
    resource: "../src/agentkit/chat/_zulip_settings.py"
    title: "Zulip settings"
  - id: ingest
    resource: "../src/agentkit/chat/_zulip_ingest.py"
    title: "Zulip inbound events"
  - id: read
    resource: "../src/agentkit/chat/_zulip_read.py"
    title: "Zulip read-only channels"
  - id: cli
    resource: "../src/agentkit/chat/_zulip_cli.py"
    title: "Zulip command"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T09:33:17+00:00
status: stable
---

# Zulip bridge

`Core`, `Router`, `T3Runtime` and the other shared parts are described in [agentkit chat](chat.md).

- `ZulipAdapter(credentials=..., streams=(), listen_public_streams=False, listen_private_streams=False, blocked_stream_ids=None, read_public_streams=False, read_private_streams=False, read_streams=(), blocked_read_stream_ids=(), allowed_user_ids=None, allow_guests=False, project="zulip", adopt_history=30, operator_user_id=None)` bridges allowed Zulip channels to `Router` and `Core` via `adapter.bind(router)`. `listen_public_streams` and `listen_private_streams` control whether bot-subscribed public and private (`invite_only`) streams are listened to by default (`respond="all"`, `all_topics=False`); `streams` acts as the allowlist and per-stream override list for both public and private streams (optional when a default switch is on), and `blocked_stream_ids` excludes streams from default listening. Changes to subscriptions and stream privacy apply live; each allowed stream maps to `<project>-<stream_id>`, and DMs remain ignored.[^settings]
- Orthogonal read-only scope (`read_public_streams`, `read_private_streams`, `read_streams`, `blocked_read_stream_ids`) exposes `ZulipAdapter.read_backend` (channels `<project>-ro:<stream_id>`) as an `ExternalBackend` wired into `Router.externals` by `agentkit chat zulip`. Read-only streams exclude active listen streams, never wake sessions or store messages, map `✔ ` topics to `done`, and reject `open_thread`/`post`.[^read]
- Each Zulip topic maps to one human-owned `agentkit chat` `Thread` (`title_fixed=True`, exact topic key including `✔ ` when resolved), adopted on the first direct `@mention` or quote-reply to the bot with up to `adopt_history` preceding messages stored as passive context (`addressed=False`). Inbound messages carry a sanitized `[@**Full Name|user_id**]` speaker header. Streams default to `respond: "all"` (`all_topics: false`), while `respond: "mention"` keeps a stream strictly mention-only and `all_topics: true` auto-adopts new named topics. The realm's empty/default topic (`empty_topic_display_name`, case-insensitive, including its resolved `✔ ` form) always requires a direct `@mention` or quote-reply to adopt or wake, even when `respond: "all"` or `all_topics: true`. Joined named topics in `respond: "all"` streams follow subsequent eligible human messages while `status == "open"` and `follow` is `True` (suppressing typing indicators on non-mention wakes unless an eligible `@mention` or quote-reply arrives during the turn). Agents mute or resume a topic with `update-thread --follow off|on` (not `unsubscribe` or `--status done`); muted topics log non-mention messages passively (`addressed=False`, no wake) and automatically re-enable `follow=True` on the next eligible `@mention` or quote-reply.[^ingest]
- One ordered event consumer handles topic renames, merges, splits, and closes. After a restart it first catches up on missed renames and messages. It reads every channel first and then handles the missed messages in the order they were sent, so a failed read loses none. A channel with no saved message starts after the newest message saved for any channel. A channel that Zulip refuses to show is skipped with a warning. A thread follows its first message to another topic only when no other message of the thread is left in the old topic. Outbound messages support quote replies, file uploads, and edits within the realm's edit window; they are split at `max_message_length`, and wildcard and group mentions are neutralized, except in code of a post that fits in one message. `open-thread` creates a topic whose name does not clash with an existing one and, with `operator_user_id`, mentions that user in the first post. A send whose result stays unknown raises `DeliveryUnknown`.[^adapter]
- `agentkit chat zulip --config <path>` (or `AGENTKIT_CHAT_ZULIP_CONFIG`) runs `ZulipAdapter`, `Core`, `Router`, `T3Runtime`, `T3Bridge` (with `resolve_open_project=adapter.resolve_channel_project`), and `T3FailureWatcher` using `AGENTKIT_CHAT_ZULIP_RC` (path to a dedicated bot `.zuliprc`) and optional `AGENTKIT_CHAT_T3_TOKEN` (requires `agentkit[t3code]` for T3 Code).[^cli]

[^adapter]: Zulip adapter
[^settings]: Zulip settings
[^ingest]: Zulip inbound events
[^read]: Zulip read-only channels
[^cli]: Zulip command
