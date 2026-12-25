---
type: Guide
title: "WeCom bridge"
description: "Connect a WeCom AI bot to agent sessions, read group history, and isolate its users."
tags: [chat, wecom]
sources:
  - id: adapter
    resource: "../src/agentkit/chat/wecom.py"
    title: "WeCom adapter"
  - id: wire
    resource: "../src/agentkit/chat/_wecom_wire.py"
    title: "WeCom limits and history settings"
  - id: history
    resource: "../src/agentkit/chat/_wecom_history.py"
    title: "WeCom group history"
  - id: bridge
    resource: "../src/agentkit/chat/_t3_bridge.py"
    title: "T3 Code bridge trust model"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T13:06:54+00:00
status: stable
---

# WeCom bridge

`Core`, `Router`, `T3Runtime` and the other shared parts are described in [agentkit chat](chat.md).

- `WeComAdapter` connects to the WeCom AI Bot WebSocket gateway (`aibot_subscribe` plus `ping` heartbeats) and maps each internal group (`chatid`) and direct message (`from.userid`) to its own `<project>-group-<hash>` / `<project>-dm-<hash>` project with one thread, so unrelated chats stay out of initial prompts.
- Inbound `aibot_msg_callback` messages carry `text`, `voice`, `image`, `file`, `video`, `mixed`, and `quote` payloads. The adapter deduplicates them by `msgid`, drops senders outside `allowed_user_ids` when it is set, and saves decrypted media under `<data_dir>/wecom_media/`. Outbound `send` splits markdown into 4000-byte chunks and uploads attachments; sent messages cannot be edited, deleted, or sent as quote replies.[^adapter]
- **Group history (optional):** The gateway delivers only group messages that mention the bot. Set `AGENTKIT_CHAT_WECOM_MSG_MCP_URL` to the WeCom Message MCP endpoint to read the rest:
  - A mention first stores the messages missed since the last sync, at most `lookback_days` (1 to 7, default 7) back, as passive context, then wakes the agent.
  - A mention or bot reply also starts an active window. New group messages in it wake the agent without a mention, polled every 10 seconds for 15 minutes and then every 30 seconds for 15 more. The `history_poll` config object sets `fast_interval`, `fast_window`, `slow_interval`, `slow_window`, `lookback_days`, and `timeout`; setting both windows to `0` turns polling off.[^wire]
  - A callback and its history copy share no id, so the bridge pairs them by type, equal text without spaces, and a time within 30 seconds, whoever sent them. Messages without text never pair. `allowed_user_ids` applies before pairing. AMR voice files become WAV when `ffmpeg` is available.
  - Each message is stored first, and the sync state in `<data_dir>/wecom_history_state.json` is saved after it. A crash between the two can store a message twice but cannot skip it. The bridge assumes that the history lists a message within 3 minutes, or before any newer message; it misses one that comes later than both.[^history]
- `agentkit chat wecom --config <path>` (or `AGENTKIT_CHAT_WECOM_CONFIG`) runs the adapter with `Core`, `Router`, the T3 Code stack, and optional `autotitle`, using `AGENTKIT_CHAT_WECOM_BOT_ID`, `AGENTKIT_CHAT_WECOM_SECRET`, and optional `AGENTKIT_CHAT_T3_TOKEN`. Agents on one bridge can read all its chats, so `allowed_user_ids` does not isolate users. Separate bots isolate them only when each also runs under its own Unix account or host, because any process of the account can use the bridge socket and data directory.[^bridge]

[^adapter]: WeCom adapter
[^wire]: WeCom limits and history settings
[^history]: WeCom group history
[^bridge]: T3 Code bridge trust model
