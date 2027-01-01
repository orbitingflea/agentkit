---
type: Guide
title: "Live meetings (Zoom and Google Meet)"
description: "Connect an Attendee server so an agent can listen to Zoom and Google Meet calls and answer in meeting chat."
tags: [chat, voice, meeting]
sources:
  - id: adapter
    resource: "../src/agentkit/chat/meeting.py"
    title: "Meeting adapter"
  - id: cli
    resource: "../src/agentkit/chat/_meeting_cli.py"
    title: "Meeting settings and join command"
  - id: zoom-oauth
    resource: "../src/agentkit/chat/_meeting_zoom_oauth.py"
    title: "Zoom OAuth callback and deauthorization webhook"
  - id: attendee
    resource: "https://github.com/attendee-labs/attendee"
    title: "Attendee"
generated:
  by: claude-code/claude-opus-5-6
  at: 2027-01-01T13:31:04+00:00
status: stable
---

# Live meetings (Zoom and Google Meet)

`agentkit chat meeting` connects an external [Attendee](https://github.com/attendee-labs/attendee) server to Zoom and Google Meet calls.[^attendee] It runs separately from the text bridges, listens to per-participant audio as compressed M4A clips (falling back to WAV if `ffmpeg` is unavailable), and replies only in meeting chat.

## Behavior

- **Join:** invite the bot from any T3 Code thread with `agentkit chat meeting join <url>`. By default it binds `T3CODE_THREAD_ID`; pass `--new-thread` to start a new T3 thread.
- **Listen:** each speaker's 16 kHz audio is sliced on natural pauses via `MultiSpeakerSegmenter` and forwarded as M4A (AAC) attachments (falling back to WAV when `ffmpeg` is unavailable), alongside inbound meeting chat messages (`[chat] Speaker: ...`). Long speech is sent in parts before the person stops, so the agent can [prepare early](chat.md#agents-in-live-calls).
- **Reply:** a fast agent and the thread's agent answer as one speaker, only in meeting chat and never aloud. See [Agents in live calls](chat.md#agents-in-live-calls). Meeting chat messages cannot be edited or deleted.[^adapter]
- **Access:** the meeting thread has full access to tools and files, so an agent can act on what any participant says. To make it ask first, set `"runtime_mode": "approval-required"` in `t3code`.
- **Leave:** participants remove the bot or end the call in Zoom or Google Meet. No leave command is exposed to the agent. The thread takes another meeting after the last one ended; until then its agent can still read the ended meeting, but cannot post there.

## Setup

1. Install the extra with `python -m pip install '.[t3code]'`.
2. Run an Attendee server reachable from this host and expose `webhook_url` (HTTP POST) and `websocket_url` (WebSocket) back to the bridge.
3. Copy [examples/meeting.json](../examples/meeting.json) and replace the placeholders. Choose a model that accepts audio.
4. Start the bridge against a running T3 Code server:

```sh
export AGENTKIT_CHAT_ATTENDEE_API_KEY="<attendee-api-key>"
export AGENTKIT_CHAT_MEETING_SECRET="<fixed-webhook-and-ws-secret>"
export AGENTKIT_CHAT_T3_TOKEN="<t3-token>"
export AGENTKIT_CHAT_ZOOM_SECRET_TOKEN="<optional-zoom-webhook-secret-token>"
agentkit chat meeting --config /path/to/meeting.json
```

| Key | Meaning |
| --- | --- |
| `data_dir`, `socket_path`, `control_socket_path` | Local storage, agent chat socket, and local `join` Unix socket. |
| `project`, `bot_name` | Chat project name (default `meeting`) and display name in the call. |
| `attendee_url`, `webhook_url`, `websocket_url` | Attendee base URL and the callback URLs Attendee calls back into. |
| `webhook_listen`, `websocket_listen` | Local bind host and port for the webhook HTTP and audio WebSocket listeners. |
| `zoom_oauth_connection_user_id` | Optional Attendee Zoom OAuth connection user ID for Zoom on-behalf-of (OBF) tokens; omitted for Google Meet guest joins. |
| `zoom_oauth_redirect_uri` | Optional public Zoom OAuth redirect URL; serves `GET` at its path on `webhook_listen` and exchanges authorization codes with Attendee. |
| `use_t3_turn_endpoint` | Optional (default `false`). Enable only against a T3 Code fork exposing `/api/fork/voice/turn-endpoint`. |
| `t3code`, `autotitle` | Same settings as for the [Discord text bridge](chat-discord.md), except that `autotitle` does not accept `title_hold`. |

## Notes

- Set a fixed `AGENTKIT_CHAT_MEETING_SECRET` so active bots stay authenticated across bridge restarts; omitting it generates a random per-process token.[^cli]
- Set `AGENTKIT_CHAT_ZOOM_SECRET_TOKEN` to serve Zoom's signed `endpoint.url_validation` and `app_deauthorized` webhooks on `POST /zoom/deauthorize` (and readiness `GET /zoom/deauthorize`) on `webhook_listen`, deleting matching Zoom OAuth connections in Attendee.[^zoom-oauth]
- Invite a bot with `agentkit chat meeting join <url>`. Without `--socket` or `AGENTKIT_CHAT_MEETING_SOCKET`, it checks `AGENTKIT_CHAT_MEETING_CONFIG`, `~/.config/agentkit-chat-meeting/config.json`, and `~/.local/share/agentkit-chat-meeting/meeting.sock` (respecting `XDG_CONFIG_HOME` and `XDG_DATA_HOME`).[^cli]
- Clips are recordings of participants. Inform participants that the bot is listening and follow applicable recording rules.

[^attendee]: Attendee
[^adapter]: Meeting adapter
[^cli]: Meeting settings and join command
[^zoom-oauth]: Zoom OAuth callback and deauthorization webhook
