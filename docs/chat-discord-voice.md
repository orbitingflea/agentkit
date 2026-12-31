---
type: Guide
title: "Discord voice channels"
description: "Let an agent listen in a Discord voice channel and answer in its text chat."
tags: [chat, voice, discord]
sources:
  - id: adapter
    resource: "../src/agentkit/chat/discord_voice.py"
    title: "Discord voice adapter"
  - id: cli
    resource: "../src/agentkit/chat/_discord_voice_cli.py"
    title: "Discord voice settings"
  - id: davey
    resource: "https://github.com/Snazzah/davey/blob/master/davey-python/CHANGELOG.md"
    title: "davey changelog, 0.2.0"
  - id: gateway
    resource: "https://github.com/Rapptz/discord.py/blob/v2.7.1/discord/gateway.py"
    title: "discord.py 2.7.1 voice gateway"
  - id: recv
    resource: "https://github.com/imayhaveborkedit/discord-ext-voice-recv"
    title: "discord-ext-voice-recv"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-31T00:26:38+00:00
status: stable
---

# Discord voice channels

`agentkit chat discord-voice` lets an agent listen in a Discord voice channel. It is separate from the text bridge (`agentkit chat discord`): it has its own command, config file, and optional dependencies. Both bridges can use the same bot account, because the text bridge ignores voice channels.

## Behavior

- **Join:** join the call, then mention the bot in the voice channel's text chat. The bot joins muted.
- **Listen:** each person's speech becomes a separate audio clip, cut at natural pauses and compressed to M4A (AAC) with `ffmpeg` (falling back to WAV if `ffmpeg` is unavailable). By default, 1.4 seconds of silence end a clip. Long speech is sent in parts before the person stops. Text in the voice channel's chat also reaches the agent while the bot is in the call.
- **Reply:** a fast agent and the thread's agent answer as one speaker, only in the chat of that voice channel and never aloud. See [Agents in live calls](chat.md#agents-in-live-calls). Speech does not require an answer. While the agent works, the chat shows that the bot is typing.
- **Leave:** the bot leaves when the last person leaves. Anyone with permission to disconnect members can remove it earlier. The agent has no command to leave.[^adapter]

The bot can be in one voice channel per server. Each voice channel keeps one agent thread, so a later call continues the same conversation.

## Setup

1. Install the extra with `python -m pip install '.[discord-voice]'`.
2. Enable the **Message Content** privileged intent for the bot, and give it the **View Channel**, **Connect**, **Send Messages**, **Attach Files**, and **Read Message History** permissions.
3. Copy [examples/discord-voice.json](../examples/discord-voice.json) and replace the placeholders.[^cli] Choose a model that accepts audio.
4. Start the bridge against a running T3 Code server:

```sh
export AGENTKIT_CHAT_DISCORD_TOKEN="<bot-token>"
export AGENTKIT_CHAT_T3_TOKEN="<t3-token>"
agentkit chat discord-voice --config /path/to/discord-voice.json
```

| Key | Meaning |
| --- | --- |
| `data_dir`, `socket_path` | Local storage and agent socket. Do not share them with another bridge. |
| `project` | Prefix of the chat project names. The default is `discord-voice`. |
| `guild_ids` | Servers where the bot may be used. |
| `allowed_user_ids` | Optional. Only these people can call the bot, and it ignores everyone else's speech and text. |
| `use_t3_turn_endpoint` | Optional (default `false`). At a short pause, ask T3 Code whether the person has finished, so a finished sentence reaches the agent sooner. Enable only against a T3 Code fork exposing `/api/fork/voice/turn-endpoint`. If T3 Code cannot prepare this check when the bridge starts, the bridge uses only the silence limit until it is restarted. |
| `voice` | Optional. Changes how speech is cut into clips, for example `{"pause_check_s": 0.6, "silence_commit_s": 1.4}`: the pause before the check above, and the silence that always ends a clip. [`VoiceSegmenterConfig`](../src/agentkit/chat/_voice_segmenter.py) lists every setting and its default. `sample_rate` must stay `16000`. |
| `t3code` | The same settings as in the [text bridge](chat-discord.md). |

## Limits

- Discord has no official API for receiving voice. This bridge uses the community library `discord-ext-voice-recv`[^recv] and decrypts Discord's end-to-end encryption (DAVE) with `davey`. A change on Discord's side can stop it from hearing.
- `davey` must stay below 0.2, because `discord.py` 2.7 does not make the extra calls that 0.2 needs to switch keys.[^davey][^gateway]
- If the bot cannot join, it says so in the chat. Mention it again to retry.[^adapter]
- Clips are recordings of people. Tell participants that the bot is listening, and follow the recording rules that apply to you.

[^adapter]: Discord voice adapter
[^cli]: Discord voice settings
[^davey]: davey changelog, 0.2.0
[^gateway]: discord.py 2.7.1 voice gateway
[^recv]: discord-ext-voice-recv
