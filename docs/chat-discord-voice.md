# Discord voice channels

`agentkit chat discord-voice` lets an agent listen in a Discord voice channel. It is separate from the text bridge (`agentkit chat discord`): it has its own command, config file, and optional dependencies. Both bridges can use the same bot account, because the text bridge ignores voice channels.

## Behavior

- **Join:** join the call, then mention the bot in the voice channel's text chat. The bot joins muted.
- **Listen:** each person's speech becomes a separate audio clip, cut at natural pauses. Long speech is sent in parts before the person stops. Text in the voice channel's chat also reaches the agent while the bot is in the call.
- **Reply:** the agent writes only in the chat of that voice channel, and never speaks. Speech does not require an answer.
- **Leave:** the bot leaves when the last person leaves. Anyone with permission to disconnect members can remove it earlier. The agent has no command to leave.

The bot can be in one voice channel per server. Each voice channel keeps one agent thread, so a later call continues the same conversation.

## Setup

1. Install the extra with `python -m pip install '.[discord-voice]'`.
2. Enable the **Message Content** privileged intent for the bot, and give it the **View Channel**, **Connect**, **Send Messages**, **Attach Files**, and **Read Message History** permissions.
3. Copy [examples/discord-voice.json](../examples/discord-voice.json) and replace the placeholders. Choose a model that accepts audio.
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
| `t3code` | The same settings as in the [text bridge](chat.md). |

## Limits

- Discord has no official API for receiving voice. This bridge uses the community library `discord-ext-voice-recv` and decrypts Discord's end-to-end encryption (DAVE) with `davey`. A change on Discord's side can stop it from hearing.
- `davey` must stay below 0.2, because `discord.py` 2.7 does not make the extra calls that 0.2 needs to switch keys.
- Joining can occasionally stall. The bot then says in the chat that it could not join; mention it again. A missing **Connect** permission gives the same message after about a minute.
- After a lost voice connection, the bot can miss about 30 seconds of speech before it hears again.
- Clips are recordings of people. Tell participants that the bot is listening, and follow the recording rules that apply to you.
