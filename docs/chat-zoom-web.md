---
type: Guide
title: "Zoom Web"
description: "Connect a visible Chrome tab in a Zoom call to an agent, with meeting audio and chat."
tags: [chat, voice, zoom]
sources:
  - id: adapter
    resource: "../src/agentkit/chat/zoom_web.py"
    title: "Zoom Web adapter"
  - id: audio
    resource: "../src/agentkit/chat/_zoom_web_audio.py"
    title: "Zoom Web audio capture"
  - id: cdp
    resource: "../src/agentkit/chat/_zoom_web_cdp.py"
    title: "Chrome launcher and DevTools client"
generated:
  by: claude-code/claude-opus-5-6
  at: 2027-01-01T14:26:25+00:00
status: stable
---

# Zoom Web (`agentkit chat zoom-web`)

`agentkit chat zoom-web` is a standalone connector that links a visible Chrome Zoom Web tab to `agentkit chat` (`Core`, `Router`, and `T3Runtime`) without speaking aloud. A fast agent and the thread's agent answer as one speaker. See [Agents in live calls](chat.md#agents-in-live-calls).

## Requirements

- Python 3.11+ with `agentkit[t3code]` (`websockets>=15`).
- A local `google-chrome` or `chromium` binary running in a real visible browser session (never headless).
- Linux PulseAudio or PipeWire with `pactl` and `parec` on `PATH` when `audio_capture` is `true` (the default). Set `"audio_capture": false` to run chat-only without audio capture.

## Usage

1. Copy [examples/zoom-web.json](../examples/zoom-web.json) and configure `data_dir`, `socket_path`, and `t3code`.
2. Export `AGENTKIT_CHAT_T3_TOKEN` when T3 Code requires authentication.
3. Run `agentkit chat zoom-web --config <path>` (or set `AGENTKIT_CHAT_ZOOM_WEB_CONFIG`).
4. Sign in, handle any verification prompt, and click Join manually in the visible Chrome window.
5. Keep the in-meeting Chat panel open to read incoming meeting chat (the connector clicks Chat once after joining if the panel starts closed).

When the host ends the meeting or removes the connector, the connector delivers the last speech and chat, closes the Chrome window that it opened, and exits. Start it again for the next meeting. It keeps running in a waiting room, when the connection drops, and when the page reloads.[^adapter]

Managed launches create an isolated per-process null audio sink (`PULSE_SINK`) so only that Chrome window's meeting audio streams at 16 kHz mono PCM16 into the shared voice segmenter and attaches compressed M4A (AAC) clips (falling back to WAV when `ffmpeg` is unavailable) to T3 Code turns.[^audio] Active speaker labels and in-meeting chat are read and posted over loopback Chrome DevTools Protocol (CDP).[^cdp] A chat message is stored once, by Zoom's own message ID. Where the page has no such ID, a page reload stores the visible messages again as history, which does not wake the agent.[^adapter]

[^adapter]: Zoom Web adapter
[^audio]: Zoom Web audio capture
[^cdp]: Chrome launcher and DevTools client
