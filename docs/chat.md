---
type: Reference
title: "agentkit chat"
description: "How chat threads reach agent sessions, with the Core, Router, adapter and command-line contracts."
tags: [chat]
sources:
  - id: router-store
    resource: "../src/agentkit/chat/_router_store.py"
    title: "Router subscription store"
  - id: router-core
    resource: "../src/agentkit/chat/_router_core.py"
    title: "Delivery program lookup and protocol"
  - id: router-engine
    resource: "../src/agentkit/chat/_router_engine.py"
    title: "Router turns and session rebuilds"
  - id: delivery-core
    resource: "../delivery-core/README.md"
    title: "Decisions of the chat router"
  - id: port
    resource: "../src/agentkit/chat/_adapter_port.py"
    title: "Adapter capabilities"
  - id: external
    resource: "../src/agentkit/chat/_external.py"
    title: "External backends"
  - id: t3-runtime
    resource: "../src/agentkit/chat/_t3_runtime.py"
    title: "T3 Code runtime"
  - id: t3-voice
    resource: "../src/agentkit/chat/_t3_voice.py"
    title: "T3 Code voice calls"
  - id: t3-bridge
    resource: "../src/agentkit/chat/_t3_bridge.py"
    title: "T3 Code bridge"
  - id: web
    resource: "../src/agentkit/chat/_web_cli.py"
    title: "Web bridge settings"
  - id: web-server
    resource: "../src/agentkit/chat/web.py"
    title: "Web server"
  - id: app-config
    resource: "../src/agentkit/chat/_app_config.py"
    title: "Shared bridge settings"
  - id: status-feed
    resource: "../src/agentkit/chat/_subprocess.py"
    title: "Status feed process supervision"
generated:
  by: claude-code/claude-opus-5-6
  at: 2027-01-01T13:31:04+00:00
status: stable
---

# agentkit chat

`agentkit chat` connects chat threads to agent sessions. Run `agentkit chat --help` for session commands and `agentkit chat t3 --help` for the T3 Code bridge. The Python API lives in `agentkit.chat`.

The core needs only Python 3.11 or later. From the repository root, install `pip install '.[t3code]'` for the T3 Code, web, Zulip, or WeCom bridge (WeCom encrypted media decryption also requires the `openssl` CLI on `PATH`). Use `pip install '.[discord]'` for Discord.

## Architecture

- **Session-free `Core` and external `Router`:**
  - `Core(data_dir=..., adapter=...)` stores threads and messages and handles platform `Adapter` I/O without knowing about agent sessions or runtimes.
  - `Router(core, *, runtime, data_dir, system_prompt=DEFAULT_SYSTEM_PROMPT, max_open_threads=None, externals=())` owns runtime sessions, the agent IPC server, external backends, and many-to-many subscription rows. It runs one [`agentkit-delivery-core`](../delivery-core/README.md) (on `PATH`, or at `AGENTKIT_DELIVERY_CORE_BIN`), which decides who gets which messages, which posts must stop, and when typing signs change. The rows are stored atomically at `<data_dir>/router/subscriptions.json` (version 2; the router refuses to start on any other version and leaves the file as it is).[^router-store][^router-core]
- **Flat file store:**
  - `Thread` (`id`, `key`, `title`, `status: open | done`, `follow: bool = True` persisted only when `false`, optional `title_auto: int | None`, `adoption_floor: int | None`) is stored atomically at `<data_dir>/<project>/threads/<id>.json`. Internal `Thread.id` stays inside Core and Router and never crosses the Adapter boundary.
  - `Message` (`id`, `role: user | agent`, `text`, `ts`, optional `reply_to`, `reply_hint`, `files`, `author_id`, `addressed: bool = True`, `blocks_post: bool = True`, `voice_part`) is built from an append-only JSONL log at `<data_dir>/<project>/threads/<id>.jsonl` (`add`, `edit`, and `delete` records, which also store platform `ext_id`; `addressed` and `blocks_post` are persisted only when `false`). The bytes of inbound attachments are copied to `<data_dir>/<project>/threads/<id>.files/<message_id>/` before the message is logged; `files` holds only their names. Reads recover from an unterminated trailing line and subsequent appends truncate the torn tail cleanly.
- **Stable internal `msg_id` vs. platform `ext_id`:** Agents address messages by per-thread unguessable IDs (`m-<seq>-<6hex>`). Core maps `msg_id <-> ext_id` internally for replies, edits, and deletes so adapters do not maintain ID tables. Multi-message adapters raise `PartialDelivery(ext_id, cause)` on post-mutation failure or `DeliveryUnknown(cause, visible_ext_id)` when platform state is uncertain so Core records surviving or uncertain platform IDs.
- **Incremental wake and cold rebuild:** Inbound human messages are logged in Core; addressed messages (`addressed=True`, default) reopen `done` threads and wake each subscribed session with unread messages since its cursor (excluding self-authored posts, splitting across turns when bounded by `max_turn_files`, with continuation lines indented by 2 spaces). Setting `blocks_post=False` on an addressed message (used by live voice clips) keeps it waking and reopening without raising `PostConflict` against an in-flight post, and the post does not advance cursors past it. Passive context messages (`addressed=False`) are stored without waking sessions, reopening `done` threads, or triggering `PostConflict`, and are delivered with the next addressed batch. Delivery cursors advance after a turn succeeds or the agent posts, but a post never moves one past undelivered files. A failed turn waits for the next addressed message. The next addressed message starts a session in a thread without subscribers. On `SessionInvalidError`, a new session takes over the subscriptions and gets up to 50 earlier messages before the unread ones; `edit --last` still works.[^delivery-core][^router-engine]

## Core and Router Contracts

### Adapter (`key`-only)

- **Inbound (`-> Core / Router`):**
  - `router.on_message(project, key, text, title=None, **opts) -> None` (or split commit/wake via `router.ingest_message(...) -> Ingested` and `router.dispatch_ingested(ingested) -> None`, with optional `ext_id`, `reply_to_ext_id`, `reply_fallback`, `reply_hint`, `addressed`, `blocks_post`, `voice_part`, `title_fixed`, `adoption_floor`)
  - `core.receive(project, key, text, title=None, **opts) -> tuple[Thread, Message, str, bool]`
  - `core.on_close(project, key) -> bool` and `core.on_rename(project, old_key, new_key, new_title=None, *, adopt_title=False, keep_shown=(), thread_id=None) -> bool`
  - `core.list_threads(project) -> list[ThreadSummary]`, `core.list_messages(project, key, *, limit=None) -> list[Message]`, and `core.thread_log(project, thread_id) -> ThreadLog`
- **Outbound (`Core ->`, using each thread's up-to-date `key`):**[^port]
  - `adapter.send(project, key, text) -> str` (returns opaque `ext_id` or `""`; adapters with `supports_reply = True` accept `reply_to: str | None = None`, and adapters with `supports_files = True` accept `files: Sequence[tuple[str, io.BufferedIOBase]] = ()`)
  - `adapter.edit(project, key, msg_id, text) -> str | None` (receives stored `ext_id`; adapters can also accept `has_files: bool = False`, accept `allow_append: bool = False` when `supports_edit_append = True`, and return an updated `ext_id`)
  - Optional `adapter.delete(project, key, msg_id) -> None` and `adapter.can_edit(ext_id, text, *, allow_append=False) -> bool`
  - Optional `adapter.notify(project, key, text) -> None` (falls back to `adapter.send`)
  - Optional `adapter.set_busy(project, key, busy) -> None`, `adapter.set_status(project, key, status) -> None`, `adapter.title_changed(project, key) -> None`, `adapter.on_change(project, key) -> None`
  - Optional `adapter.create_thread(project, title) -> AbstractContextManager[str]` (yields the new platform `key` while gating concurrent inbound events until Core commits the thread and opener)
  - Optional `adapter.list_channels() -> Sequence[Channel]` and `adapter.owns_project(channel) -> bool`

### Agent Actions (Python API and Neutral CLI)

- **Core API:** `ensure_thread`, `post` / `post_by_id` (with `expected_last_msg_id` raising `PostConflict(unread)`), `edit` / `edit_by_id` / `edit_last_by_id`, `delete`, `read`, `list_channels`, `list_all_threads`, `list_thread_rows`, `resolve_thread`, `read_thread`, `open_thread`, `update_thread`, `sync_display_statuses`, and `set_title`.
- **Router API:** `subscribe`, `unsubscribe`, `subscriptions_for`, `subscribers_of`, `bind_thread`, `open_thread`, `session(session_id) -> SessionActions | None`, `notify_session`, `set_session_busy`, `thread_busy(thread_id) -> bool`, and `dispatch_command`.
- **Neutral CLI (`agentkit chat`, authenticated via per-turn token over a local Unix socket):**
  - `agentkit chat post --after <msg_id|none> [--reply-to <msg_id>] [--file <path>] [--force-no-edit] [--thread <id_or_key>] [--channel <id>] [text | -]` — delivers text and optional local attachments (passed as file descriptors), checks causal read proof `--after` on local threads, rejects overlapping duplicate reposts unless `--force-no-edit` is set, and prints `msg_id`.
  - `agentkit chat edit [<msg_id> | --last] <text | -> [--thread <id_or_key>] [--channel <id>]` — edits a previous agent message in place (or the latest agent message with `--last`).
  - `agentkit chat delete <msg_id> [--thread <id_or_key>] [--channel <id>]` — deletes a previously posted agent message.
  - `agentkit chat list [--channel <id>] [--all] [--status open|done|all] [--search <words>] [--since <when>] [--until <when>] [--limit <N>]` — lists threads grouped under channel headers on a unified recency timeline across local and external backends (default `--limit 30`, hard max `200`).
  - `agentkit chat read [--thread <id_or_key>] [--channel <id>] [--limit <N>]` — reads the subscribed thread or any visible thread across channels.
  - `agentkit chat open-thread --title <title> [--prompt <instruction>] [--channel <id>] [--subscribe] [--file <path>] [text | -]` — opens a thread and prints its platform `key`.
  - `agentkit chat subscribe <thread> [--channel <id>]`, `agentkit chat unsubscribe [thread] [--channel <id>]`, `agentkit chat thread-id`, and `agentkit chat update-thread [--status open|done] [--follow on|off]` (at least one flag required; `follow` is independent of `status` and `unsubscribe`).

### Runtime and External Backends

- **Runtime:** `runtime.start(system_prompt) -> str` and `runtime.turn(session_id, input_text, env) -> None`. Setting `max_file_bytes` enables `files` in `turn` as open `(name, file)` pairs; optional `max_turn_files` caps attachments per turn. Setting `takes_voice_parts` enables `voice_part` in `turn`, which is passed when every message of the turn is a part of the same utterance. `Router.on_message`/`ingest_message` accept `files` and raise `ValueError` before storing if unsupported, empty, oversized, or over `max_turn_files`. Raw output stays private; only explicit `post`, `edit`, and `delete` reach chat.
- **ExternalBackend:** `list_channels() -> list[Channel]`, `list_threads(channel=None, *, status="open", limit=None) -> ThreadPage`, `read_thread(...)`, `post(...)`, and `open_thread(...)`. External backend errors are isolated per backend during cross-channel `list` and fallback `read`.[^external]

## Optional Integrations

### T3 Code (`agentkit[t3code]`)

- `T3Runtime(base_url=..., project_id=..., provider=..., model=..., token=..., system_prompt=..., reply_hint=..., hidden=True)` creates T3 Code threads and dispatches turns with `deliveryIntent: "auto"`, raising `SessionInvalidError` on missing, deleted, or archived threads. By default (`hidden=True`), new threads send `"hidden": true` on `thread.create` so T3 Code servers with a Hidden shelf keep bridge threads out of the main sidebar, while official T3 Code servers without that field ignore it. Set `"hidden": false` in a bridge's `t3code` config section (or `hidden=False` on `T3Runtime`) to omit the field and show new threads in the main sidebar. Existing threads are unaffected. `T3Runtime` uploads up to 100 inbound files per turn (10 MiB max each, `timeout` per file) and attaches them to the turn.[^t3-runtime][^app-config]
- `T3Bridge(router, socket_path=..., resolve_open_project=..., validate_bind_session=...)` serves a `0o600` local Unix socket routing `T3CODE_THREAD_ID` to `Router.dispatch_command` on a single-user local host. Unsubscribed callers can run `list`, `read --thread ...`, `feed --thread ...`, `subscribe` and `unsubscribe` across allowed channels, `open-thread` in an external channel or when `resolve_open_project` is configured, and `post` to a named thread in an external channel.[^t3-bridge]
- `agentkit chat t3 [--socket <path>] <subcommand> ...` forwards CLI commands to `T3Bridge` (`--socket` or `AGENTKIT_CHAT_T3_SOCKET`).

#### Read-only chat feed

Run `agentkit chat t3 feed [--thread <id_or_key>] [--channel <id>] [--role all|agent] [--limit N]` to print one JSON snapshot. A viewer can repeat the command without posting, subscribing or marking messages as read. Use `--thread` for any visible thread stored by this bridge. Without it, the caller must have exactly one subscription. Use `--channel` with `--thread` to resolve a shared key. External backends that only supply formatted history do not support the feed.

The `feed` request accepts `thread`, `channel`, `role` and `limit`. It returns `thread_id`, `title`, `status` (`open` or `done`), `busy` and `messages`. The router reports `busy: true` during session startup or typing, or when a subscribed session is active, busy, or awaiting its T3 shell update after dispatch. A session shared by several threads signals activity in each. Each message contains only `id`, `role`, `text` and `ts`. Edits replace the text and deleted messages disappear.

Use `--role agent` to mirror only posted replies. The default `all` includes user messages. A positive `--limit N` selects the last N matching messages in chronological order.

### Discord, Zulip and WeCom

Each platform has its own command, config file and page: [Discord](chat-discord.md), [Zulip](chat-zulip.md) and [WeCom](chat-wecom.md). Live calls use separate connectors for [Discord voice channels](chat-discord-voice.md), [Zoom and Google Meet](chat-meeting.md) and [Zoom Web](chat-zoom-web.md).

### Agents in live calls

T3 Code can put a second, faster agent next to the agent of a call's thread. Both hear every message. The fast agent answers at once and cannot change files, and the thread's agent does the work and gives the results. New speech stops the fast agent, but the thread's agent keeps working.

- **One speaker:** T3 Code decides which agent may write, and refuses text that is out of date. The bridge receives only the allowed text, posts it in the call's chat, and tells T3 Code whether it arrived. Late text never goes to the chat of another call.[^t3-voice]
- **Speech:** each clip reaches T3 Code as a voice message with its length. A server with voice transcription gives an agent whose model does not accept audio the words instead.
- **Long speech:** the bridge sends the first parts of long speech while the person still talks. T3 Code learns which clips belong together and which one ends the speech. Until the last part arrives, the thread's agent only prepares without changing files and says nothing. Then it answers all parts as one message. Speech that reaches the length limit of the bridge ends there, and what follows counts as new speech. If other messages reach T3 Code together with a part, the agent can answer at once.
- **Settings:** the fast agent and its model are set in T3 Code under **Settings → Voice**. It is on for meetings by default. When it is off or its model is unavailable, the thread's agent answers alone.
- **Older T3 Code:** a server without voice calls gets plain messages, and its agent answers with `agentkit chat t3 post`. The bridge checks this again at each message. An agent that follows more than one chat also gets plain messages.

### Web UI (`agentkit chat web`)

- `WebAdapter` and `WebServer` provide a zero-dependency HTTP/SSE chat frontend with bearer-token authentication, DNS-rebinding origin checks, attachment streaming, and in-memory notices.
- `agentkit chat web --config <path>` (or `AGENTKIT_CHAT_WEB_CONFIG`) runs the web server wired to `Core`, `Router`, `T3Runtime`, `T3Bridge`, and optional `autotitle`. `AGENTKIT_CHAT_WEB_TOKEN` holds the bearer token, which only a loopback `host` can omit.[^web-server] The `t3code` section accepts only `base_url` and `timeout`, because this bridge attaches to T3 Code threads that already exist.[^web][^app-config]

### Auto-Title (`agentkit.chat.autotitle`) and Status Feed (`status_feed`)

- `AutoTitleWatcher(core, ..., generate=..., milestones=(1, 5), quiet_seconds=25.0)` polls thread logs via `Core` and titles open bot-owned threads (`Thread.title_auto is not None`) using `core.set_title`. Generators return `SetTitle(title)`, `KeepTitle()`, or `NoResult()`. `CommandTitleGenerator` runs a local CLI over stdin without a shell and terminates its process group on timeout or shutdown.
- `StatusFeedWatcher(core, command, *, startup_timeout=10.0, restart_delay=1.0, max_restart_delay=30.0)` supervises a command that emits one complete JSON map `{thread_id: status}` per stdout line and reconciles prefixes via `core.sync_display_statuses`. It needs Linux.[^status-feed]

## Known Limitations

- **Inbound platform edits and deletes:** Human messages are logged append-only as received; inbound `on_edit` and `on_delete` sync is not implemented.
- **Cross-frontend editing:** `agentkit chat edit` forwards stored `ext_id` values to the active adapter; editing messages created under a prior adapter with an incompatible ID space is unsupported.
- **Adapter write callbacks:** Core appends messages after `adapter.send` or `adapter.edit` returns, so adapters should not call `list_messages()` from inside those callbacks.

## Development

```bash
pip install -e ".[dev]"
black --check src/agentkit/chat tests/chat
ruff check src/agentkit/chat tests/chat
pyrefly check src/agentkit/chat tests/chat
pytest -q tests/chat
```

[^router-store]: Router subscription store
[^router-core]: Delivery program lookup and protocol
[^router-engine]: Router turns and session rebuilds
[^delivery-core]: Decisions of the chat router
[^port]: Adapter capabilities
[^external]: External backends
[^t3-runtime]: T3 Code runtime
[^t3-bridge]: T3 Code bridge
[^t3-voice]: T3 Code voice calls
[^web]: Web bridge settings
[^web-server]: Web server
[^app-config]: Shared bridge settings
[^status-feed]: Status feed process supervision
