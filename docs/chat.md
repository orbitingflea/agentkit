# agentkit chat

`agentkit chat` connects chat threads to agent sessions. Run `agentkit chat --help` for session commands and `agentkit chat t3 --help` for the T3 Code bridge. The Python API lives in `agentkit.chat`.

The core needs only Python 3.11 or later. From the repository root, install `pip install '.[t3code]'` for the T3 Code, web, Zulip, or WeCom bridge (WeCom encrypted media decryption also requires the `openssl` CLI on `PATH`). Use `pip install '.[discord]'` for Discord.

## Architecture

- **Session-free `Core` and external `Router`:**
  - `Core(data_dir=..., adapter=...)` stores threads and messages and handles platform `Adapter` I/O without knowing about agent sessions or runtimes.
  - `Router(core, *, runtime, data_dir, system_prompt=DEFAULT_SYSTEM_PROMPT, max_open_threads=None, externals=())` owns runtime sessions, the agent IPC server, per-session turn locks, external backends, and many-to-many subscription rows stored atomically at `<data_dir>/router/subscriptions.json` (version 2 schema with `thread_id`, `session_id`, `cur`, `fresh`, `as_id`, and `sub_gen`, migrating version 1 files with a `subscriptions.v1.json` backup).
- **Flat file store (zero SQL, zero Core runtime dependencies):**
  - `Thread` (`id`, `key`, `title`, `status: open | done`, `follow: bool = True` persisted only when `false`, optional `title_auto: int | None`, `adoption_floor: int | None`) is stored atomically at `<data_dir>/<project>/threads/<id>.json`. Internal `Thread.id` stays inside Core and Router and never crosses the Adapter boundary.
  - `Message` (`id`, `role: user | agent`, `text`, `ts`, optional `reply_to`, `reply_hint`, `files`, `author_id`, `addressed: bool = True`) is built from an append-only JSONL log at `<data_dir>/<project>/threads/<id>.jsonl` (`add`, `edit`, and `delete` records, which also store platform `ext_id`; `addressed` is persisted only when `false`). The bytes of inbound attachments are copied to `<data_dir>/<project>/threads/<id>.files/<message_id>/` before the message is logged; `files` holds only their names. Reads recover from an unterminated trailing line and subsequent appends truncate the torn tail cleanly.
  - Core depends only on the Python 3.11+ standard library (`dependencies = []`). Platform and harness SDKs live in optional `pyproject.toml` extras.
- **Stable internal `msg_id` vs. platform `ext_id`:** Agents address messages by per-thread unguessable IDs (`m-<seq>-<6hex>`). Core maps `msg_id <-> ext_id` internally for replies, edits, and deletes so adapters do not maintain ID tables. Multi-message adapters raise `PartialDelivery(ext_id, cause)` on post-mutation failure or `DeliveryUnknown(cause, visible_ext_id)` when platform state is uncertain so Core records surviving or uncertain platform IDs.
- **Incremental wake and cold rebuild:** Inbound human messages are logged in Core; addressed messages (`addressed=True`, the default) reopen `done` threads and wake each subscribed session with all unread messages since its cursor (excluding self-authored posts, with continuation lines indented by 2 spaces so column-0 `[msg_id]` headers stay unambiguous). Passive context messages (`addressed=False`) are stored without waking sessions, reopening `done` threads, or triggering `PostConflict`, and are delivered with the next addressed batch. Delivery cursors advance after a turn succeeds or the agent posts, but a post never moves one past a user message whose files are undelivered. When a thread has no subscribers, Router starts a new session on the next addressed human message. On `SessionInvalidError`, Router starts a fresh session seeded with up to 50 earlier messages before the unread delta and transfers subscriptions (preserving `as_id` so `edit --last` continues to work across rebuilds).

## Core and Router Contracts

### Adapter (`key`-only)

- **Inbound (`-> Core / Router`):**
  - `router.on_message(project, key, text, title=None, **opts) -> None` (or split commit/wake via `router.ingest_message(...) -> Ingested` and `router.dispatch_ingested(ingested) -> None`, with optional `ext_id`, `reply_to_ext_id`, `reply_fallback`, `reply_hint`, `addressed`, `title_fixed`, `adoption_floor`)
  - `core.receive(project, key, text, title=None, **opts) -> tuple[Thread, Message, str, bool]` and `core.receive_by_id(project, thread_id, text, **opts)`
  - `core.on_close(project, key) -> bool` and `core.on_rename(project, old_key, new_key, new_title=None, *, adopt_title=False, keep_shown=(), thread_id=None) -> bool`
  - `core.list_threads(project) -> list[ThreadSummary]`, `core.list_messages(project, key, *, limit=None) -> list[Message]`, and `core.thread_log(project, thread_id) -> ThreadLog`
- **Outbound (`Core ->`, using each thread's up-to-date `key`):**
  - `adapter.send(project, key, text) -> str` (returns opaque `ext_id` or `""`; adapters with `supports_reply = True` accept `reply_to: str | None = None`, and adapters with `supports_files = True` accept `files: Sequence[tuple[str, io.BufferedIOBase]] = ()`)
  - `adapter.edit(project, key, msg_id, text) -> str | None` (receives stored `ext_id`; adapters can also accept `has_files: bool = False`, accept `allow_append: bool = False` when `supports_edit_append = True`, and return an updated `ext_id`)
  - Optional `adapter.delete(project, key, msg_id) -> None`
  - Optional `adapter.notify(project, key, text) -> None` (falls back to `adapter.send`)
  - Optional `adapter.set_busy(project, key, busy) -> None`, `adapter.set_status(project, key, status) -> None`, `adapter.title_changed(project, key) -> None`, `adapter.on_change(project, key) -> None`
  - Optional `adapter.create_thread(project, title) -> AbstractContextManager[str]` (yields the new platform `key` while gating concurrent inbound events until Core commits the thread and opener)
  - Optional `adapter.list_channels() -> Sequence[Channel]` and `adapter.owns_project(channel) -> bool`

### Agent Actions (Python API and Neutral CLI)

- **Core API:** `ensure_thread`, `post` / `post_by_id` (with `expected_last_msg_id` raising `PostConflict(unread)`), `edit` / `edit_by_id` / `edit_last`, `delete`, `read`, `list_channels`, `list_all_threads`, `list_thread_rows`, `resolve_thread`, `read_thread`, `format_thread_list`, `open_thread`, `update_thread`, `set_display_status`, `sync_display_statuses`, and `set_title`.
- **Router API:** `subscribe`, `unsubscribe`, `subscriptions_for`, `subscribers_of`, `bind_thread`, `open_thread`, `session(session_id) -> SessionActions | None`, `notify_session`, `set_session_busy`, and `dispatch_command`.
- **Neutral CLI (`agentkit chat`, authenticated via per-turn token over a local Unix socket):**
  - `agentkit chat post --after <msg_id|none> [--reply-to <msg_id>] [--file <path>] [--force-no-edit] [--thread <id_or_key>] [--channel <id>] [text | -]` — delivers text and optional local attachments (passed as file descriptors), checks causal read proof `--after` on local threads, rejects overlapping duplicate reposts unless `--force-no-edit` is set, and prints `msg_id`.
  - `agentkit chat edit [<msg_id> | --last] <text | -> [--thread <id_or_key>] [--channel <id>]` — edits a previous agent message in place (or the latest agent message with `--last`).
  - `agentkit chat delete <msg_id> [--thread <id_or_key>] [--channel <id>]` — deletes a previously posted agent message.
  - `agentkit chat list [--channel <id>] [--all] [--status open|done|all] [--search <words>] [--since <when>] [--until <when>] [--limit <N>]` — lists threads grouped under channel headers on a unified recency timeline across local and external backends (default `--limit 30`, hard max `200`, pipe-safe guidance notes on `stderr`, and channel suggestions on unknown `--channel`).
  - `agentkit chat read [--thread <id_or_key>] [--channel <id>] [--limit <N>]` — reads the subscribed thread or any visible thread across channels (continuation lines are indented by 2 spaces so column-0 `[msg_id]` headers stay unambiguous).
  - `agentkit chat open-thread --title <title> [--prompt <instruction>] [--channel <id>] [--subscribe] [--file <path>] [text | -]` — opens a thread and prints its platform `key`.
  - `agentkit chat subscribe <thread> [--channel <id>]`, `agentkit chat unsubscribe [thread] [--channel <id>]`, `agentkit chat thread-id`, and `agentkit chat update-thread [--status open|done] [--follow on|off]` (at least one flag required; `follow` is independent of `status` and `unsubscribe`).

### Runtime and External Backends

- **Runtime:** `runtime.start(system_prompt) -> str` and `runtime.turn(session_id, input_text, env) -> None`. A runtime that sets `max_file_bytes` also accepts `files` in `turn`, as open `(name, file)` pairs. `Router.on_message` and `Router.ingest_message` take `files` (paths or open `(name, file)` pairs) from a frontend, and raise `ValueError` before storing anything if the runtime takes no files or a file is empty or over the limit. Raw runtime output stays private; only explicit `post`, `edit`, and `delete` calls reach chat.
- **ExternalBackend:** `list_channels() -> list[Channel]`, `list_threads(channel=None, *, status="open", limit=None) -> ThreadPage`, `read_thread(...)`, `post(...)`, and `open_thread(...)`. External backend errors are isolated per backend during cross-channel `list` and fallback `read`.

## Optional Integrations

### T3 Code (`agentkit[t3code]`)

- `T3Runtime(base_url=..., project_id=..., provider=..., model=..., token=..., system_prompt=..., reply_hint=...)` creates T3 Code threads and dispatches turns with `deliveryIntent: "auto"`, raising `SessionInvalidError` on missing, deleted, or archived threads. It uploads inbound files of up to 10 MiB each, with `timeout` applied per file, and attaches them to the turn.
- `T3Bridge(router, socket_path=..., resolve_open_project=..., validate_bind_session=...)` serves a `0o600` local Unix socket routing `T3CODE_THREAD_ID` to `Router.dispatch_command` on a single-user local host. Unsubscribed callers can run read-only `list` and `read --thread ...` across allowed channels and `open-thread` when `resolve_open_project` is configured.
- `agentkit chat t3 [--socket <path>] <subcommand> ...` forwards CLI commands to `T3Bridge` (`--socket` or `AGENTKIT_CHAT_T3_SOCKET`).

### Discord (`agentkit[discord]`)

To run the Discord bridge against a local T3 Code server:

1. In the Discord Developer Portal, enable the **Message Content** privileged intent for your bot and invite it to a private server with permissions to read messages, read message history, send messages, send messages in threads, attach files, create public threads, and manage threads.
2. Copy [examples/discord.json](../examples/discord.json) and fill in `data_dir`, `socket_path`, `guild_ids`, `allowed_user_ids`, `default_channel_id`, and `t3code`. Keep `guild_ids` and `allowed_user_ids` scoped to trusted servers and users.
3. Keep or remove the three optional sections in the template: `status_feed` streams task state prefixes (`--require-root` expects an existing task directory created by `agentkit task create`), `taskboard` registers the `/taskboard` slash command, and `autotitle` names new threads (the template command runs `agentkit run` with the `claude` CLI, `ANTHROPIC_API_KEY`, and Bubblewrap on Linux).
4. Export `AGENTKIT_CHAT_DISCORD_TOKEN` (and `AGENTKIT_CHAT_T3_TOKEN` when T3 Code requires authentication) and run `agentkit chat discord --config <path>` (or set `AGENTKIT_CHAT_DISCORD_CONFIG`).

- `DiscordAdapter(token=..., guild_ids=..., allowed_user_ids=None, respond="all", project=..., default_channel_id=None, title_hold=0.0, taskboard=None)` bridges Discord Gateway events to `Router` and `Core` via `adapter.bind(router)`. `guild_ids` defines the visibility boundary (`owns_project`); each parent channel maps to `<project>-<guild_id>-<channel_id>` and private threads are ignored.
- `@mention` in a text or announcement channel opens a public thread; in tracked threads, `respond="all"` (default) routes every follow-up in arrival order without re-mentioning, whereas `respond="mention"` stores plain follow-ups as passive context (`addressed=False`) and wakes the agent only on `@bot` mentions or direct replies to bot messages. Startup and reconnect reconciliation catches up missed messages above each thread's `adoption_floor`, reconciles active thread titles via `NameSync`, and closes offline-archived threads; live renames and archive/unarchive events arrive through `on_raw_thread_update`. Outbound `send` splits messages past 2000 characters, allows user pings, disables `@everyone` and role pings, and preserves reply targets and attachment chunks during multi-chunk edits (with tail-append support and `PartialDelivery` / `DeliveryUnknown` recovery).
- `NameSync` serializes title and status renames through a single-loop REST reconciler backed by `<data_dir>/names.json` (version 2 ledger, guarded by `names.lock`) within Discord's 2-renames-per-10-minutes limit. `set_status` renders `blocked` (`🔔`), `in_progress` (`⏩`), and `done` (`✅`) prefixes after stillness delays whereas Core titles stay free of bot prefixes.
- `agentkit chat discord` runs `DiscordAdapter`, `Core`, `Router`, `T3Runtime`, `T3Bridge`, `T3FailureWatcher`, and the configured optional `status_feed`, `autotitle`, and `taskboard` (guild slash command rendering a read-only Components V2 card) in one process.

### Web UI (`agentkit chat web`)

- `WebAdapter` and `WebServer` provide a zero-dependency HTTP/SSE chat frontend with bearer-token authentication, DNS-rebinding origin checks, attachment streaming, and in-memory notices.
- `agentkit chat web --config <path>` (or `AGENTKIT_CHAT_WEB_CONFIG`) runs the web server wired to `Core`, `Router`, `T3Runtime`, `T3Bridge`, and optional `autotitle`.

### Zulip (`agentkit chat zulip`)

- `ZulipAdapter(credentials=..., streams=(), listen_public_streams=False, listen_private_streams=False, blocked_stream_ids=(), read_public_streams=False, read_private_streams=False, read_streams=(), blocked_read_stream_ids=(), allowed_user_ids=None, allow_guests=False, project="zulip", adopt_history=30, operator_user_id=None)` bridges allowed Zulip channels over stdlib HTTP (`urllib.request`, no redirect forwarding, zero extra runtime dependencies) to `Router` and `Core` via `adapter.bind(router)`. `listen_public_streams` and `listen_private_streams` control whether bot-subscribed public and private (`invite_only`) streams are listened to by default (`respond="all"`, `all_topics=False`); `streams` acts as the allowlist and per-stream override list for both public and private streams (optional when either default switch is `True`), and `blocked_stream_ids` excludes streams from default listening (overlapping `streams` and `blocked_stream_ids`, or empty `streams` with both switches `False`, fails fast). Subscriptions and stream privacy stay live from `/register` and `subscription`/`stream` events; each allowed stream maps to `<project>-<stream_id>`, and DMs remain ignored.
- Orthogonal read-only scope (`read_public_streams`, `read_private_streams`, `read_streams`, `blocked_read_stream_ids`, validated with no overlap between `read_streams` and `blocked_read_stream_ids`) exposes `ZulipAdapter.read_backend` (`ZulipReadBackend`, prefix `<project>-ro`, sub-channels `<project>-ro:<stream_id>`, labels `#<name> (read-only)`) as an `ExternalBackend` wired into `Router.externals` by `agentkit chat zulip`. Read-only streams exclude active listen streams, never wake sessions or write Core JSONL, enforce live policy on `list_channels`/`list_threads`/`read_thread`, read topic history via stream+topic `narrow` with speaker attribution and absolutized `/user_uploads/` links, map `✔ ` topics to `done`, and reject `open_thread`/`post`.
- Each Zulip topic maps to one human-owned `agentkit chat` `Thread` (`title_fixed=True`, exact topic key including `✔ ` when resolved), adopted on the first direct `@mention` or quote-reply to the bot with up to `adopt_history` preceding messages stored as passive context (`addressed=False`). Inbound messages carry sanitized `[@**Full Name|user_id**]` speaker headers (and `(bot)` for other bots), absolutized `/user_uploads/` links, and `/near/<id>` reply references (`supports_reply=True`). Streams default to `respond: "all"` (`all_topics: false`), while `respond: "mention"` keeps a stream strictly mention-only and `all_topics: true` auto-adopts new named topics. The realm's empty/default topic (`empty_topic_display_name`, case-insensitive, including its resolved `✔ ` form) always requires a direct `@mention` or quote-reply to adopt or wake, even when `respond: "all"` or `all_topics: true`. Joined named topics in `respond: "all"` streams follow subsequent eligible human messages while `status == "open"` and `follow` is `True` (suppressing typing indicators on non-mention wakes). Agents mute or resume a topic with `update-thread --follow off|on` (not `unsubscribe` or `--status done`); muted topics log non-mention messages passively (`addressed=False`, no wake) and automatically re-enable `follow=True` on the next eligible `@mention` or quote-reply.
- A single ordered event consumer runs `register -> offline rename check (batch message_ids on Zulip 10+ with single-ID fallback) -> per-stream catch-up from the highest inbound user ext_id -> live /events poll`, handling same-stream renames, topic merges (printable `<old> [merged-<msg_id>]` tombstone), partial splits, cross-stream closes, `local_message_id` send echoes, and `BAD_EVENT_QUEUE_ID` recovery. Outbound `send`/`edit`/`delete` support quote-reply prefixes (`@_**Name|id** [↪](...)`), file uploads via `POST /api/v1/user_uploads` (`supports_files=True`), `open-thread` via `create_thread` (deduplicated against existing stream topics, with optional `operator_user_id` mention on the first post), wildcard/group mention neutralization, `max_message_length` splitting, single HTTP 429 retry within `send_timeout`, `local_id` reconciliation before raising `DeliveryUnknown` on 5xx/transport errors, and edit-window enforcement in `can_edit` (preserving reply prefixes and upload links on edit).
- `agentkit chat zulip --config <path>` (or `AGENTKIT_CHAT_ZULIP_CONFIG`) runs `ZulipAdapter`, `Core`, `Router`, `T3Runtime`, `T3Bridge` (with `resolve_open_project=adapter.resolve_channel_project`), and `T3FailureWatcher` using `AGENTKIT_CHAT_ZULIP_RC` (path to a dedicated bot `.zuliprc`) and optional `AGENTKIT_CHAT_T3_TOKEN` (requires `agentkit[t3code]` for T3 Code).

### WeCom (`agentkit chat wecom`)

- `WeComAdapter` connects to the WeCom AI Bot WebSocket gateway (`aibot_subscribe` plus `ping` heartbeats) and maps each internal group (`chatid`) and direct message (`from.userid`) to its own `<project>-group-<hash>` / `<project>-dm-<hash>` project with one thread, so unrelated chats stay out of initial prompts.
- Inbound `aibot_msg_callback` messages carry `text`, `voice`, `image`, `file`, `video`, `mixed`, and `quote` payloads. The adapter deduplicates them by `msgid`, drops senders outside `allowed_user_ids` when it is set, and saves decrypted media under `<data_dir>/wecom_media/`. Outbound `send` splits markdown into 4000-byte chunks and uploads attachments; sent messages cannot be edited, deleted, or sent as quote replies.
- **Group history (optional):** The gateway delivers only group messages that mention the bot. Set `AGENTKIT_CHAT_WECOM_MSG_MCP_URL` to the WeCom Message MCP endpoint to read the rest:
  - A mention first stores the messages missed since the last sync, at most `lookback_days` (1 to 7, default 7) back, as passive context, then wakes the agent.
  - A mention or bot reply also starts an active window. New group messages in it wake the agent without a mention, polled every 10 seconds for 15 minutes and then every 30 seconds for 15 more. The `history_poll` config object sets `fast_interval`, `fast_window`, `slow_interval`, `slow_window`, `lookback_days`, and `timeout`; setting both windows to `0` turns polling off.
  - History applies `allowed_user_ids` before it skips messages the WebSocket already delivered, matched by type and time (within 30 seconds for equal text, 3 seconds for media). AMR voice files become WAV when `ffmpeg` is available. Sync cursors persist in `<data_dir>/wecom_history_state.json`.
- `agentkit chat wecom --config <path>` (or `AGENTKIT_CHAT_WECOM_CONFIG`) runs the adapter with `Core`, `Router`, the T3 Code stack, and optional `autotitle`, using `AGENTKIT_CHAT_WECOM_BOT_ID`, `AGENTKIT_CHAT_WECOM_SECRET`, and optional `AGENTKIT_CHAT_T3_TOKEN`. Agents on one bridge can read all its chats, so `allowed_user_ids` does not isolate users; run separate bots for that.

### Auto-Title (`agentkit.chat.autotitle`) and Status Feed (`status_feed`)

- `AutoTitleWatcher(core, ..., generate=..., milestones=(1, 5), quiet_seconds=25.0)` polls thread logs via `Core` and titles open bot-owned threads (`Thread.title_auto is not None`) using `core.set_title`. Generators return `SetTitle(title)`, `KeepTitle()`, or `NoResult()`. `CommandTitleGenerator` runs a local CLI over stdin without a shell and terminates its process group on timeout or shutdown.
- `StatusFeedWatcher(core, command, *, startup_timeout=10.0, restart_delay=1.0, max_restart_delay=30.0)` supervises a command that emits one complete JSON map `{thread_id: status}` per stdout line and reconciles prefixes via `core.sync_display_statuses`.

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
