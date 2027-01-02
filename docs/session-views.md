---
type: Guide
title: "Session transcripts"
description: "Read the transcript of an agent session from local files, T3, an archive or the artifact store, and follow new entries with a cursor."
tags: [agent, sessions, transcripts]
sources:
  - id: archive
    resource: "../src/agentkit/agent/_view_archive_config.py"
    title: "Transcript archive settings"
  - id: store-sessions
    resource: "../src/agentkit/_store_access/_sessions.py"
    title: "Store names of sessions"
  - id: bookmark
    resource: "../session-reader/bookmark/specs/Lib.antt"
    title: "Proven cursor rules"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-31T05:36:40+00:00
status: stable
---

# Session transcripts

`agentkit view` and the functions that read sessions need the native `agentkit-session-reader` ([setup](agent.md#headless-launcher-python)).

## Views

- `agentkit view <target>` (and `agentkit.agent.read_session_view(...)`) reads local 3-CLI JSONL transcripts or forwards T3 thread IDs to `t3 thread show` at `messages`, `trace`, or `activity` granularity. Passing a T3 thread ID reads that logical session's main event stream by default. When a local transcript path or local thread ID is missing, it can fall back to an externally configured transcript archive via `--archive-dir` / `--archive-index`, `AGENTKIT_TRANSCRIPT_ARCHIVE_DIR` / `AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX`, or `transcriptArchive` (`dir` / `index`) in `~/.agentkit/config.json`. Archive fallback is disabled by default when none of these are set.[^archive] Then a machine that is connected to an [artifact store](store-aliases.md) reads the missing session from there.
- `agentkit view <thread-id> --runners` (and `agentkit.agent.list_session_runners(...)`) lists the logical session's runners (`main`, `voice`, and any added worker runners) and their confirmed physical native sessions from local T3 SQLite, `sessionViewV1.runners`, cold `t3thread1` archives, or the artifact store. Older T3 databases and responses without logical-session tables or runner columns still work and report the implicit `main` runner.
- `agentkit view <thread-id> --runner <name-or-id>` reads one runner's physical thread trace, and `--native-session <session-id>` (or `<provider>:<session-id>`) opens the raw native JSONL transcript of a confirmed physical session from local disk, cold archive, or the artifact store.
- When a logical session maps to multiple physical native sessions during cold-archive or artifact-store fallback, `agentkit view` prefers the logical main log (`t3-trace`, `t3`, or `t3thread1`) first. If no logical main log exists, pass `--native-session <id>` to inspect one physical session or `--merge-native` to merge all confirmed physical sessions chronologically.
- `agentkit view <target> --view messages` includes chat replies with a literal body and a successful send receipt in the transcript, as well as successful `send_to_user` / `message_user` replies (hiding the `[SILENT]` sentinel). Confirmed edits replace the original text in place. Local T3 views use the messages and receipts returned by `t3 thread show --json`. The dialogue limit applies after merging edits. Linked environments use their own server's messages.
- `--view messages` shows the spoken replies of a voice call (`voice_speak`) as assistant messages, with only the text that the user heard. T3 does this for its live threads, and agentkit does it for T3 archives and local Claude transcripts. Two sources have no spoken replies in this view: a stored T3 trace JSON, which leaves out the results of successful calls, and a local Codex transcript, which keeps speech only inside the output of a script. Read the T3 thread for these calls.
- `--view messages` shows what the user selected on screen during a voice message as a short mark at that place in the text, such as `[selected: "save button"]`. T3 does this for its live threads, and agentkit does it for T3 archives. `--raw` has the full selected text of an archive.
- On `--view messages`, live T3 items with optional `fromVoice: true` and archived `t3thread1` rows with `voiceTranscripts` set `SessionEvent.from_voice=True` and skip chat-bridge prefix parsing, and archived `t3thread1` views render visible `fork_tree_chat_nodes` `text` into `design_tree_markdown`.
- A local T3 CLI can include `sessionViewV1` next to `thread` and `items`. `thread.threadId` must match the request. The optional `designTreeMarkdown` string follows the dialogue. Optional `runners` lists logical-session runners and their physical threads. For a deleted or pruned thread, `nativeSessions` lists confirmed archive references such as `[{"provider":"codex","sessionId":"native-id"}]`. For an empty thread, `empty: true` permits lookup by its own T3 archive key. Without this metadata an empty successful view stays empty. An unavailable CLI still allows direct archive lookup.

## Follow a session

- `read_tail(...)` moves its cursor only behind finished entries. A new entry before the cursor is in `events`, or has nothing to show in a trace, or counts in `omitted`. If `has_pending` and `has_more` are both false, nothing is left to read. If the old cursor does not fit the file any more, the read starts at line 1 and `continued` is false.
- `agentkit.agent.estimate_event_work_tokens(event)` estimates scheduling work before projection. It includes full tool arguments and successful outputs, excludes control events and does not measure billed tokens.

`session-reader/bookmark` proves the first three rules of `read_tail` for two lists: the entries that were read, and the positions in `events`. The proof assumes that T3 and the files behave as `Received` in its `specs/Lib.antt`[^bookmark] says. Three parts have no proof: the code that makes the two lists from JSON, the code that fills `events`, and the check whether the old cursor fits.

## Archives

- `agentkit.agent.read_t3_archive(...)` loads one archived T3 thread and returns a `ThreadArchive`; accessing `.view` decodes the stored rows and raises `SessionViewError` on damaged rows.

## Sessions in the artifact store

| Content | Content-Type | Alias |
| --- | --- | --- |
| T3 thread, as `t3 thread show --json` | `application/vnd.agentkit.t3-thread+json` | `t3-trace:<thread-id>` or `t3:<thread-id>` |
| T3 thread from the cold archive, unchanged `t3thread1` JSON | `application/vnd.agentkit.t3thread1+json` | `t3thread1:<thread-id>` |
| Native session, as JSONL | `application/x-ndjson` | `native-trace:<session-id>` or `<provider>:<session-id>` |

A read takes the first alias in the order of this table that exists. A read by an ID that T3 does not know tries the native aliases first.[^store-sessions]

[^archive]: Transcript archive settings
[^store-sessions]: Store names of sessions
[^bookmark]: Proven cursor rules
