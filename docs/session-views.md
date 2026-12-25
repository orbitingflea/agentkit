---
type: Guide
title: "Session transcripts"
description: "Read the transcript of an agent session from local files, T3 or an archive, and follow new entries with a cursor."
tags: [agent, sessions, transcripts]
sources:
  - id: archive
    resource: "../src/agentkit/agent/_view_archive_config.py"
    title: "Transcript archive settings"
  - id: bookmark
    resource: "../session-reader/bookmark/specs/Lib.antt"
    title: "Proven cursor rules"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T16:36:25+00:00
status: stable
---

# Session transcripts

`agentkit view` and the functions that read sessions need the native `agentkit-session-reader` ([setup](agent.md#headless-launcher-python)).

## Views

- `agentkit view <target>` (and `agentkit.agent.read_session_view(...)`) reads local 3-CLI JSONL transcripts or forwards T3 thread IDs to `t3 thread show` at `messages`, `trace`, or `activity` granularity. When a local transcript path or local thread ID is missing, it can fall back to an externally configured transcript archive via `--archive-dir` / `--archive-index`, `AGENTKIT_TRANSCRIPT_ARCHIVE_DIR` / `AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX`, or `transcriptArchive` (`dir` / `index`) in `~/.agentkit/config.json`. Archive fallback is disabled by default when none of these are set.[^archive]
- `agentkit view <target> --view messages` includes chat replies with a literal body and a successful send receipt in the transcript. Confirmed edits replace the original text in place. Local T3 views use the messages and receipts returned by `t3 thread show --json`. The dialogue limit applies after merging edits. Linked environments use their own server's messages.
- On `--view messages`, live T3 items with optional `fromVoice: true` and archived `t3thread1` rows with `voiceTranscripts` set `SessionEvent.from_voice=True` and skip chat-bridge prefix parsing, and archived `t3thread1` views render visible `fork_tree_chat_nodes` `text` into `design_tree_markdown`.
- A local T3 CLI can include `sessionViewV1` next to `thread` and `items`. `thread.threadId` must match the request. The optional `designTreeMarkdown` string follows the dialogue. For a deleted or pruned thread, `nativeSessions` lists confirmed archive references such as `[{"provider":"codex","sessionId":"native-id"}]`. For an empty thread, `empty: true` permits lookup by its own T3 archive key. Without this metadata an empty successful view stays empty. An unavailable CLI still allows direct archive lookup.

## Follow a session

- `read_tail(...)` moves its cursor only behind finished entries. A new entry before the cursor is in `events`, or has nothing to show in a trace, or counts in `omitted`. If `has_pending` and `has_more` are both false, nothing is left to read. If the old cursor does not fit the file any more, the read starts at line 1 and `continued` is false.
- `agentkit.agent.estimate_event_work_tokens(event)` estimates scheduling work before projection. It includes full tool arguments and successful outputs, excludes control events and does not measure billed tokens.

`session-reader/bookmark` proves the first three rules of `read_tail` for two lists: the entries that were read, and the positions in `events`. The proof assumes that T3 and the files behave as `Received` in its `specs/Lib.antt`[^bookmark] says. Three parts have no proof: the code that makes the two lists from JSON, the code that fills `events`, and the check whether the old cursor fits.

## Archives

- `agentkit.agent.check_t3_thread(thread_id, tables)` checks the stored rows of a T3 thread before they are archived. It reads the tables in name order and one row at a time, so an iterator of rows keeps memory small. It returns the driver and native ID of each session that the rows prove, and raises `SessionViewError` for a damaged row. `read_t3_archive(...)` reads one archived thread. `unique_json_object` is a `json` `object_pairs_hook` that rejects a repeated field name.

[^archive]: Transcript archive settings
[^bookmark]: Proven cursor rules
