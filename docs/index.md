---
okf_version: "0.2"
---

# agentkit docs

## Agent runtime and helpers

* [Agent runtime](agent.md) - Set up hooks, sync skills and instructions, and run headless agent calls from Python or the command line.
* [Session transcripts](session-views.md) - Read the transcript of an agent session from local files, T3, an archive or the artifact store, and follow new entries with a cursor.
* [Mistake guards and security boundaries](guardrails.md) - Which protections are best effort against honest mistakes, which ones hold against a deliberate attempt, and what counts as a defect in each.
* [Background helpers](helper.md) - Configure helpers that react to session events, and write a plugin for them.

## Chat

* [agentkit chat](chat.md) - How chat threads reach agent sessions, with the Core, Router, adapter and command-line contracts.
* [Discord text bridge](chat-discord.md) - Set up the Discord bot that connects server threads to agent sessions, and know how it behaves.
* [Zulip bridge](chat-zulip.md) - Choose which Zulip channels the agent listens to or only reads, and know how topics map to threads.
* [WeCom bridge](chat-wecom.md) - Connect a WeCom AI bot to agent sessions, read group history, and isolate its users.
* [Discord voice channels](chat-discord-voice.md) - Let an agent listen in a Discord voice channel and answer in its text chat.
* [Live meetings (Zoom and Google Meet)](chat-meeting.md) - Connect an Attendee server so an agent can listen to Zoom and Google Meet calls and answer in meeting chat.
* [Zoom Web](chat-zoom-web.md) - Connect a visible Chrome tab in a Zoom call to an agent, with meeting audio and chat.

## Memory, tasks, docs and review

* [agentkit memory](memory.md) - Configure memory extraction, selection and compaction, and share one pool between machines.
* [agentkit doc](doc.md) - Manage standalone OKF v0.2 documentation repositories with initialization, private remote sync, deterministic checks, git checkpoints and scheduled patrols.
* [agentkit task](task.md) - Track work in Markdown task files, and connect a background helper to them.
* [agentkit issue](issue.md) - Track issues as one document each, and share them between machines.
* [agentkit review](review.md) - Configure and run multi-model code review, privacy checks and custom classifiers on Git diffs or files.

## Artifact store

* [Updating an artifact with more than one name](store-aliases.md) - Give an artifact several names, and move a name such as latest to a new artifact.
* [Uploads](store-uploads.md) - How the artifact store sends only changes, compresses content, and answers a bad upload.
* [Cold storage for the artifact store](store-cold-archive.md) - Archive the artifact store to restic, free local disk space, export content in bulk, and recover the store.

## Contributing

* [Development](development.md) - Build every component from source and run the tests.

## Records

* [Memory selector recall](experiments/2027-01-02-memory-selector-recall.md) - Why the memory selector ranks 16 channels, opens 12 and delivers from grade 3, with precision, recall, speed and cost results.
* [Memory selector precision](experiments/2026-12-31-memory-selector-precision.md) - Why the memory selector checks its picks against the session goal and the standing rules, with precision, recall, speed and cost results.
* [Memory selector prompt and model matrix](experiments/2026-12-21-memory-selector-matrix.md) - Why claude-haiku-5-5 at medium effort with the two-grade prompt was chosen for the memory selector, with quality, latency and cost results.

## Link rules

- Link to pages, code and other repository files with a path relative to the page, such as `helper.md` or `../src/agentkit/cli.py`. Use the same form in `sources[].resource`.
- Name a commit by its short hash and pull request number, such as `commit 98f511c (#134)`.
