<!-- state -->
Host-local state directory (defaults to `~/.local/state/agentkit-memory`).

<!-- host -->
Path to `host.toml` (defaults to `~/.config/agentkit-memory/host.toml`).

<!-- synced -->
Synced memory pool directory containing `v3/` (defaults from `host.toml`).

<!-- local -->
Local-only memory pool directory containing `v3/` (defaults from `host.toml`).

<!-- pool -->
Restrict to specific pool(s): `synced` or `local` (repeatable).

<!-- init -->
Initialize empty v3 pool layout(s) (`v3/store.toml`, `items/`, `channels/global.md`).

<!-- identifier -->
Host-namespaced v3 item identifier (`s-<11b32>` or `l-<11b32>`).

<!-- write -->
Add one new item, with quotes from the conversation as its source.

<!-- conversation -->
Session ID from the `[agentkit-memory]` header.

<!-- destination -->
`synced` for facts that hold on every machine, `local` for facts about this machine.

<!-- quote -->
Verbatim words from one message of this session that establish the fact (repeatable).

<!-- revises -->
Item that this one corrects, already read or injected in this session (repeatable).

<!-- force -->
Why the item is right although the wording check rejected it.

<!-- move -->
Delete an item, or only part of it, after a doc page states the fact.

<!-- keep -->
Keep the item with this text instead of deleting it (pass all three `--keep-*` options).

<!-- telemetry -->
Skip appending to `telemetry.jsonl`.

<!-- fallback -->
Fallback path to `host.toml` when a queued key does not specify one.

<!-- mode -->
Scheduling mode: heuristic `auto`, forced L0 `flush`, or channel `patrol`.

<!-- repo -->
Repository root for verifying `repo:` source citations during conflict checks.

<!-- interval -->
Honor `compactor.min_gap_minutes` scheduling gap (used by scheduled background runs).

<!-- protocol -->
Target hook protocol (`agentkit` for Claude Code, Codex, and `agy`).

<!-- transcript -->
${command} requires `--transcript <path>` or a `--session` with a recorded transcript

<!-- serve -->
Serve the synced pool of this machine to other machines.

<!-- tokens -->
Token file written by `agentkit store token issue`.

<!-- paths -->
pass `--synced` / `--local` or configure `[paths].synced` / `[paths].local` in host.toml
