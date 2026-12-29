# Sync: the full behaviour of SyncConfig and CheckConfig

[abstract/sync.ts](../abstract/sync.ts) holds the types and the short contract of each function. This page holds the rest of what the two functions promise. The test files under `sync/*.test.ts` check each point.

## SyncConfig

What it reads:

- PATH.
- Global scope: `homeFolder/.agentkit/config.json` (optional `sources` list and `disabledHooks`), each configured source's `AGENTS.md`, `skills/`, and `hooks/`, `homeFolder/.agents/skills`, `homeFolder/.agents/AGENTS.md`, `homeFolder/.agentkit/hooks`, and each target folder with its hook files.
- Project scope: `<root>/.agents/skills`; the `AGENTS.md` and `CLAUDE.md` files and the `.agentkit/hooks` folders that git lists under `<root>`; the nearest `.agentkit/hooks` at or above the folder; `<root>/.claude`; the other skill folders that agy reads in `<root>`; and the default target folders with their hook files. `<root>` is the top of the folder's git work tree, else the folder.

What it writes:

- When it returns `SyncRefusal`, it changes nothing.
- Global scope, in each target folder: the Claude Code skill links and a missing `CLAUDE.md`, the Codex and agy `AGENTS.md` links, the entry in agy's `config/skills.json`, and the hook wiring and runner that `SetupHooks` writes. When `sources` is configured in `homeFolder/.agentkit/config.json`, global scope also generates `homeFolder/.agents/AGENTS.md` (with a `<!-- agentkit:generated -->` header) from source `AGENTS.md` files in declaration order, and links source skills into `homeFolder/.agents/skills/` while leaving unmanaged external skills untouched.
- Project scope, only under `<root>`: `.claude/skills`, and a missing `CLAUDE.md` beside each `AGENTS.md` outside `<root>/.agents/skills`.
- It returns `SyncFailure` when a write fails after others were made, and lists the ones made.

What it promises:

- `SyncRefusal` lists every conflict, including invalid `config.json` entries, duplicate skill names across configured sources, source skills colliding with existing entries in `homeFolder/.agents/skills/`, non-generated files or symlinks standing at `homeFolder/.agents/AGENTS.md`, and duplicate hook names across configured source `hooks/` folders and `homeFolder/.agentkit/hooks/`.
- It removes nothing except its own stale skill links (Claude Code links whose canonical entry is gone, and links in `homeFolder/.agents/skills/` that sync created for configured sources once removed from those sources) and a stale generated `homeFolder/.agents/AGENTS.md` when no configured source provides `AGENTS.md`. Other entries in `homeFolder/.agentkit/hooks-runner/` stay untouched.
- Apart from what `SetupHooks` writes (the hook entries, the Codex trust tables of the entries, and the native runner binary), the canonical entry it adds to `skills.json`, and in multi-source mode the generated `homeFolder/.agents/AGENTS.md` and managed source skill links under `homeFolder/.agents/skills/`, it never edits or replaces any other file, folder or link, and never writes into a hand-edited `CLAUDE.md` or `AGENTS.md`.
- Each of these writes is a conflict, and it never makes one:
  - a write that a link leads into a canonical source (the skills, the `AGENTS.md` files, or the hook rules of `homeFolder/.agentkit/hooks` and of the project's `.agentkit/hooks` folders);
  - a write into a skills folder that another agent reads;
  - a write onto or below an entry that another of its writes makes or changes;
  - a write out of `<root>`;
  - wiring one hook file for two agents.
- A repeat call changes nothing, and `CheckConfig` on the same scope then reports no fix and no conflict.

## Windows

- Sync and check cover skills and instructions. They read and write no hook file and start no hook runner, and a `note` says so. Project scope reads no target folder.
- Every link is a symbolic link, so Windows needs Developer Mode, or an account that can create such links. When the plan makes a link and Windows refuses a trial link in the temporary folder, the plan has a conflict and changes nothing.
- From `config.json`, only `sources` counts. Of the modules' built-in skills, only those of `agent` are linked.
- The home folder is the user profile. `HOME` does not count.
- Replacing a link removes the old one first, so an interruption can leave the link out. The next sync makes it again.

## CheckConfig

It reads the same as `SyncConfig`. In project scope too, it reads the target folders that the scope names in place of the defaults.

What it promises:

- The `fix` and `conflict` findings are exactly what `SyncConfig` on the same scope would change or refuse over.
- `problem` findings stop an agent from seeing the config, and `SyncConfig` cannot change them. In project scope they include each target that is not wired.
- `note` findings need no change.
- It changes nothing.
