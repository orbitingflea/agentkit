# Global scope

The home folder's config serves every project, and other tools may write into it, so *stays* is common here.

| Kind | Unified home | Per-agent copies |
| --- | --- | --- |
| Skills | `~/.agents/skills/<name>/` | `~/.claude/skills/`, `~/.codex/skills/`, `~/.gemini/config/skills/`, `~/.gemini/skills/` |
| Instructions | `~/.agents/AGENTS.md` | `~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md`, `~/.gemini/GEMINI.md`, `~/.gemini/AGENTS.md` |
| Hooks | `~/.agentkit/hooks/<name>.json`, scripts beside them | `hooks` in `~/.claude/settings.json`; `~/.codex/hooks.json`; `~/.gemini/config/hooks.json`; the old `~/.agents/hooks/hooks.json` |

Skills that a plugin ships are out of scope.

## Undo

Copy every file and folder in the table, links kept as links (`cp -a`), with `~/.codex/config.toml`, `~/.gemini/config/skills.json` and `~/.agentkit/hooks-runner/`, to a new folder under `/tmp`. Write down each of these paths that does not exist yet, because undoing the run deletes what the run made there. Give the user the folder's path and that list in the report.

## Skills

How each agent reaches `~/.agents/skills`:

| Agent | Wiring | What stays in its own folder |
| --- | --- | --- |
| Claude Code | One link per skill: `~/.claude/skills/<name>` → `../../.agents/skills/<name>` | `synced` (Claude Code fills it) and folders whose name starts with a dot |
| Codex | Reads `~/.agents/skills` itself. Delete its links to skills that are in the unified home, or it lists them twice. | `.system` and links into `.system` |
| agy | `~/.gemini/config/skills.json` holds `{"entries":[{"path":"<absolute path of ~/.agents/skills>"}]}`. A path that starts with `~/` does not load. | Nothing |

A real skill folder in a per-agent copy moves to the unified home. After the moves, `node <agentkit>/sync/cli.ts sync global` writes the Claude Code links and the agy entry. It keeps a copy whose content is the same as the unified skill, and `check global` notes it.

## Instructions

- `~/.agents/AGENTS.md` holds the rules for all agents. It may be a link to the file where the user keeps them; when a per-agent copy is already a link to such a file, link `~/.agents/AGENTS.md` to the same target.
- `~/.codex/AGENTS.md` and `~/.gemini/AGENTS.md` become links to `~/.agents/AGENTS.md`. agy reads a linked `~/.gemini/AGENTS.md`.
- `~/.claude/CLAUDE.md` stays a real file, because Claude Code writes into it. Its first line is `@~/.agents/AGENTS.md`. `sync global` makes the links and a missing `~/.claude/CLAUDE.md`; it never writes into one that exists.
- Text for one agent only stays in that agent's file, below the import line in `~/.claude/CLAUDE.md` or in `~/.gemini/GEMINI.md`. A rule that says the same thing in every agent's file, differing only in a path to that agent's copy of a skill, is one shared rule once the skill is in the unified home.
- Different rules on the same point are a conflict.

## Hooks

The agentkit hook runner gives all three agents one hook format, written in [hook-format.md](hook-format.md). `<agentkit>` below is a checkout of the agentkit repository.

- **Needs the runner.** From a checkout, build the native runner first (`cargo build --release --manifest-path <agentkit>/hooks-rs/Cargo.toml`), then run `node <agentkit>/hooks/cli.ts check`. When it lists a missing runner or missing entries, run `node <agentkit>/sync/cli.ts sync global`, or `node <agentkit>/hooks/cli.ts setup` for the hooks alone. Both write `~/.agentkit/hooks-runner/` and add its entries to the three agents' files. Without a checkout and without `~/.agentkit/hooks-runner/agentkit-hooks-runner` (or legacy `cli.mjs`), every hook *stays*, because the hook runner is not set up.
- **The runner's own entries stay.** Each per-agent file holds entries whose command starts `~/.agentkit/hooks-runner/agentkit-hooks-runner run` (or legacy `~/.agentkit/hooks-runner/cli.mjs run`). They are the wiring, not hooks to move.
- **Codex trust.** Codex runs a hook entry only when `~/.codex/config.toml` holds a `[hooks.state."<file>:<event>:<group>:<handler>"]` table whose hash matches it and that does not set `enabled = false`. The move does not switch on an entry that does not run today, unless the user wants it on. When the hook also runs on another agent, its rule gets no `codex` in `agents`. When only Codex has it, the entry *stays*. Deleting entries shifts the positions of the ones that remain. Write the remaining tables under their new keys and delete the tables of removed entries, then run `setup` again so the runner's own tables match.
- **A hook moves** when the unified format can say all of it. Its event is one of the seven, its tool filter maps to tool classes, and its answer is block or context. Write it as `~/.agentkit/hooks/<name>.json`, put its script beside that file or name it by absolute path, and delete its entry from the per-agent file.
- **A hook stays** when it approves a tool call, rewrites tool input, asks the user, uses an event outside the seven, or belongs to a plugin or another tool. Name the reason in the plan.
- **One hook wired for several agents** becomes one rule file. A hook that one agent had gets `"agents": ["<that agent>"]` unless the user wants it on all three. Ask once, for the whole list.
- **The old `agent-hooks` layout.** `~/.agents/hooks/hooks.json` holds one entry per hook under `hooks`. Each entry moves to `~/.agentkit/hooks/<key>.json`, with `tools` as `toolClasses`, `timeout` as `timeoutSeconds`, and no `version` or `enabled`. An entry with `"enabled": false` *stays*, since it is turned off. The old tool classes `search`, `agent` and `other` are all `unknown` now. An entry that lists all three gets `unknown`. An entry that lists only one or two of them would also get the calls of the others through `unknown`: give it `unknown` only when its script checks `tool_name` and passes the calls it did not take before; otherwise the entry *stays*. Delete each moved entry from `~/.agents/hooks/hooks.json`. When no entry that is switched on stays there, run the old program's `uninstall`, which removes its entries starting `~/.agents/bin/agent-hooks run`, before `setup`. Otherwise keep the old program and those entries, so that the entries that stay still run.
- **Scripts.** A moved script reads the unified fields of [hook-format.md](hook-format.md). Edit a script only when no entry that stays also uses it.

## Checks

- Every skill name in the plan is in `~/.agents/skills` once.
- `node <agentkit>/sync/cli.ts check global` exits 0 with the line `In sync.` It checks the Claude Code links, the agy entry, the `AGENTS.md` links, the first line of `~/.claude/CLAUDE.md`, the hook wiring, and your hook rules. A `note` line above it names a copy that stays or a skill that only Claude Code has; show these to the user.
- No real skill folder remains in a per-agent copy except the ones the table lets stay.
- No script is named both by a rule and by a per-agent entry on an agent that the rule's `agents` include, because it would then run twice.
- One harmless command that a moved hook refuses is refused in a one-shot run of each agent the hook runs on.
- For each moved hook, pipe one sample native payload to `~/.agentkit/hooks-runner/agentkit-hooks-runner run <agent> <native event>` (or `~/.agentkit/hooks-runner/cli.mjs run <agent> <native event>` on a legacy-only installation) the way the agent's entry does, and show that the answer matches what the old hook gave.
- Each agent that is installed answers one cheap one-shot prompt that names a skill from the unified home and one rule from `~/.agents/AGENTS.md`. Show the answers.
