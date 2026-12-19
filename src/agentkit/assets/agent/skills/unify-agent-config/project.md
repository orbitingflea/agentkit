# Project scope

The **project root** is the top folder of the repository that holds the current folder.

| Kind | Unified home | Per-agent copies |
| --- | --- | --- |
| Skills | `.agents/skills/<name>/` | `.claude/skills/`, `.codex/skills/`, `.gemini/skills/`, `.agent/skills/` |
| Instructions | `AGENTS.md`, in each folder that has an instruction file | `CLAUDE.md`, `.claude/CLAUDE.md`, `GEMINI.md` in the same folder |
| Hooks | `.agentkit/hooks/<name>.json`, scripts beside them | `hooks` in `.claude/settings.json`; `.codex/hooks.json`; agy's `.agents/hooks.json`; the old `.agents/hooks/hooks.json` |

Codex and agy read `.agents/skills` and `AGENTS.md` themselves. Claude Code reads only `.claude/skills` and `CLAUDE.md`, so it gets links.

The personal files `.claude/settings.local.json`, `CLAUDE.local.md` and `AGENTS.override.md` stay.

## Undo

Run `git status --short` at the project root. Go on only when the unified home and the per-agent copies have no uncommitted change. `git checkout` and `git clean` on those paths then undo the run. Otherwise show the user the changed paths and stop. In a folder without git, copy the paths in the table to a new folder under `/tmp` and give the user its path. Moving Codex hooks also changes `~/.codex/config.toml`, so copy it to `/tmp` too.

Leave the changes uncommitted for the user to review.

## Skills

Move each skill folder to `.agents/skills/<name>/`. Delete `.claude/skills` when it is empty afterward, and `.codex`, `.gemini` or `.agent` when it is empty. Then `node <agentkit>/sync/cli.ts sync project` makes `.claude/skills` the relative link `../.agents/skills`, which Claude Code follows. Sync leaves a real `.claude/skills` folder in place and links each skill inside it instead, so each new skill would need another `sync project`.

## Instructions

Work folder by folder, for every folder in the project that holds one of the instruction files.

- `AGENTS.md` becomes the one real file. Text that only `CLAUDE.md` or `GEMINI.md` has moves into it. Text that says the same thing twice is kept once. Different rules on the same point are a conflict.
- `CLAUDE.md` then takes one of two forms. Keep the form the project already uses; default to the first, which `sync project` writes where `CLAUDE.md` is missing.
  - A real file whose first line is `@AGENTS.md`. Lines that only Claude Code understands, such as other `@path` imports, stay below it.
  - A relative link to `AGENTS.md`.
- Delete `.claude/CLAUDE.md` and `GEMINI.md` after their text moved. A `.claude/CLAUDE.md` whose first line is `@../AGENTS.md` may stay in place of `CLAUDE.md`.

## Hooks

Project hooks run through the user's agentkit hook runner, in the format of [hook-format.md](hook-format.md). `<agentkit>` below is a checkout of the agentkit repository.

- **Needs the runner.** Run `node <agentkit>/sync/cli.ts check project <project root>`. When it lists a home as not wired, the user's home is not set up. Every project hook then *stays*, because the hook runner is not set up. Setting it up with `sync global` changes the home folder, so ask first.
- **No trust step.** The runner runs `.agentkit/hooks/` as soon as an agent works in the project. Tell the user that an agent wired by `setup` then runs these commands in any clone of the repository.
- **A hook moves** when the unified format can say all of it, by the rules of [global.md](global.md#hooks). Write it as `.agentkit/hooks/<name>.json` at the project root. Put its script in `.agentkit/hooks/` and name it by a relative path, which the runner takes from that folder. Delete its entry from the per-agent file. Delete a per-agent file that is empty afterward, and `.codex` when it is empty too.
- **A hook stays** when it approves a tool call, rewrites tool input, asks the user, uses an event outside the seven, or belongs to a plugin. `.claude/settings.local.json` is personal and stays whole.
- **Codex trust.** Codex trusts a project entry in `~/.codex/config.toml`, at `[hooks.state."<project root>/.codex/hooks.json:<event>:<group>:<handler>"]`. Delete the tables of removed entries, and write the tables of entries that stay under their new positions.
- **The old layout.** Each entry of `.agents/hooks/hooks.json` moves as [global.md](global.md#hooks) says for `~/.agents/hooks/hooks.json`. Delete the file and `.agents/hooks` when they are empty.

## Checks

- The count of `SKILL.md` files under `.agents/skills` equals the count of distinct skill names in the plan.
- `node <agentkit>/sync/cli.ts check project <project root>` exits 0 with the line `In sync.` It checks `.claude/skills`, the `CLAUDE.md` beside each `AGENTS.md`, the skill folders that agy also reads, the project's hook rules, and the hook wiring of the user's homes. When every hook *stays* because the home is not set up, the homes that are not wired are the only problems it may list.
- No `SKILL.md` remains under `.codex`, `.gemini` or `.agent`.
- In each folder worked on, no `GEMINI.md` remains.
- For each moved hook, pipe one sample native payload whose `cwd` is the project root to `~/.agentkit/hooks-runner/agentkit-hooks-runner run <agent> <native event>`, and show that the answer matches what the old hook gave.
- `git status --short` lists only paths that the plan names.
