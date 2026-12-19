---
name: unify-agent-config
description: Unify agent config for Claude Code, Codex and Antigravity (agy), so each skill, instruction file and hook exists once in a unified home that all three read. Works on one project or on the user's home folder. Use only when the user asks to unify, merge or migrate skills, hooks, or AGENTS.md/CLAUDE.md across agents.
---

# Unify agent config

Each agent keeps skills, instruction files and hooks in its own folder. This skill moves them into one **unified home** that all three agents read, and removes the **per-agent copies**.

Pick the **scope** from the user's words, and ask when they do not say:

- **Project.** The repository that holds the current folder, with its skills, instruction files and hooks. Read [project.md](project.md).
- **Global.** The user's home folder, with its skills, instruction files and hooks. Read [global.md](global.md).

Both scopes move hooks into the format of the agentkit hook runner. Read [hook-format.md](hook-format.md) before you plan them.

Each scope file gives the unified home, the per-agent copies, the rules for each kind, and the checks.

`<agentkit>` in the scope files is a checkout of the agentkit repository. Its `sync/cli.ts` writes the wiring that lets each agent read the unified home, and checks it: `node <agentkit>/sync/cli.ts sync global` or `sync project`, and `check global` or `check project`. It moves no text and no skill folder; that is this skill's work.

## Steps

1. **Make the run undoable.** The scope file says how. Done when you can name the command or folder that restores every file this run may change.

2. **Write the plan.** List every item in every per-agent copy with one fate:
   - *move*. Only a per-agent copy has it.
   - *same*. The unified home has identical content, and the copy goes.
   - *conflict*. One name has different content in two places.
   - *stays*, with the reason. An item that another tool writes or owns always stays. A marker comment, a generated header, or a folder the agent fills by itself shows it.

   Done when each skill folder, instruction file and hook entry that the scope file covers has one line.

3. **Settle conflicts with the user.** Show the differences of both versions and ask which to keep, or how to merge. Change nothing until every conflict has an answer. With no conflicts, go on without asking.

4. **Apply** the plan, kind by kind. Delete a per-agent copy only after its content is in the unified home. Delete a per-agent folder only when it is empty afterward and the scope file allows it. Then run `node <agentkit>/sync/cli.ts sync <scope>` to write the wiring. It refuses and changes nothing while an entry that it did not write stands where the wiring goes, and lists each one; settle each by the plan and run it again.

5. **Check and report.** Run every check in the scope file and show the output. Report what moved, what stayed and why, and how to undo the run.

## Skills, in both scopes

- A skill is a folder with a `SKILL.md`. Two copies are the same when `diff -r` prints nothing.
- An entry that is a link into the unified home is already unified, so it is *same*.
- An entry that is a link to a place outside both the unified home and the per-agent copies moves as a link with the same target.
- The unified home holds each skill name once.
