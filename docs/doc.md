---
type: Guide
title: "agentkit doc"
description: "Check, track checkpoints, and run incremental or folder-refresh patrols on standalone OKF v0.2 documentation repositories."
tags: [doc, okf]
sources:
  - id: config
    resource: "../src/agentkit/doc/_config.py"
    title: "Documentation config loader"
  - id: state
    resource: "../src/agentkit/doc/_state.py"
    title: "Checkpoint and folder-visit state store"
  - id: check
    resource: "../src/agentkit/doc/_check.py"
    title: "OKF v0.2 conformance checker"
  - id: patrol
    resource: "../src/agentkit/doc/_patrol.py"
    title: "Incremental and refresh patrol runner"
  - id: cli
    resource: "../src/agentkit/doc/_cli.py"
    title: "Documentation command line"
generated:
  by: agentkit/doc-author
  at: 2026-12-25T17:06:18Z
status: stable
---

# agentkit doc

`agentkit doc` manages standalone [Open Knowledge Format (OKF) v0.2](../src/agentkit/assets/doc/skills/agentkit-doc/OKF-SPEC.md) documentation repositories using only the Python 3.11+ standard library. Code repositories' own `docs/` directories are outside its scope; each configured repository must be a standalone Git repository root.

Working agents edit pages directly in a managed documentation repository. Commits and working-tree edits above the recorded Git checkpoint count as unconfirmed changes until an incremental patrol verifies them and advances the checkpoint.[^patrol]

## Configuration and state

By default, configuration lives at `~/.config/agentkit-doc/config.toml` (overridable with `--config`, `AGENTKIT_DOC_CONFIG`, or `XDG_CONFIG_HOME`) and state lives at `~/.local/state/agentkit-doc/state.json` (overridable with `--state-dir`, `AGENTKIT_DOC_STATE_DIR`, or `XDG_STATE_HOME`).[^config][^state]

```toml
[patrol]
runner = "claude"
model = "claude-sonnet-4-5"
effort = "high"
timeout_seconds = 1800

[repos.handbook]
path = "~/docs/handbook"
code_roots = ["~/work/app"]
transcript_roots = ["~/.claude/projects", "~/.codex/sessions"]
transcript_archives = ["~/archives/transcripts"]
```

`code_roots`, `transcript_roots`, and `transcript_archives` are optional per repository. The `[patrol]` section is optional for read-only and bookkeeping commands (`check`, `status`, `checkpoint`, `mark-visited`, and `--dry-run`) and required when invoking a patrol agent.[^config][^patrol]

`state.json` stores per-repository `checkpoint` commit SHAs and per-folder UTC `folder_visits` timestamps.[^state]

## Commands

Run `agentkit doc --help` for full options.[^cli]

- `agentkit doc check [--repo <name>] [--json]` runs deterministic OKF v0.2 checks across Markdown files: YAML frontmatter `type` and `description` on non-reserved pages, reserved-file rules for `index.md` and `log.md`, 1:1 matching between `sources[].id` and body footnote references and definitions, and internal Markdown link targets inside the repository.[^check]
- `agentkit doc status [--repo <name>] [--json]` reports each repository's recorded checkpoint, current `HEAD`, unconfirmed commits, dirty working-tree entries, and oldest-unvisited folder.[^cli]
- `agentkit doc checkpoint [--repo <name>] [--commit <sha>]` advances the recorded checkpoint to `HEAD` or the given commit.[^cli]
- `agentkit doc mark-visited <folder> [--repo <name>]` records the current UTC timestamp for one repository-relative folder (`.` for the repository root).[^cli][^state]
- `agentkit doc patrol incremental [--repo <name>] [--dry-run]` exits cleanly without invoking an agent when no repository has unconfirmed changes; otherwise it renders the incremental patrol template with unconfirmed commits, diffs, and untracked files and invokes `agentkit.agent.run` with `HostWorkspace`, `FullTools`, and `AGENTKIT_MEMORY_ORGANIZER=1`.[^patrol]
- `agentkit doc patrol refresh [--repo <name>] [--folder <folder>] [--dry-run]` picks the single oldest-unvisited folder (never-visited folders first, then oldest UTC timestamp) and runs the refresh patrol template with `agentkit.agent.run`.[^patrol]

## Packaged skill and module switch

`agentkit sync` installs the packaged [agentkit-doc skill](../src/agentkit/assets/doc/skills/agentkit-doc/SKILL.md) and OKF v0.2 specification when the `doc` module is enabled. Disabling `"doc": false` in `~/.agentkit/config.json` removes the managed skill on sync, rejects interactive `agentkit doc` commands, and makes background `agentkit doc patrol` runs exit cleanly without work.

## License

This project is licensed under the [Apache License 2.0](../LICENSE).

[^config]: Documentation config loader
[^state]: Checkpoint and folder-visit state store
[^check]: OKF v0.2 conformance checker
[^patrol]: Incremental and refresh patrol runner
[^cli]: Documentation command line
