---
okf_version: "0.2"
type: Reference
title: agentkit doc
description: Manage standalone OKF v0.2 documentation repositories with initialization, private remote sync, deterministic checks, git checkpoints, and scheduled patrols.
generated: { by: agentkit, at: 2026-12-25T19:18:34Z }
sources:
  - id: doc-cli
    resource: ../src/agentkit/doc/_cli.py
  - id: doc-config
    resource: ../src/agentkit/doc/_config.py
  - id: doc-git
    resource: ../src/agentkit/doc/_git.py
  - id: doc-check
    resource: ../src/agentkit/doc/_check.py
  - id: doc-init
    resource: ../src/agentkit/doc/_init.py
  - id: doc-sync
    resource: ../src/agentkit/doc/_sync.py
  - id: doc-patrol
    resource: ../src/agentkit/doc/_patrol.py
  - id: doc-skill
    resource: ../src/agentkit/assets/doc/skills/agentkit-doc/SKILL.md
---

# agentkit doc

`agentkit doc` manages standalone Open Knowledge Format (OKF v0.2) documentation trees, each at the root of a git repository or in one of its subdirectories.[^doc-cli] Working agents edit documentation pages directly; commits and uncommitted changes above the recorded git checkpoint stay unconfirmed until a patrol reviews them and advances the checkpoint.[^doc-patrol]

The module packages the `agentkit-doc` skill and full OKF v0.2 specification, synced automatically by `agentkit sync` unless `{"modules": {"doc": false}}` is set in `~/.agentkit/config.json`.[^doc-skill]

## Configuration and state

Configuration lives in `~/.config/agentkit-doc/config.toml` (override with `--config`, `AGENTKIT_DOC_CONFIG`, or `XDG_CONFIG_HOME`).[^doc-config]

```toml
[patrol]
runner = "claude"
model = "<model-id>"
effort = "high"
timeout_seconds = 1800

[repos.handbook]
path = "/path/to/handbook-docs"
remote = "git@example.com:me/handbook-docs.git"
max_page_bytes = 10240
max_index_bytes = 10240
ignore = ["drafts/**", "**/README.md"]
code_roots = ["/path/to/app"]
transcript_roots = ["/path/to/recent-transcripts"]
transcript_archives = ["/path/to/transcript-archives"]

[repos.handbook.links]
"/path/to/app/docs" = "app"

[repos.library]
path = "/path/to/library"
subdir = "docs"
```

`[patrol].runner` accepts `"claude"` or `"agy"` (`"codex"` runs in a workspace-write sandbox that blocks Git commits and state writes).[^doc-config]

`path` is the git repository root, which checkpoints and internal link targets use. Two optional keys limit what `check`, `status`, `mark-visited`, and the patrols cover.[^doc-git]

- `subdir`: the repository-relative folder that holds the documentation tree (default: the repository root). Links from it to other files in the same repository stay valid.
- `ignore`: Git glob patterns to leave out. Patterns are relative to the repository root, not to `subdir`; `*` stays within one path segment and `**/` matches any depth.

These optional keys control the repository's lifecycle and size limits.[^doc-config]

- `remote`: the private Git remote that `sync` uses, as a URL without credentials or an absolute local path. Without it, the repository stays on this machine. `sync` covers the whole repository, so `remote` cannot be combined with `subdir`.
- `branch`: the branch to sync (default `main`).
- `max_page_bytes` and `max_index_bytes`: the largest allowed page and `index.md`, in bytes (default 10240 each). `log.md` has no limit.
- `links`: symbolic links to create, each mapping a link path to a folder of the repository.

Folder names in commands, output, and state are always relative to the repository root.[^doc-git]

State lives in `~/.local/state/agentkit-doc/state.json` (override with `--state-dir`, `AGENTKIT_DOC_STATE_DIR`, or `XDG_STATE_HOME`) and stores each repository's recorded `checkpoint` commit SHA and per-folder `folder_visits` UTC timestamps.[^doc-config]

## Commands

All subcommands accept `--config` and `--state-dir`.[^doc-cli]

- `agentkit doc init [--repo <name>] [--json]`: creates each configured repository, or fetches it when the remote already has the branch. When the remote does not have the branch yet, `init` ends with a sync that pushes it. It also creates missing links and their target folders. It keeps existing repositories and files, and it stops when a link path is already in use.[^doc-init]
- `agentkit doc sync [--repo <name>] [--json]`: commits all local changes, merges the remote branch, and pushes. It does nothing for a repository without `remote`. Run it from a timer for continuous backup. Exits `1` when any repository fails.[^doc-sync]
- `agentkit doc check [--repo <name>] [--json]`: runs deterministic OKF v0.2 and size checks on Markdown pages that neither Git nor `ignore` excludes (YAML frontmatter `type` and `description` on non-reserved pages, 1:1 `sources[].id` and body footnote correspondence, and internal Markdown link targets, except targets that start with `$`, such as `$repo/page.md`). Exits `0` when clean and `1` when issues are found.[^doc-check]
- `agentkit doc status [--repo <name>] [--json]`: shows the recorded checkpoint SHA, unconfirmed commits and dirty files above the checkpoint, and the oldest-unvisited folder per repository.[^doc-cli]
- `agentkit doc checkpoint [--repo <name>] [--commit <sha>]`: records `HEAD` (or `--commit`) as the repository checkpoint after validating every selected repository.[^doc-cli]
- `agentkit doc mark-visited <folder> [--repo <name>]`: records the current UTC timestamp for an existing, non-hidden, non-ignored repository-relative folder (`.` for the repository root) inside `subdir`, even if it currently has no Markdown pages.[^doc-cli]
- `agentkit doc patrol incremental [--repo <name>] [--dry-run]`: exits cleanly without running an agent when no selected repository has unconfirmed changes; otherwise runs a host-workspace patrol agent with full tools and `AGENTKIT_MEMORY_ORGANIZER=1` over the diff since the checkpoint and working-tree changes.[^doc-patrol]
- `agentkit doc patrol refresh [--repo <name>] [--folder <folder>] [--dry-run]`: selects the single oldest-unvisited folder (never-visited first, then oldest UTC timestamp) and runs a host-workspace patrol agent scoped to that folder.[^doc-patrol]

## Sync safety

Remote sync needs Git 2.38 or later and [`gitleaks`](https://github.com/gitleaks/gitleaks) 8.19.1 or later on `PATH`. It stops without pushing in each of these cases.[^doc-sync]

- **Secret found.** `gitleaks` scans local changes before the commit and every outgoing commit before the push. Its output hides the secret. A repository can hold a `.gitleaks.toml` or `.gitleaksignore` file for false alarms.
- **Remote not proven private.** Before a push, `sync` asks the remote's host for the repository over HTTPS without credentials. Only HTTP 401 counts as private. An SSH host must serve the same repository path over HTTPS. A local path always counts as private.
- **Conflicting edits.** When both sides changed the same lines, both versions stay as they are, and the message names the files and the command that starts a manual merge.
- **Ignored local file in the way.** `init` and `sync` never replace a local file that Git ignores.

[^doc-cli]: CLI subcommands and exit status handling in `src/agentkit/doc/_cli.py`.
[^doc-config]: Config file schema and environment overrides in `src/agentkit/doc/_config.py`.
[^doc-git]: Documentation tree scope and change detection in `src/agentkit/doc/_git.py`.
[^doc-check]: Deterministic OKF v0.2 and size checks in `src/agentkit/doc/_check.py`.
[^doc-init]: Repository creation and folder links in `src/agentkit/doc/_init.py`.
[^doc-sync]: Commit, secret scan, merge, and push in `src/agentkit/doc/_sync.py`.
[^doc-patrol]: Incremental and folder-refresh patrol execution in `src/agentkit/doc/_patrol.py`.
[^doc-skill]: Packaged OKF v0.2 documentation skill in `src/agentkit/assets/doc/skills/agentkit-doc/SKILL.md`.
