---
type: Guide
title: "agentkit review"
description: "Configure and run multi-model code review, privacy checks and custom classifiers on Git diffs or files."
tags: [review]
sources:
  - id: host
    resource: "../src/agentkit/review/_config/host.py"
    title: "Host configuration parser"
  - id: project
    resource: "../src/agentkit/review/_config/project.py"
    title: "Project configuration parser"
  - id: review-md
    resource: "../src/agentkit/review/_config/review_md.py"
    title: "REVIEW.md loader"
  - id: proc
    resource: "../src/agentkit/agent/_proc.py"
    title: "Runner process and memory cap"
  - id: runner
    resource: "../src/agentkit/review/_runner.py"
    title: "Launch of one reviewer"
  - id: inspect
    resource: "../src/agentkit/review/_inspect.py"
    title: "Read-only review tools"
  - id: sandbox
    resource: "../src/agentkit/agent/_sandbox.py"
    title: "Sandbox and secret masking"
  - id: gitleaks
    resource: "../src/agentkit/review/_gitleaks.py"
    title: "gitleaks pre-scan"
  - id: proxy
    resource: "../src/agentkit/review/_egress/proxy.py"
    title: "GitHub write proxy"
  - id: release-asset
    resource: "../src/agentkit/review/_egress/release_asset.py"
    title: "Large release asset inspection"
  - id: git-windows
    resource: "../src/agentkit/review/_git_windows.py"
    title: "Git wrapper for Windows"
  - id: filing
    resource: "../src/agentkit/review/_pr/issues.py"
    title: "Filing of PR findings"
  - id: stage
    resource: "../src/agentkit/review/_workspace/stage.py"
    title: "Locked staging directories and stale stage reaping"
  - id: pr-github
    resource: "../src/agentkit/review/_pr/github.py"
    title: "GitHub PR metadata and shallow repository fetch"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-31T19:02:11+00:00
status: stable
---

# agentkit review

`agentkit review` reviews Git diffs, files, and folders. It returns a JSON report of findings and verdicts. Run `agentkit review --help` for the full command list. The Python API lives in `agentkit.review`.

The main git input requires both `--base` and `--head` as a commit-id, branch, or tag, with optional attachments such as a PR title and body. To review local edits in a git repository, commit them first and pass `--head HEAD`, or use `--path` for plain files or folders. Before any model runs, `agentkit review` builds a read-only copy of the input inside the staging directory and deletes it afterward. On Linux and macOS, the staging directory must be on a filesystem that supports `flock`. For `--path` inputs and folder attachments, symlinks are copied as symlinks and must stay inside that input root at every resolution step (absolute or escaping symlinks fail with exit code `2`).

## Configuration files

`agentkit review` splits configuration into two files:

- `~/.config/agentkit-review/host.toml` is the machine-level configuration (override with `--host`). It sets agent runners, model profiles, the reviewer panel, time and memory limits, SQLite log paths (`runs_database` defaults to `~/.local/state/agentkit-review/runs.sqlite`, and `calls_database` defaults to `agentkit`'s shared call ledger at `~/.agentkit/state/calls.sqlite`; set either to `false` to disable), optional flat `extra_rules = [...]` (explicit file paths relative to the `host.toml` directory, or absolute / `~/`, no wildcards) appended to `code-review` runs, and the host-owned `[privacy_check]` classifier.
- `agentkit.review.toml` at the repository root is the project-level configuration. It defines `[code_review]` and custom `[classifiers.<name>]` tables, each pointing at a flat list of explicit rule file paths (`rules = [...]`, no wildcards, concatenated in declared order). For git targets, `agentkit review` reads `agentkit.review.toml` from the `--base` commit rather than `--head` so unreviewed changes cannot alter their own rules.

Example `agentkit.review.toml`:

```toml
[code_review]
rules = ["rules/style.md"]
# vote_quantile = 0.5 # optional, overrides host.toml [panel].vote_quantile
# pass_reminder = "" # optional, overrides host.toml pass_reminder ("" disables)
# fail_reminder = "" # optional, overrides host.toml fail_reminder ("" disables)
# REVIEW.md is loaded automatically; set review_md = false to disable.

[classifiers.risk]
rules = ["risk.md"]
question = "How risky is this change to merge?"
choices = [
  { name = "low", meaning = "Routine, well-scoped change." },
  { name = "high", meaning = "Needs extra review before merging." },
]
```

## Host configuration

Install `agentkit` from the repository root with `pip install .`. Put each configured CLI runner (`claude`, `codex`, or `agy`) on the host `PATH`. If the one on `PATH` is a wrapper script, [name the real program](agent.md#linux-cli-and-sandbox-constraints-agy-codex-bwrap). Log in once interactively on the host so its login file exists. Built-in runners also need `git` in a system folder such as `/usr/bin`, and [ripgrep](https://github.com/BurntSushi/ripgrep) (`rg`). `agentkit review pr` also requires an authenticated GitHub CLI (`gh`) on `PATH`. `agentkit review` runs each built-in runner through `agentkit`'s empty-root `bwrap` sandbox with a throwaway `$HOME` directory. The sandbox clears the inherited environment, then sets the host `PATH`, a `HOME` that points at the throwaway home, locale, a few fixed git variables, a few runner-specific variables, and the variables in `pass_env` and `secret_env`. Code mounts stay read-only.

Every built-in runner gets the same read-only tools[^inspect] and no shell, which keeps reviewers from running tests or copying the repository. This tool list is a [mistake guard](guardrails.md), and `bwrap` is the security boundary, unless you [turn the sandbox off](#without-a-sandbox). The tools read files, list folders, match paths, search text with `rg`, and run `git diff`, `git show`, `git log` and `git status`. They open only the files under review and the attachments. `codex` and `agy` also keep [a few tools of their own](agent.md#limits-of-the-tool-allowlist), none of which runs shell commands. Custom runners choose their own tools.

Example `~/.config/agentkit-review/host.toml`:

```toml
[limits]
staging_dir = "~/.cache/agentkit-review" # required

[harnesses.claude]
auth_files = ["~/.claude/.credentials.json"]
# secret_env = ["ANTHROPIC_API_KEY"] # alternative to auth_files

[harnesses.codex]
auth_files = ["~/.codex/auth.json"]

[harnesses.agy]
auth_files = ["~/.gemini/antigravity-cli/antigravity-oauth-token"]

[profiles.agy]
runner = "agy"
model = "gemini-4-neon"

[profiles.claude]
runner = "claude"
model = "claude-haiku-5-5"

[profiles.codex]
runner = "codex"
model = "gpt-6.2-sol"

[panel]
finders = ["agy", "claude", "codex"]
# finders = [["codex", "claude"]] # nested list is one seat with ordered fallbacks
deduper = "claude"
# dedupers = ["claude", "codex"] # ordered fallback list (mutually exclusive with deduper)
voters = ["agy", "codex"]
# min_finders = 2 # optional, defaults to all finders
# min_voters = 2 # optional, defaults to all voters
# vote_quantile = 0.5 # optional, defaults to 0.5
classifier = "agy"
# classifiers = [["agy", "claude"]] # ordered fallback chain for a classifier seat
# min_classifiers = 1 # optional, defaults to all classifiers
```

`limits.staging_dir` is required and has no default. Input snapshots and the temporary repositories of `agentkit review pr` and the push gate all use locked staging folders there, so any abandoned sentinel-marked folder left behind by a killed process is removed on the next run.[^stage] Put it on the same filesystem as your repositories so that snapshots can share Git history through reflinks instead of copying it.

`limits.memory_limit_mb` is the memory cap of each runner in MiB. `0` turns the cap off. The default is 1024, with which built-in runners also need `memrun` on `PATH` and a running `memgated` ([requirements](agent.md#headless-launcher-python)).[^host][^proc]

Each `[harnesses.<runner>]` table accepts three optional lists of strings:

- `auth_files` lists login files to copy into the throwaway `$HOME` at the same path relative to the home directory. A file outside the host home directory is copied to the top of the throwaway `$HOME` under its file name. Each path is absolute or starts with `~/`. Changes made inside the sandbox are discarded. `agentkit review` reads each host file once before the runner starts and masks values of at least 20 characters in outputs and logs: string values from JSON files and whitespace-separated words from other files, without a `KEY=` prefix or quotes.[^sandbox] Shorter values and values written or refreshed inside the sandbox are not masked.
- `pass_env` lists host environment variable names to copy into the sandbox.
- `secret_env` copies host environment variables like `pass_env` and adds best-effort masking in outputs and logs, which is a [mistake guard, not a security boundary](guardrails.md). Masking replaces literal values of at least 8 characters and their JSON-escaped form. Use `secret_env` instead of `auth_files` when a runner uses an API key.

Each `[profiles.<name>]` table defines a seat with `runner`, `model`, and an optional `effort` that defaults to `"high"`. Set `runner` to `claude`, `codex`, `agy`, or a custom runner. In `[panel]`, `finders`, `voters`, and `classifiers` (and `[privacy_check]` `classifiers` and `recheck_classifiers`) take lists of seat slots, where each slot is either a profile name or a non-empty ordered fallback list of distinct profile names (for example `[["codex", "claude"]]`) tried in order until one succeeds. Use `deduper` for one deduplicator seat or `dedupers` for an ordered fallback list, and `classifier` or `classifiers` for `classify` and `privacy-check`. Deduplication runs only when more than one finder slot succeeds and more than one finding is reported. Optional positive integers `min_finders`, `min_voters`, and `min_classifiers` set the minimum successful seat slots needed for `status = "ok"` (each defaults to all configured slots in that stage and cannot exceed that count). Failed seat attempts still appear in `step_failures` even when a fallback succeeds or the quorum is met.

## Verdicts and voting

The project inherits each omitted `[code_review]` field from the host, even when the project replaces `verdicts`. All labels must be valid together after the override. The following defaults apply to a standalone `[code_review]` table.

- `verdicts` is a non-empty list of ranked labels, ordered mildest to strictest. The default is `["not_real", "pre_existing", "nit", "important"]`. Duplicate labels are a config error.
- `blocking` is the list of labels from `verdicts` that mark a finding as blocking. The default is the last label in `verdicts`, which is `"important"` by default. Every entry must appear in `verdicts`.
- `drop_verdict` is one label from `verdicts`, or `false` to keep every finding with a ranked final verdict in `findings`. Findings whose final verdict matches `drop_verdict` go to `dropped` instead of `findings`. With `drop_verdict = false`, a finding where every voter that succeeds abstains still goes to `dropped` with the `abstain_verdict` label, unless `abstain_verdict` is also `false`. The default is `"not_real"`. A label set in `drop_verdict` must not also appear in `blocking`. If you set `verdicts` without a host policy to inherit, also set `drop_verdict` to a ranked label or `false`.
- `abstain_verdict` is a label that voters may give when they cannot judge a finding, or `false` to turn abstaining off. The default is `"unsure"`. A label set in `abstain_verdict` must not appear in `verdicts`. `agentkit review` leaves abstain ballots out when combining votes. If every voter that succeeds abstains, the final verdict is `abstain_verdict` and the finding goes to `dropped`.

The voter prompt explains the five built-in labels only when `verdicts`, `blocking`, and `abstain_verdict` keep their defaults, and otherwise the project's rules give the labels their meaning.

Every vote ballot must include a non-empty `reason` string that is not only whitespace. If a voter omits `reason` or leaves it blank, `agentkit review` treats the reply as invalid and retries that voter with the error as feedback. If retries run out, that voter counts as failed.

`vote_quantile` controls how `agentkit review` combines ballots from voters that succeed. Set it under `[panel]` in `host.toml` as the machine default, or under `[code_review]` in `agentkit.review.toml` to override it for one repository. The default is `0.5`.

Valid values for `vote_quantile` are numbers `q` from `0` to `1` inclusive. For each finding, `agentkit review` sorts the `N` non-abstain ballots from voters that succeed, mildest to strictest by their position in `verdicts`. It then picks the ballot at zero-based index `floor(q * (N - 1))`:

- `0` picks the mildest ballot.
- `0.5` picks the median. When `N` is even, `0.5` picks the milder of the two middle ballots.
- `1` picks the strictest ballot.

An invalid verdict setting or `vote_quantile` value fails as a config error with exit code `2`.[^project]

## REVIEW.md

Inspired by [How the Claude Code team does code review](https://claude.dev/blog/solving-code-review-at-anthropic/), `agentkit review` loads `REVIEW.md` files automatically for git `code-review` runs (opt out under `[code_review]` with `review_md = false`). `REVIEW.md` supplements the base rules: it is appended after `[code_review].rules` when set, or after the built-in default review instruction when `rules` is omitted or empty (before any host `extra_rules`).

For each changed file, `agentkit review` collects every `REVIEW.md` from the repository root down to that file's directory (skipping test, example, vendor, and generated directories). Outside fenced code blocks, it expands one level of standalone `@path` includes. Both `REVIEW.md` files and includes are read only from the `--base` commit. Total loaded text is capped at 20,480 bytes; excess files are omitted with a short note.[^review-md]

## Run a review

```bash
agentkit review code-review --repo . --base main --head feat
```

Example output (metadata omitted):

```json
{
  "status": "ok",
  "findings": [
    {
      "id": "I01",
      "location": "src/calc.py:12",
      "problem": "divide() no longer checks for b == 0.",
      "verdict": "important",
      "blocking": true
    }
  ]
}
```

When every required stage meets its seat quorum, `agentkit review` returns `status = "ok"` and exit code `0`, even if a finding has `blocking` set to `true`. Other exit codes: `3` partial step failure, `1` workflow failure, `2` bad input, config error, or refusal.

When `code-review` or `pr` returns `status == "ok"`, the JSON output includes a top-level `"reminder"` string if configured. It uses `fail_reminder` when any finding has `blocking: true` and `pass_reminder` otherwise. Set these keys under `[code_review]` in `agentkit.review.toml` or `host.toml`. Project settings override host settings, which take precedence over top-level defaults in `host.toml`.

## Pull requests

`agentkit review pr <URL>` reviews a GitHub pull request, which can be open, merged or closed. It only reads from GitHub. Pass `--since REV` to review only the commits after `REV`. When a matching local checkout has the pull request's history, it is reused directly; when a matching full checkout lacks the pull request's commits, it borrows that checkout's history and fetches the missing commits; otherwise it fetches a shallow slice from GitHub and deepens it only as needed to reach the merge-base and reviewed commits.[^pr-github]

If the pull request was merged before the review started and the review is complete, each finding is filed in the [issue tracker](issue.md) with its verdict as the label, and its output entry names the `issue`. Known secrets are masked first. Nothing is filed when the `issue` module is disabled, or for a pull request that is open or was closed without a merge; in those cases the findings are only in the output. To file what is left once the pull request is merged, name the saved review and its findings by the `run_id` and `id` in that output:[^filing]

```bash
agentkit review file-issues 81fa6c7cd06942dc95b53d13109a44de I01 I03
```

Run it on the machine that ran the review, with `runs_database` on. It does not review again, files the same finding only once, and refuses an incomplete review, a pull request that is not merged, or a disabled `issue` module. The output for an open pull request shows this command as `issue_hint` when there are findings to file, the saved review is available, and the `issue` module is enabled.

A second run uses the saved review if the commits, rules, attachments (including the pull request's title and description) and host configuration are the same, unless you turned `runs_database` off. A saved review files no issue twice. If the tracker cannot be reached, the findings are still in the output, `issue_error` holds the reason and the exit code is `3`. Run the command again to file the rest.

## Attachments

`code-review`, `privacy-check`, `privacy-recheck`, `classify` and `pr` accept read-only attachments mounted at `/attachments/<NAME>`. `privacy-recheck` accepts them only without a verdict id, because a verdict id reuses the attachments of the blocked run. Attachments have two roles:

- Reference attachments (`--attachment NAME=PATH`, `--attachment-text NAME=TEXT`) give context only. Reviewers skip them unless Rules ask to check them.
- Inspected attachments (`--inspect-attachment NAME=PATH`, `--inspect-attachment-text NAME=TEXT`) are part of the reviewed input. Reviewers check them against Rules alongside `/code`, such as a pull request title and body.

```bash
agentkit review privacy-check --repo . --base main --head feat \
  --inspect-attachment pr-body.md=/tmp/pr-body.md \
  --inspect-attachment-text pr-title="feat: add feature" \
  --attachment evidence=/tmp/local-logs
```

In Python, pass plain `Path` or `str` values in `attachments` for reference attachments, or wrap an entry in `Attachment(content, inspect=True)` to inspect it against Rules.

## Other uses

Run the host-owned `privacy-check` classifier (configured only in `host.toml` under `[privacy_check]`, never by a repository):

```bash
agentkit review privacy-check --repo . --base main --head feat
```

Customize privacy rules inside `host.toml`:

```toml
[privacy_check]
rules = ["privacy/org.md"] # explicit file paths: relative to host.toml dir, or absolute / ~/
# include_builtin = false  # optional: replace the built-in rule instead of appending
gitleaks = true # optional, defaults to false: scan for secrets with gitleaks

[[privacy_check.regex_rules]] # optional: your own patterns
name = "internal-domain"
pattern = '\binternal\.example\.com\b'
```

The regex rules and [gitleaks](https://github.com/gitleaks/gitleaks) are two pre-scans. Each one that is configured runs before any model, on the added lines, commit subjects, changed paths, files, and inspected attachments. If either one finds a match, the result is a leak and no model runs. The reason names the rules that matched and does not repeat the matched text.

`gitleaks = true` needs `gitleaks` 8.24 or later on `PATH`. If `gitleaks` is missing or fails, the privacy check fails with exit code `2`. The scan always uses the built-in rules of gitleaks. It ignores `.gitleaks.toml`, `.gitleaksignore`, and `gitleaks:allow` comments in the checked input. In a `.patch` or `.diff` file (including inspected attachments), gitleaks scans each hunk's lines under the name of its changed file and any surrounding text under the patch file's own name.[^gitleaks]

For a private repository that may hold private content, check only for secrets:

```toml
[privacy_check]
gitleaks = true
secrets_only_repos = ["owner/notes", "owner/tools"]
secrets_only_rules = ["privacy/secrets.md"]
secrets_only_question = "Does this input expose secrets or credentials?"
secrets_only_choices = [
  { name = "leak", meaning = "Exposes a secret or credential." },
  { name = "clean", meaning = "No secret or credential found." },
]
prescan_only_repos = ["owner/notes"] # optional: no model, only the pre-scans
```

In these repositories, only the regex rules with `secrets_only = true` run, together with gitleaks. Use `prescan_only_repos` for repositories that push often and automatically. A secret that no pre-scan rule matches then passes. Each entry must also be in `secrets_only_repos`, and at least one pre-scan must be active for it, otherwise `host.toml` does not load. If `runs_database` is enabled and you set `recheck_classifier` (or `recheck_classifiers`), `privacy-recheck` still uses a model when you run it on a blocked result.

Run a custom classifier defined in `agentkit.review.toml`:

```bash
agentkit review classify risk --repo . --base main --head feat
```

Review a plain directory or single file outside git:

```bash
agentkit review code-review --path ./docs --project ./agentkit.review.toml
agentkit review privacy-check --path ./docs
```

## GitHub write proxy

`agentkit review privacy-proxy --socket PATH` serves an HTTP proxy on a Unix socket, for example for the `http_unix_socket` setting of `gh`. It runs the privacy check on each GitHub API write and forwards the write only if the check passes. Reads go through without a check.[^proxy]

Set `[privacy_check].proxy_allowed_pr_head_owners` to a list of public GitHub account or organization logins to strip only the `<owner>:` prefix of valid cross-repo pull request head references (`variables.input.headRefName` on a single `createPullRequest` GraphQL mutation, or `head` on `POST /repos/{owner}/{repo}/pulls`) from the proxy inspection copy while forwarding the original request unchanged. The branch name, title, body, other fields, and unlisted owners are still inspected unchanged.

The proxy accepts a request body of up to 16 MiB, inspects all of it, and answers 413 to a larger one. The exception is a release asset, that is, a `POST` to `uploads.github.com/repos/{owner}/{repo}/releases/{release_id}/assets`. An asset can have up to 2 GiB, the limit of GitHub.

The proxy writes an asset above 16 MiB to a temporary file and checks a description of it instead of its content:[^release-asset]

- the host, method, path and query, which holds the file name and label
- the content type, size and SHA-256
- the member names, if the file is a tar, tar.gz, tar.zst or zip archive. `members_complete` is `false` when the list stops early, after 128 KiB of names, after 8 GiB of unpacked data, or at damaged data.

Check the content of a large asset before you upload it, because the proxy does not. A `.zst` asset above 16 MiB needs `zstd` on `PATH`, and the proxy refuses it otherwise. Temporary files go to the folder that `TMPDIR` names, or to the temporary folder of the system. That folder needs space for all uploads at the same time. When it is full, the proxy answers 507.

### Without a sandbox

Use this mode only on a disposable machine, such as a container that cannot start `bwrap`. Set `sandbox` at the top of `host.toml`, before the first table:

```toml
sandbox = false # default: true

[limits]
staging_dir = "~/.cache/agentkit-review"
memory_limit_mb = 0 # where memrun cannot run
```

Only `host.toml` can turn the sandbox off. If `bwrap` is missing and `sandbox` is not `false`, built-in reviewers fail with `setup_failed`.[^host]

Built-in reviewers then start directly on the host, in an empty temporary folder.[^runner] They keep the same read-only tools and get no shell, and `codex` also runs with `--sandbox read-only`. These limits are [mistake guards](guardrails.md): no security boundary protects the machine or its files from the reviewer.

The runners use the real home folder and the whole host environment:

- They use the logins of the host. `auth_files` and `secret_env` only select the values to mask, and `pass_env` has no effect.
- They can load your global instruction files, such as `~/.codex/AGENTS.md`.
- `agy` keeps its conversation state in `~/.gemini/antigravity-cli`.
- `AGENTKIT_CLAUDE_BIN`, `AGENTKIT_CODEX_BIN` and `AGENTKIT_AGY_BIN` have no effect on Linux.
- A launch hook that returns mounts still needs `bwrap`, except when `bwrap` cannot run and the hook returns only a writable `~/.gemini` mount for `agy`, which links into the temporary allowlist home directly.

Custom runners are not affected.

## Windows

`agentkit review` runs natively on Windows 11. It needs [what `agentkit run` needs there](agent.md#windows), Git for Windows, `rg.exe` and, for pull requests, `gh.exe`. Differences from the sections above:

- **Reviewer sandbox:** MXC takes the place of `bwrap`. The review tools still use the names `/code` and `/attachments/<NAME>`.[^inspect]
- **Host configuration:** `limits.memory_limit_mb` needs no `memrun`. In TOML, write a Windows path in single quotes, such as `staging_dir = 'D:\agentkit-review'`. `limits.scratch_dir` defaults to the temporary folder of the user.[^host]
- **Symbolic links:** Reviewing content that contains symbolic links needs Developer Mode.
- **GitHub writes:** Start the proxy with a socket path of at most 107 bytes, and give `gh` the same path:

  ```powershell
  agentkit review privacy-proxy --socket "$HOME\.agentkit\gh.sock"
  gh config set http_unix_socket "$HOME\.agentkit\gh.sock"
  ```

- **Git pushes:** Write a `git.exe` that checks each `git push` and passes every other command on to Git. Put its folder before Git's folder on `PATH`:[^git-windows]

  ```powershell
  agentkit review git-push-gate --write-wrapper "$HOME\.agentkit\git"
  ```

  The wrapper is a copy of the `agentkit.exe` launcher. Write it again after you reinstall `agentkit` in another folder.

[^host]: Host configuration parser
[^project]: Project configuration parser
[^review-md]: REVIEW.md loader
[^proc]: Runner process and memory cap
[^inspect]: Read-only review tools
[^runner]: Launch of one reviewer
[^sandbox]: Sandbox and secret masking
[^gitleaks]: gitleaks pre-scan
[^proxy]: GitHub write proxy
[^git-windows]: Git wrapper for Windows
[^release-asset]: Large release asset inspection
[^filing]: Filing of PR findings
[^stage]: Locked staging directories and stale stage reaping
[^pr-github]: GitHub PR metadata and shallow repository fetch
