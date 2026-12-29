---
type: Guide
title: "agentkit issue"
description: "Track issues as one document each, and share them between machines."
tags: [issue]
sources:
  - id: folder
    resource: "../src/agentkit/_issue_tracker/_folder.py"
    title: "Issue folder"
  - id: open
    resource: "../src/agentkit/_issue_tracker/_open.py"
    title: "Choice of owner or client"
  - id: server
    resource: "../src/agentkit/_issue_tracker/_server.py"
    title: "Issue service"
  - id: filing
    resource: "../src/agentkit/review/_pr/issues.py"
    title: "Filing of review findings"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-29T03:39:27+00:00
status: stable
---

# agentkit issue

`agentkit issue` is a small issue tracker for all repositories of one user or team. An issue has a repository, a title, a state (`open` or `closed`), labels and a Markdown body. There are no comments, and issues cannot be deleted. [`agentkit review pr`](review.md#pull-requests) files the findings on merged pull requests here, and `agentkit review file-issues` files chosen findings of an earlier review.[^filing]

```bash
agentkit issue create --repo acme/app --title "Login times out" --label bug --body-file report.md
agentkit issue list --repo acme/app
agentkit issue show i-1
agentkit issue update i-1 --title "Login times out after five minutes"
agentkit issue close i-1
```

`create` returns the existing issue, open or closed, if one has the same repository, title and body. `update --label` replaces all labels. `list` shows open issues unless you pass `--state`, and `list --json` prints every field.

## Storage

Each issue is one Markdown file, such as `~/.local/share/agentkit-issue/i-1.md`, or in the same folder under `$XDG_DATA_HOME`. The file starts with the fields, each with a JSON value, and the body follows. You can edit it by hand. A command that reads a damaged file fails and names the file.[^folder]

## More than one machine

One machine owns the issues. Every other machine is a client: it keeps no copy, and its commands fail while the owner cannot be reached. A machine without the configuration below is an owner.[^open]

The owner needs [`agentkit-store-core`](../store-core/README.md) on `PATH` to check tokens. Issue one token for each client and serve the issues. The token file can be the one of `agentkit store` and [`agentkit memory`](memory.md):

```bash
agentkit store token issue <name> --tokens tokens.json
agentkit issue serve --tokens tokens.json [--bind 127.0.0.1] [--port 8767]
```

The service speaks plain HTTP. To reach it from another machine, use a private network or a proxy with TLS. Each token gives full access to all issues.[^server]

On each client, save the token with `agentkit store login --url <store URL>`, and write the address of the owner in `~/.config/agentkit-issue/config.toml`, or in the same folder under `$XDG_CONFIG_HOME`:

```toml
url = "http://issue-host:8767"
```

On Windows, which has no `agentkit store`, write the token file `~/.config/agentkit/store.json` yourself, in the form `{"url": "<store URL>", "token": "<token>"}`.

[^folder]: Issue folder
[^open]: Choice of owner or client
[^server]: Issue service
[^filing]: Filing of review findings
