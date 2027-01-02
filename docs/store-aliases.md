---
type: Guide
title: "Updating an artifact with more than one name"
description: "Give an artifact several names, and move a name such as latest to a new artifact."
tags: [store]
sources:
  - id: server
    resource: "../src/agentkit/store/_server.py"
    title: "Store HTTP server"
  - id: types
    resource: "../src/agentkit/_store_access/_types.py"
    title: "Alias limits"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T08:35:56+00:00
status: stable
---

# Updating an artifact with more than one name

An artifact has a permanent random ID. A write with `--alias` selects an existing owned artifact or creates a new one if none of the names match. All existing matches must refer to the same artifact. A different owner cannot replace it or take its names.

A name such as `release:latest` can point to a succession of artifacts. Supply it with `--move-alias` to change that reference without using it to select the artifact whose contents will be replaced.

```sh
agentkit store put first.tar --alias build:1 --move-alias release:latest
agentkit store put second.tar --alias build:2 --move-alias release:latest
agentkit store get --alias build:1 --out previous.tar
agentkit store get --alias release:latest --out current.tar
```

The second write leaves the first artifact readable by its ID and `build:1`. Writing to `build:1` again leaves `release:latest` on the second artifact unless the write moves it back explicitly. The previous artifact remains available by ID even if the moved name was its last alias.

`PUT /v1/aliases` accepts repeated `alias` and `move_alias` query parameters. Use at least one `alias`. The same name cannot occur in both groups. Query-string writes accept at most 1024 entries, subject to HTTP request line limits.[^types]

For larger alias lists, `POST /v1/aliases` (and `POST /v1/encoded/aliases` for encoded uploads) carries the alias metadata in the request body instead of the request line. The body starts with one UTF-8 JSON object line terminated by `\n` containing `aliases` (non-empty list of strings) and optional `move_aliases` and `if_content_type`, followed immediately by the raw content bytes (or delta bytes under `Content-Encoding: rdiff, gzip`). The store chooses the target from all fixed aliases, enforces up to 65,536 total entries per call, and commits the content and all alias bindings together. `StoreClient` switches to `POST /v1/aliases` automatically when the alias count exceeds 1024 or the encoded query string exceeds 4 KiB.[^server][^types]

A successful write returns the target artifact with its complete alias set. The write and all transfers commit together.

The optional `if_content_type` condition checks only the artifact selected for replacement. An unmet condition returns HTTP 412. Foreign ownership returns 403 and conflicting fixed aliases return 409. None of these errors transfers any name.[^server]

[^server]: Store HTTP server
[^types]: Alias limits
