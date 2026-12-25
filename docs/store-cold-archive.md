---
type: Guide
title: "Cold storage for the artifact store"
description: "Archive the artifact store to restic, free local disk space, export content in bulk, and recover the store."
tags: [store, backup]
sources:
  - id: core
    resource: "../store-core/README.md"
    title: "Decisions of the artifact store"
  - id: archive
    resource: "../src/agentkit/store/_archive.py"
    title: "restic repository access"
  - id: sync
    resource: "../src/agentkit/store/_sync.py"
    title: "Cold-storage sync"
  - id: storage
    resource: "../src/agentkit/store/_storage.py"
    title: "Bulk export"
  - id: restic-018
    resource: "https://github.com/restic/restic/pull/5183"
    title: "restic 0.18, --repack-smaller-than"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T08:35:56+00:00
status: stable
---

# Cold storage for the artifact store

`agentkit store sync` copies the store to a [restic](https://restic.net) repository and can then free local disk space. `agentkit store serve` reads content from the repository when the local file is gone or has the wrong size. Both need `restic` 0.18 or later and [`agentkit-store-core`](../store-core/README.md) on `PATH`, and an `rclone:` repository also needs `rclone`.[^restic-018][^core]

Create the repository once. Keep a second copy of the password away from this machine. Nobody can read the repository without it.

```sh
restic --repo rclone:drive:agentkit-store --password-file restic-password init
agentkit store sync --data-dir data --cold-repo rclone:drive:agentkit-store restic-password --max-cache-bytes 8589934592
agentkit store serve --data-dir data --tokens tokens.json --cold-repo rclone:drive:agentkit-store restic-password
```

The repository must be on other storage than the store. Sync refuses a local repository that contains the data directory or lies in it.

Each sync adds one restic snapshot. It holds the whole catalog and the content that no earlier snapshot has. Snapshots are never complete copies of the store, so do not run `restic forget`: it can remove the only copy of content. Every version of an artifact that was current during a sync stays in the repository. Sync checks the SHA-256 of new content before the backup, and one damaged local file stops it.

When local content is larger than `--max-cache-bytes`, sync picks the oldest archived files until seven eighths of the limit remain. It reads that whole batch back from the repository and checks every SHA-256 before it deletes any of it. One bad file stops the deletion of the batch and sync exits with an error. The read-back needs free disk space for the batch.[^sync]

## Merging small packs

Restic stores content in files that it calls packs. Each sync adds at least one pack, and most of them are small. Merge them from time to time, for example once a month:

```sh
agentkit store merge-packs --data-dir data --cold-repo rclone:drive:agentkit-store restic-password
```

A merge writes the content of small packs into packs of about 64 MiB and then deletes the small ones. It keeps every snapshot and all of its content. This is the only command that asks `rclone` for permission to delete data. Syncs wait until the merge ends. Reads continue, and a read that loses its pack to the merge tries once more.[^archive]

## Bulk export

`agentkit store export` runs a command on the content of many artifacts, without filling the local cache. This example prints the ID of each artifact that contains a word:

```sh
agentkit store export --data-dir data --cold-repo rclone:drive:agentkit-store restic-password -- rg --files-with-matches --no-messages word
```

The command runs once for each batch of up to 1 GiB, in a temporary directory with one file for each artifact. The name of each file is the artifact ID. An artifact larger than 1 GiB gets its own batch. The next batch replaces the directory, so the disk needs space for about two batches. Use `--ids FILE` to export only the artifact IDs in a file. Only one export runs at a time. Export checks the SHA-256 of every file before the command sees it, and stops at the first bad one. A failed command does not stop the next batch. The exit status is the highest one of all batches.[^storage]

## Recovery

`restic` alone can recover the store. The newest snapshot has the newest catalog, and content is at `/blobs/<first two hex digits>/<SHA-256>` in the snapshot that added it. Restore every complete snapshot into one empty directory, oldest first, to rebuild the data directory. This needs Bash and `jq`:

```bash
set -o pipefail
export RESTIC_REPOSITORY=rclone:drive:agentkit-store RESTIC_PASSWORD_FILE=restic-password
complete='map(select(.summary.total_files_processed == (.paths | length)))'
restic snapshots --json | jq -er "$complete | sort_by(.time)[].id" | while read -r id; do
  restic restore "$id" --target data || exit 1
done
```

The commands succeeded only if the last exit status is 0.

A backup that cannot read some content fails and leaves an incomplete snapshot. Its catalog can name content that is not in the repository, so these commands skip it. The next successful sync stores all current content again where needed.

[^core]: Decisions of the artifact store
[^archive]: restic repository access
[^sync]: Cold-storage sync
[^storage]: Bulk export
[^restic-018]: restic 0.18, --repack-smaller-than
