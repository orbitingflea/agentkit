# Cold storage for the artifact store

`agentkit store sync` copies the store to a [restic](https://restic.net) repository and can then free local disk space. `agentkit store serve` reads content from the repository when the local file is gone or has the wrong size. Both need `restic` 0.17 or later and [`agentkit-store-core`](../store-core/README.md) on `PATH`, and an `rclone:` repository also needs `rclone`.

Create the repository once. Keep a second copy of the password away from this machine. Nobody can read the repository without it.

```sh
restic --repo rclone:drive:agentkit-store --password-file restic-password init
agentkit store sync --data-dir data --cold-repo rclone:drive:agentkit-store restic-password --max-cache-bytes 8589934592
agentkit store serve --data-dir data --tokens tokens.json --cold-repo rclone:drive:agentkit-store restic-password
```

The repository must be on other storage than the store. Sync refuses a local repository that contains the data directory or lies in it.

Each sync adds one restic snapshot. It holds the whole catalog and the content that no earlier snapshot has. Snapshots are never complete copies of the store, so do not run `restic forget`: it can remove the only copy of content. Every version of an artifact that was current during a sync stays in the repository. Sync checks the SHA-256 of new content before the backup, and one damaged local file stops it.

When local content is larger than `--max-cache-bytes`, sync picks the oldest archived files until seven eighths of the limit remain. It reads that whole batch back from the repository and checks every SHA-256 before it deletes any of it. One bad file stops the deletion of the batch and sync exits with an error. The read-back needs free disk space for the batch.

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
