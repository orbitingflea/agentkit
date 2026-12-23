# Decisions of the artifact store

This program decides whose token a request carries, what a read gives back, how the artifact store may change its catalog, and which local files a [sync to cold storage](../docs/store-cold-archive.md) archives and deletes. It is written in [Rattle](https://github.com/anthropics/rattle). A proof checker confirms that the code follows the rules in `catalog/specs/`, `reads/specs/` and `sync/specs/`. If the code breaks a rule, the build fails.

The program keeps no files and opens no database. `agentkit.store` takes the locks, reads the facts, and starts the program. It then does what the program says, or reports the refusal.

For the catalog and for syncs, `specs/World.antt` describes the store and one step of change, and `lemmas/Story.antt` proves the rules below for every sequence of steps.

## What is proven

For requests that change the catalog:

- An owner's requests never change an artifact or a name of another owner.
- An artifact keeps its ID and its owner. A new artifact never takes an ID that is in use.
- A name goes to another artifact only by a request that lists it as `moving`.
- The program refuses a request only for a reason that is true, and names that reason.

For access tokens and reads:

- A request has an owner only if the token file has the hash of its token under that owner.
- A read gives back a local file only if it has the size in the catalog, and a file from the archive only if it has the right hash.
- A read keeps a file from the archive only if an artifact still has this content.

For every mix of requests, reads and syncs, also if a sync stops at any point and a new one begins:

- Every name leads to an artifact, and the content of every artifact has a good copy in the store or in the archive. This stays true if a backup stores wrong bytes.
- A sync deletes a local file only after a read-back of the whole batch from the archive gave the right hashes.
- Nothing in the archive changes or goes away. A sync never adds content that the archive has already.
- A local file that was damaged before the hash check never gets into the archive.
- After a sync, the archive has the content of every artifact in the catalog that the sync copied.
- Every file that a sync wants to link is there, because the store lock covers the copy of the catalog and the links.
- A sync deletes only archived files, the oldest first, until seven eighths of the limit remain or no archived file is left.
- A sync does not begin if its repository is a local directory that contains the store or lies in it.
- Each sync ends after at most seven steps.

## What is assumed

- The store reports what it finds truthfully and does exactly what the program says.
- The file system, the catalog database and the archive work normally and answer truthfully.
- Nobody else deletes or changes what the archive holds. Its storage is separate from the local disk, and a read-back with an empty cache really comes from it.
- Different content has different SHA-256 hashes.
- Access tokens have not leaked.

The store takes care of the rest, and `tests/store/` checks it: requests, reads and the first two steps of a sync hold the same lock, only one sync or merge of packs runs at a time, each read-back starts with an empty cache, an export gives out only files with the right hash, and no command removes snapshots.

## Lines

Both sides write lines of fields with a tab between them. The store writes each field with percent encoding, so a field can contain any text.

### Requests for changes

The store writes one question, and the program writes one answer.

| Line | Fields |
| --- | --- |
| 1 | `write`, the hash of the new content, and `1` if the proposed ID is in use or `0` if not. For a change of names only, `bind`. |
| 2 | The owner who asks. |
| 3 | `new`, or `exact` and the artifact with the requested ID, or `named` and the content type that the selected artifact must have. The artifact and the content type can be absent. |
| 4 and later | `fixed` or `moving`, a name, and the artifact that the name leads to now, if any. |

An artifact is five fields: ID, owner, hash, content type, and `1` if another artifact has the same content or `0` if not.

| Answer | Meaning |
| --- | --- |
| `insert` | Add an artifact with the proposed ID. |
| `replace`, ID, hash | Give this artifact the new content, then delete the file with this hash. Without a hash, delete nothing. |
| `bind`, ID | Add the names to this artifact. |
| `refused`, reason | Change nothing. The reason is `missing`, `foreign`, `conflict`, `wrong_type` or `id_taken`. `foreign` can also give the name that belongs to another owner. |

### Tokens and reads

The store writes one question, and the program writes one answer.

| Question | Answer |
| --- | --- |
| `owner_of` and the hash of a token. Each later line is the owner and the hash of a known token. | `owner` and the owner, or `unknown`. |
| `look`, the size in the catalog, `1` if there is an archive or `0` if not, and the size of the local file if there is one. | `serve` the local file, `fetch` the content from the archive, or give an error: `lost` or `damaged`. |
| `keep`, the right hash, the hash of the fetched file, and `1` if an artifact still has this content or `0` if not. | `publish` the file as the local file and serve it, only `serve` it, or `refuse` it. |

### Syncs

The store begins with the line `sync`, the limit for local files in bytes or an empty field, the repository, the path that the repository has if it is local, and the paths of the directories of the store. The program then writes a line with the next step, and the store answers each one with a report.

| Step | What the store does | Report |
| --- | --- | --- |
| `capture` | Take the store lock and copy the catalog. | `captured`, then for each content in the copy its hash and `1` if it is archived or `0` if not |
| `link`, hashes | Link these local files next to the copy, then release the store lock. | `linked` |
| `hash`, hashes | Hash these links. | `hashed`, then the hashes in the same order |
| `back_up` | Add the copy and the links to the archive. | `backed_up` |
| `survey` | List the local files. | `surveyed`, then for each file its name, size, time of last use in nanoseconds, and `1` if it is archived or `0` if not |
| `read_back`, hashes | Restore these files with an empty cache and hash them. | `restored`, then the hashes in the same order |
| `delete`, hashes | Delete these local files. | `deleted` |
| `finish`, counts | Nothing. The counts are new content, content that was archived before, deleted files and their bytes. | |
| `fail`, reason | Nothing. The reason is `overlap`, `local_damage` or `archive_damage` with a hash, `too_large` or `out_of_order`. | |

## Build

See [Development](../docs/development.md). `bazel test //...` checks the proofs and runs the tests.
