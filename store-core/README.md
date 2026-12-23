# Decisions of the artifact store

This program decides how the artifact store may change its catalog. It is written in [Rattle](https://github.com/anthropics/rattle). A proof checker confirms that the code follows the rules in `catalog/specs/`. If the code breaks a rule, the build fails.

The program keeps no files and opens no database. `agentkit.store` takes the store lock, reads the facts for one request, and starts the program. It then makes the change that the answer names, or reports the refusal.

`catalog/specs/World.antt` describes the catalog and one step of change. `catalog/lemmas/Story.antt` proves the rules below for every sequence of steps.

## What is proven

- An owner's requests never change an artifact or a name of another owner.
- An artifact keeps its ID and its owner. A new artifact never takes an ID that is in use.
- A name goes to another artifact only by a request that lists it as `moving`.
- Every name leads to an artifact, and the content of every artifact has a local file. A replaced file is deleted only if no other artifact has the same content.
- The program refuses a request only for a reason that is true, and names that reason.

## What is assumed

- The store reports the catalog truthfully and makes exactly the change that it is told, with every requested name.
- Only one request at a time changes the catalog. The store lock ensures this.
- Different content has different SHA-256 hashes.
- Access tokens have not leaked.
- The file system works normally.

The rule about local files does not yet include cold storage.

## Questions and answers

A question and its answer are lines of fields with a tab between them. The store writes each field with percent encoding, so a field can contain any text. The program only compares fields and gives them back.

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

## Build

See [Development](../docs/development.md). `bazel test //...` checks the proofs and runs the tests.
