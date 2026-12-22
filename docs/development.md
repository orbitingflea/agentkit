# Development

From the repository root with a Python virtual environment active, run

```sh
python -m pip install -e '.[dev]'
cargo build --release --locked --workspace --manifest-path hooks-rs/Cargo.toml
cargo test --locked --workspace --manifest-path hooks-rs/Cargo.toml
export AGENTKIT_HOOKS_RUNNER_BIN="$PWD/hooks-rs/target/release/agentkit-hooks-runner"
python -m pytest
(cd src/agentkit/_sync && npm ci && npm run typecheck && npm test)
```

The end-to-end settings test needs the native runner and Node.js. It runs in a temporary home. Some sandbox tests need working user namespaces and `bwrap`.

## Linux filesystem pitfalls (ext4 and read-only reflink copies)

- **Git stat cache on ext4:** staging two trees through a single git index on ext4 can miss a same-size edit with preserved mtime because ext4 reuses inode numbers when a second copy is written (btrfs does not reuse inodes). Use a fresh git index per tree when diffing or patching copied trees on ext4.
- **`cp --parents --preserve=mode` on read-only directories:** copying multiple tracked files from a read-only (`0555`) repository directory with `cp --parents --preserve=mode` creates each new parent directory as `0555` after the first file, breaking subsequent files in that directory and forcing fallback from reflink to full copy. Pre-create sorted ancestor directories with `os.mkdir` before reflink-copying files.
