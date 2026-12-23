# Development

From the repository root with a Python virtual environment active, run

```sh
python -m pip install -e '.[dev]'
cargo build --release --locked --workspace --manifest-path hooks-rs/Cargo.toml
cargo test --locked --workspace --manifest-path hooks-rs/Cargo.toml
(cd session-reader && bazel build --override_module="rattle=$RATTLE/rattle" //... && install -D bazel-bin/reader/reader out/agentkit-session-reader)
export AGENTKIT_SESSION_READER_BIN="$PWD/session-reader/out/agentkit-session-reader"
export AGENTKIT_HOOKS_RUNNER_BIN="$PWD/hooks-rs/target/release/agentkit-hooks-runner"
python -m pytest
(cd src/agentkit/_sync && npm ci && npm run typecheck && npm test)
```

The end-to-end settings test needs the native runner and Node.js. It runs in a temporary home. Some sandbox tests need working user namespaces and `bwrap`. The store's cold storage tests need `restic` 0.17 or later on `PATH`.

The session reader in `session-reader/` is written in [Rattle](https://github.com/anthropics/rattle) and needs Bazel. Check out Rattle at the commit that `session-reader/MODULE.bazel` names, build its compiler, and set `RATTLE` to that checkout. The same command with `bazel test` in place of `bazel build` checks the proofs and runs the tests. It runs on x86-64 Linux. An installed agentkit finds the program `agentkit-session-reader` on `PATH`.

## Git stat cache on ext4

Staging two trees through a single git index on ext4 can miss a same-size edit with preserved mtime because ext4 often gives the second copy the inode numbers that the first copy released. Use a fresh git index per tree when diffing or patching copied trees on ext4.
