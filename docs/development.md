---
type: Guide
title: "Development"
description: "Build every component from source and run the tests."
tags: [development]
sources:
  - id: reader-module
    resource: "../session-reader/MODULE.bazel"
    title: "Pinned Rattle commit"
  - id: bridge
    resource: "../src/agentkit/_sync/hooks/bridge.ts"
    title: "Native hook runner lookup"
  - id: restic-018
    resource: "https://github.com/restic/restic/pull/5183"
    title: "restic 0.18, --repack-smaller-than"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T14:44:40+00:00
status: stable
---

# Development

From the repository root with a Python virtual environment active, run

```sh
python -m pip install -e '.[dev]'
cargo build --release --locked --workspace --manifest-path hooks-rs/Cargo.toml
cargo test --locked --workspace --manifest-path hooks-rs/Cargo.toml
(cd session-reader && bazel build --override_module="rattle=$RATTLE/rattle" //... && install -D bazel-bin/reader/reader out/agentkit-session-reader)
export AGENTKIT_SESSION_READER_BIN="$PWD/session-reader/out/agentkit-session-reader"
(cd store-core && bazel build --override_module="rattle=$RATTLE/rattle" //... && install -D bazel-bin/program/program out/agentkit-store-core)
export AGENTKIT_STORE_CORE_BIN="$PWD/store-core/out/agentkit-store-core"
(cd delivery-core && bazel build --override_module="rattle=$RATTLE/rattle" //... && install -D bazel-bin/program/program out/agentkit-delivery-core)
export AGENTKIT_DELIVERY_CORE_BIN="$PWD/delivery-core/out/agentkit-delivery-core"
(cd compactor-core && bazel build --override_module="rattle=$RATTLE/rattle" //... && install -D bazel-bin/program/program out/agentkit-compactor-core)
export AGENTKIT_COMPACTOR_CORE_BIN="$PWD/compactor-core/out/agentkit-compactor-core"
export AGENTKIT_HOOKS_RUNNER_BIN="$PWD/hooks-rs/target/release/agentkit-hooks-runner"
python -m pytest
lint-imports
(cd src/agentkit/_sync && npm ci && npm run typecheck && npm test)
```

The end-to-end settings test needs the native runner[^bridge] and Node.js. It runs in a temporary home. Some sandbox tests need working user namespaces and `bwrap`. The store's tests need `restic` 0.18 or later[^restic-018] and `rdiff` on `PATH`. Voice connector M4A compression tests use `ffmpeg` with AAC support when available on `PATH`.

The session reader in `session-reader/`, the [decisions of the artifact store](../store-core/README.md) in `store-core/`, the [decisions of the chat router](../delivery-core/README.md) in `delivery-core/`, and the [memory compactor scheduler](../compactor-core/README.md) in `compactor-core/` are written in [Rattle](https://github.com/anthropics/rattle) and need Bazel. Check out Rattle at the commit that `session-reader/MODULE.bazel`[^reader-module] names, build its compiler, and set `RATTLE` to that checkout. The same commands with `bazel test` in place of `bazel build` check the proofs and run the tests. The programs run on x86-64 Linux. An installed agentkit finds `agentkit-session-reader`, `agentkit-store-core`, `agentkit-delivery-core`, and `agentkit-compactor-core` on `PATH`.

[^reader-module]: Pinned Rattle commit
[^bridge]: Native hook runner lookup
[^restic-018]: restic 0.18, --repack-smaller-than
