# Development

From the repository root with a Python virtual environment active, run

```sh
python -m pip install -e '.[dev]'
cargo build --release --locked --workspace --manifest-path hooks-rs/Cargo.toml
cargo test --locked --workspace --manifest-path hooks-rs/Cargo.toml
export AGENTKIT_HOOKS_RUNNER_BIN="$PWD/hooks-rs/target/release/agentkit-hooks-runner"
export PATH="$PWD/hooks-rs/target/release:$PATH"
python -m pytest
(cd src/agentkit/_sync && npm ci && npm run typecheck && npm test)
```

The end-to-end settings test needs the native runner and Node.js. It runs in a temporary home. Some sandbox tests need working user namespaces and `bwrap`.
