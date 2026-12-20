# Centralized store

`agentkit store` provides one authenticated gateway for arbitrary agent artifacts and cross-machine conversation transcripts.

## Architecture

- **Gateway and full catalog**: `agentkit store serve` maintains one SQLite catalog of artifact metadata, external session aliases (`t3`, `claude`, `codex`, `antigravity`, `chat`, `file_hash8`), and hashed principal tokens.
- **Hot cache with cold rotation**: uploads land in a bounded local cache and rotate to a compressed append-only cold archive directory (such as a mounted cloud drive). Reads hit the hot cache first and restore transparently from cold storage on cache miss.
- **Two access roles**: `trusted` principals can bind and resolve external session aliases (`t3`, `claude`, `codex`, `antigravity`, `chat`, `file_hash8`); `sandbox` principals can write only their own artifacts and read any artifact by its 128-bit random `art_<32hex>` ID without binding or enumerating external aliases.

## Configuration

Add a `store` object to `~/.agentkit/config.json`:

```json
{
  "store": {
    "url": "https://store.example.test",
    "tokenFile": "/path/to/token"
  }
}
```

CLI commands load credentials automatically from config or `AGENTKIT_STORE_URL` and `AGENTKIT_STORE_TOKEN_FILE`, keeping tokens out of command arguments.

## Common commands

```bash
agentkit store put ./report.tar.gz          # upload and print art_<32hex>
agentkit store get art_<32hex> -o out.tgz   # fetch artifact by ID
agentkit store meta art_<32hex>             # inspect metadata and aliases
agentkit store resolve <any-id>             # map T3, native, or chat thread ID
agentkit store view <any-id> --view messages
agentkit store push-session <thread-or-jsonl>
agentkit store sync                         # incrementally sync local sessions
```

## Server administration

```bash
agentkit store token ensure host --role trusted --out ~/.config/agentkit-store/token
agentkit store token ensure sandbox-a --role sandbox --out /tmp/sandbox-a.token
agentkit store token revoke sandbox-a
agentkit store token list
agentkit store serve --host 127.0.0.1 --port 17898 --cold-dir /cloud/store
agentkit store rotate --cold-dir /cloud/store
```
