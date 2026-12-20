"""Command-line interface for `agentkit store`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from agentkit.store._client import load_client
from agentkit.store._server import StoreServer
from agentkit.store._storage import ArtifactStore
from agentkit.store._tokens import (
    TokenStore,
    issue_token,
    revoke_token,
    write_client_config,
)
from agentkit.store._types import (
    DEFAULT_HOST,
    DEFAULT_MAX_ARTIFACT_BYTES,
    DEFAULT_PORT,
    StoreError,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit store",
        description="Serve and access the authenticated artifact store.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the artifact store HTTP server.")
    serve.add_argument("--host", default=DEFAULT_HOST)
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--data-dir", type=Path, required=True)
    serve.add_argument("--tokens", type=Path, required=True)
    serve.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_ARTIFACT_BYTES)

    health = sub.add_parser("health", help="Check store connectivity and token.")
    health.add_argument("--config", type=Path, default=None)

    put = sub.add_parser("put", help="Upload or update an artifact.")
    put.add_argument("source", help="File path to upload, or '-' for stdin.")
    put.add_argument("--id", dest="artifact_id", default=None)
    put.add_argument("--content-type", default="application/octet-stream")
    put.add_argument("--config", type=Path, default=None)
    put.add_argument("--json", action="store_true")

    get = sub.add_parser("get", help="Download an artifact by ID.")
    get.add_argument("artifact_id")
    get.add_argument("--out", type=Path, default=None)
    get.add_argument("--config", type=Path, default=None)

    token = sub.add_parser("token", help="Manage server-side bearer tokens.")
    token_sub = token.add_subparsers(dest="token_command", required=True)

    issue = token_sub.add_parser("issue", help="Issue a bearer token for an owner.")
    issue.add_argument("owner")
    issue.add_argument("--tokens", type=Path, required=True)
    issue.add_argument("--url", required=True)
    issue.add_argument("--out", type=Path, required=True)

    revoke = token_sub.add_parser("revoke", help="Revoke tokens for an owner.")
    revoke.add_argument("owner")
    revoke.add_argument("--tokens", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "serve":
            if args.max_bytes < 1:
                raise ValueError("--max-bytes must be positive")
            store = ArtifactStore(args.data_dir)
            tokens = TokenStore(args.tokens)
            server = StoreServer(
                (args.host, args.port),
                store=store,
                tokens=tokens,
                max_bytes=args.max_bytes,
            )
            sys.stderr.write(
                f"[agentkit-store] listening on http://{args.host}:{args.port}\n"
            )
            sys.stderr.flush()
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0

        if args.command == "health":
            client = load_client(args.config)
            print(json.dumps(client.health()))
            return 0

        if args.command == "put":
            client = load_client(args.config)
            if args.source == "-":
                meta = client.put_bytes(
                    sys.stdin.buffer.read(),
                    artifact_id=args.artifact_id,
                    content_type=args.content_type,
                )
            else:
                meta = client.put_file(
                    Path(args.source),
                    artifact_id=args.artifact_id,
                    content_type=args.content_type,
                )
            if args.json:
                print(json.dumps(meta.to_dict()))
            else:
                print(meta.artifact_id)
            return 0

        if args.command == "get":
            client = load_client(args.config)
            if args.out is not None:
                client.get_to_file(args.artifact_id, args.out)
            else:
                data, _ = client.get_bytes(args.artifact_id)
                sys.stdout.buffer.write(data)
            return 0

        if args.token_command == "issue":
            tok = issue_token(args.tokens, args.owner)
            write_client_config(args.out, args.url, tok)
            return 0
        removed = revoke_token(args.tokens, args.owner)
        print(f"revoked {removed} token(s) for {args.owner}")
        return 0
    except (OSError, TypeError, ValueError, StoreError) as exc:
        print(f"agentkit store: {exc}", file=sys.stderr)
        return 1
