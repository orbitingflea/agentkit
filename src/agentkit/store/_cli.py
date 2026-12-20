"""Command-line interface for the artifact store."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from agentkit.store._archive import RcloneArchive
from agentkit.store._client import StoreClient, resolve_client_config_path
from agentkit.store._server import DEFAULT_MAX_BYTES, serve
from agentkit.store._storage import LocalStore, restore_catalog
from agentkit.store._tokens import (
    issue_token,
    list_tokens,
    revoke_token,
    write_client_config,
)
from agentkit.store._types import StoreError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit store",
        description="Run or call the authenticated local artifact store.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_cmd = sub.add_parser("serve", help="Run the HTTP artifact store server.")
    serve_cmd.add_argument("--data-dir", type=Path, required=True)
    serve_cmd.add_argument("--tokens", type=Path, required=True)
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8765)
    serve_cmd.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    serve_cmd.add_argument("--cold-remote", default=None)

    sync_cmd = sub.add_parser(
        "sync",
        help="Back up blobs and catalog to cold archive and evict excess cache.",
    )
    sync_cmd.add_argument("--data-dir", type=Path, required=True)
    sync_cmd.add_argument("--cold-remote", required=True)
    sync_cmd.add_argument("--max-cache-bytes", type=int, default=None)
    sync_cmd.add_argument("--json", action="store_true", dest="as_json")

    restore_cmd = sub.add_parser(
        "restore",
        help="Restore catalog.sqlite3 from cold archive into an empty data directory.",
    )
    restore_cmd.add_argument("--data-dir", type=Path, required=True)
    restore_cmd.add_argument("--cold-remote", required=True)

    token_cmd = sub.add_parser("token", help="Manage server access tokens.")
    token_sub = token_cmd.add_subparsers(dest="token_command", required=True)

    issue_cmd = token_sub.add_parser("issue", help="Issue or rotate a named token.")
    issue_cmd.add_argument("name")
    issue_cmd.add_argument("--tokens", type=Path, required=True)

    revoke_cmd = token_sub.add_parser("revoke", help="Revoke a named token.")
    revoke_cmd.add_argument("name")
    revoke_cmd.add_argument("--tokens", type=Path, required=True)

    list_cmd = token_sub.add_parser("list", help="List issued token names.")
    list_cmd.add_argument("--tokens", type=Path, required=True)

    login_cmd = sub.add_parser(
        "login",
        help="Write a client config file using a bearer token read from stdin.",
    )
    login_cmd.add_argument("--url", required=True)
    login_cmd.add_argument("--config", type=Path, default=None)

    put_cmd = sub.add_parser("put", help="Upload or overwrite an artifact.")
    put_cmd.add_argument("file", type=Path)
    put_cmd.add_argument("--id", dest="artifact_id", default=None)
    put_cmd.add_argument("--content-type", default="application/octet-stream")
    put_cmd.add_argument("--config", type=Path, default=None)
    put_cmd.add_argument("--json", action="store_true", dest="as_json")

    get_cmd = sub.add_parser("get", help="Download an artifact by ID.")
    get_cmd.add_argument("artifact_id")
    get_cmd.add_argument("--out", type=Path, default=None)
    get_cmd.add_argument("--config", type=Path, default=None)

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    cold_archive = (
        RcloneArchive(args.cold_remote) if args.cold_remote is not None else None
    )
    server = serve(
        data_dir=args.data_dir,
        tokens_path=args.tokens,
        host=args.host,
        port=args.port,
        max_bytes=args.max_bytes,
        cold_archive=cold_archive,
    )

    def _stop(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, _stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)
        server.server_close()
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    store = LocalStore(
        args.data_dir,
        cold_archive=RcloneArchive(args.cold_remote),
        max_cache_bytes=args.max_cache_bytes,
    )
    result = store.sync_cold()
    if args.as_json:
        print(json.dumps(result.to_dict(), sort_keys=True))
    else:
        print(
            f"uploaded={result.uploaded_blobs} "
            f"evicted={result.evicted_blobs} "
            f"evicted_bytes={result.evicted_bytes} "
            f"cached_bytes={result.cached_bytes}"
        )
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    count = restore_catalog(args.data_dir, RcloneArchive(args.cold_remote))
    print(f"Restored {count} artifacts into {args.data_dir / 'catalog.sqlite3'}")
    return 0


def _cmd_token(args: argparse.Namespace) -> int:
    if args.token_command == "issue":
        if not args.name.strip():
            raise StoreError("token name must not be empty")
        print(issue_token(args.tokens, args.name))
        return 0
    if args.token_command == "revoke":
        if not revoke_token(args.tokens, args.name):
            print(f"agentkit store: token {args.name!r} not found", file=sys.stderr)
            return 1
        return 0
    for name in list_tokens(args.tokens):
        print(name)
    return 0


def _cmd_login(args: argparse.Namespace) -> int:
    token = sys.stdin.read().strip()
    if not token:
        raise StoreError("bearer token is required on stdin")
    target = resolve_client_config_path(args.config)
    write_client_config(target, args.url, token)
    print(f"Wrote client config to {target}")
    return 0


def _cmd_put(args: argparse.Namespace) -> int:
    client = StoreClient.from_config(args.config)
    if args.artifact_id:
        artifact = client.replace_file(
            args.artifact_id,
            args.file,
            content_type=args.content_type,
        )
    else:
        artifact = client.upload_file(args.file, content_type=args.content_type)
    if args.as_json:
        print(json.dumps(artifact.to_dict(), sort_keys=True))
    else:
        print(artifact.artifact_id)
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    client = StoreClient.from_config(args.config)
    if args.out is not None:
        client.download_file(args.artifact_id, args.out)
    else:
        sys.stdout.buffer.write(client.download_bytes(args.artifact_id))
        sys.stdout.buffer.flush()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `agentkit store`."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "sync":
            return _cmd_sync(args)
        if args.command == "restore":
            return _cmd_restore(args)
        if args.command == "token":
            return _cmd_token(args)
        if args.command == "login":
            return _cmd_login(args)
        if args.command == "put":
            return _cmd_put(args)
        if args.command == "get":
            return _cmd_get(args)
    except (StoreError, OSError) as exc:
        print(f"agentkit store: {exc}", file=sys.stderr)
        return 1
    return 2
