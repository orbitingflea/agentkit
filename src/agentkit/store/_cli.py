"""Command-line interface for the artifact store."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from agentkit.agent import (
    SESSION_VIEWS,
    AgentKitAgentError,
    default_transcript_roots,
    render_session_view,
)
from agentkit.store._archive import ResticArchive
from agentkit.store._client import StoreClient, resolve_client_config_path
from agentkit.store._native import sync_native
from agentkit.store._server import DEFAULT_MAX_BYTES, serve
from agentkit.store._storage import LocalStore
from agentkit.store._tokens import (
    issue_token,
    list_tokens,
    revoke_token,
    write_client_config,
)
from agentkit.store._transcript import fetch_transcript_view
from agentkit.store._types import Artifact, StoreError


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
    serve_cmd.add_argument(
        "--cold-repo",
        nargs=2,
        metavar=("REPOSITORY", "PASSWORD_FILE"),
        help="Read evicted blobs from this restic URL or absolute path.",
    )

    sync_cmd = sub.add_parser(
        "sync",
        help="Back up local store blobs and catalog to cold storage and evict hot cache.",
    )
    sync_cmd.add_argument("--data-dir", type=Path, required=True)
    sync_cmd.add_argument(
        "--cold-repo",
        nargs=2,
        metavar=("REPOSITORY", "PASSWORD_FILE"),
        required=True,
        help="Back up to this initialized restic URL or absolute path.",
    )
    sync_cmd.add_argument("--max-cache-bytes", type=int, default=None)
    sync_cmd.add_argument("--json", action="store_true", dest="as_json")

    merge_cmd = sub.add_parser(
        "merge-packs", help="Merge small files in cold storage into large ones."
    )
    merge_cmd.add_argument("--data-dir", type=Path, required=True)
    merge_cmd.add_argument(
        "--cold-repo",
        nargs=2,
        metavar=("REPOSITORY", "PASSWORD_FILE"),
        required=True,
        help="Merge files in this restic URL or absolute path.",
    )

    export_cmd = sub.add_parser(
        "export",
        help="Run a command on the content of many artifacts, one batch at a time.",
        description="Run COMMAND in a temporary directory with one batch of artifacts. "
        "Each file has the ID of its artifact as its name. The directory is deleted "
        "before the next batch. The exit status is the highest one of all batches.",
    )
    export_cmd.add_argument("--data-dir", type=Path, required=True)
    export_cmd.add_argument(
        "--cold-repo",
        nargs=2,
        metavar=("REPOSITORY", "PASSWORD_FILE"),
        help="Read evicted blobs from this restic URL or absolute path.",
    )
    export_cmd.add_argument(
        "--ids",
        type=Path,
        metavar="FILE",
        help="Export only the artifact IDs in this file. Default: every artifact.",
    )
    export_cmd.add_argument("program", nargs="+", metavar="COMMAND")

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

    put_cmd = sub.add_parser("put", help="Upload, upsert, or overwrite an artifact.")
    put_cmd.add_argument("file", type=Path)
    put_cmd.add_argument("--id", dest="artifact_id", default=None)
    put_cmd.add_argument("--alias", action="append", default=[])
    put_cmd.add_argument(
        "--move-alias",
        action="append",
        default=[],
        help="Transfer this owned alias to the result selected by --alias (repeatable).",
    )
    put_cmd.add_argument("--content-type", default="application/octet-stream")
    put_cmd.add_argument("--config", type=Path, default=None)
    put_cmd.add_argument("--json", action="store_true", dest="as_json")

    get_cmd = sub.add_parser("get", help="Download an artifact by ID or alias.")
    get_cmd.add_argument("artifact_id", nargs="?", default=None)
    get_cmd.add_argument("--alias", default=None)
    get_cmd.add_argument("--out", type=Path, default=None)
    get_cmd.add_argument("--config", type=Path, default=None)

    alias_cmd = sub.add_parser(
        "alias", help="Bind or resolve external artifact aliases."
    )
    alias_sub = alias_cmd.add_subparsers(dest="alias_command", required=True)

    bind_cmd = alias_sub.add_parser(
        "bind", help="Bind one or more external aliases to an existing artifact."
    )
    bind_cmd.add_argument("artifact_id")
    bind_cmd.add_argument("aliases", nargs="+")
    bind_cmd.add_argument("--config", type=Path, default=None)
    bind_cmd.add_argument("--json", action="store_true", dest="as_json")

    resolve_cmd = alias_sub.add_parser(
        "resolve", help="Resolve an external alias to its artifact metadata."
    )
    resolve_cmd.add_argument("alias")
    resolve_cmd.add_argument("--config", type=Path, default=None)
    resolve_cmd.add_argument("--json", action="store_true", dest="as_json")

    native = sub.add_parser(
        "sync-native",
        help="Upload new or changed native transcripts by provider and session ID.",
    )
    native.add_argument("--config", type=Path)
    native.add_argument(
        "--root",
        type=Path,
        action="append",
        help="Override transcript roots (repeatable).",
    )

    view_cmd = sub.add_parser(
        "view",
        help="Read and render a stored transcript by artifact ID or alias.",
    )
    view_cmd.add_argument("artifact_id", nargs="?", default=None)
    view_cmd.add_argument("--alias", default=None)
    view_cmd.add_argument(
        "--view",
        choices=sorted(SESSION_VIEWS),
        default="trace",
    )
    view_cmd.add_argument("--limit", type=int, default=None)
    view_cmd.add_argument("--max-chars", type=int, default=None)
    view_cmd.add_argument("--json", action="store_true", dest="as_json")
    view_cmd.add_argument("--config", type=Path, default=None)

    return parser


def _open_archive(cold_repo: Sequence[str]) -> ResticArchive:
    repository, password_file = cold_repo
    return ResticArchive(repository, Path(password_file))


def _cmd_serve(args: argparse.Namespace) -> int:
    server = serve(
        data_dir=args.data_dir,
        tokens_path=args.tokens,
        host=args.host,
        port=args.port,
        max_bytes=args.max_bytes,
        cold_archive=_open_archive(args.cold_repo) if args.cold_repo else None,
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
    store = LocalStore(args.data_dir, cold_archive=_open_archive(args.cold_repo))
    result = store.sync_cold(max_cache_bytes=args.max_cache_bytes)
    if args.as_json:
        print(json.dumps(result.to_dict(), sort_keys=True))
    else:
        print(
            f"uploaded={result.uploaded_blobs} "
            f"skipped={result.skipped_blobs} "
            f"evicted={result.evicted_blobs} "
            f"evicted_bytes={result.evicted_bytes}"
        )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    store = LocalStore(
        args.data_dir,
        cold_archive=_open_archive(args.cold_repo) if args.cold_repo else None,
    )
    ids = args.ids.read_text(encoding="utf-8").split() if args.ids else None
    status = 0
    for batch in store.export(ids):
        proc = subprocess.run(
            args.program, cwd=batch, stdin=subprocess.DEVNULL, check=False
        )
        status = max(status, abs(proc.returncode))
    return status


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


def _print_artifact(artifact: Artifact, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(artifact.to_dict(), sort_keys=True))
    else:
        print(artifact.artifact_id)


def _cmd_put(args: argparse.Namespace) -> int:
    if args.move_alias and not args.alias:
        raise StoreError("--move-alias requires --alias")
    if args.artifact_id is not None and args.alias:
        raise StoreError("cannot combine --id and --alias")
    client = StoreClient.from_config(args.config)
    if args.artifact_id is not None:
        artifact = client.replace_file(
            args.artifact_id,
            args.file,
            content_type=args.content_type,
        )
    elif args.alias:
        artifact = client.upsert_file_by_aliases(
            args.alias,
            args.file,
            move_aliases=args.move_alias,
            content_type=args.content_type,
        )
    else:
        artifact = client.upload_file(args.file, content_type=args.content_type)
    _print_artifact(artifact, as_json=args.as_json)
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    if (args.artifact_id is None) == (args.alias is None):
        raise StoreError("pass exactly one of artifact_id or --alias")
    client = StoreClient.from_config(args.config)
    if args.alias is not None:
        download_file = client.download_file_by_alias
        download_bytes = client.download_bytes_by_alias
        target = args.alias
    else:
        download_file = client.download_file
        download_bytes = client.download_bytes
        target = args.artifact_id
    if args.out is not None:
        download_file(target, args.out)
    else:
        sys.stdout.buffer.write(download_bytes(target))
        sys.stdout.buffer.flush()
    return 0


def _cmd_alias(args: argparse.Namespace) -> int:
    client = StoreClient.from_config(args.config)
    if args.alias_command == "bind":
        artifact = client.bind_aliases(args.artifact_id, args.aliases)
    else:
        artifact = client.resolve_alias(args.alias)
    _print_artifact(artifact, as_json=args.as_json)
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    client = StoreClient.from_config(args.config)
    session_view = fetch_transcript_view(
        client,
        artifact_id=args.artifact_id,
        alias=args.alias,
        view=args.view,
        limit=args.limit,
    )
    if args.as_json:
        print(json.dumps(session_view.to_dict(), ensure_ascii=False))
    else:
        rendered = render_session_view(session_view, max_chars=args.max_chars)
        if rendered:
            print(rendered)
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
        if args.command == "merge-packs":
            archive = _open_archive(args.cold_repo)
            LocalStore(args.data_dir, cold_archive=archive).merge_packs()
            return 0
        if args.command == "export":
            return _cmd_export(args)
        if args.command == "token":
            return _cmd_token(args)
        if args.command == "login":
            return _cmd_login(args)
        if args.command == "put":
            return _cmd_put(args)
        if args.command == "get":
            return _cmd_get(args)
        if args.command == "alias":
            return _cmd_alias(args)
        if args.command == "sync-native":
            result = sync_native(
                resolve_client_config_path(args.config),
                args.root or default_transcript_roots(),
            )
            print(json.dumps(result))
            return 0
        if args.command == "view":
            return _cmd_view(args)
    except (StoreError, AgentKitAgentError, OSError) as exc:
        print(f"agentkit store: {exc}", file=sys.stderr)
        return 1
    return 2
