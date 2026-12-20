"""CLI entrypoint for `agentkit store`."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentkit.agent._view import _resolve_t3_base_dir
from agentkit.store._client import StoreClient, read_token_file, resolve_client_config
from agentkit.store._db import StoreDB
from agentkit.store._errors import StoreAuthError, StoreConfigError, StoreError
from agentkit.store._models import (
    DEFAULT_CACHE_MAX_BYTES,
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_ROTATE_INTERVAL_SECONDS,
    AliasNamespace,
    atomic_write_bytes,
    validate_namespace,
)
from agentkit.store._server import StoreHTTPServer
from agentkit.store._storage import BlobStorage
from agentkit.store._sync import (
    pack_jsonl_file,
    pack_t3_thread,
    sync_local_sessions,
)

DEFAULT_STATE_DIR = Path("~/.local/share/agentkit-store")
DEFAULT_CACHE_DIR = Path("~/.cache/agentkit-store")
DEFAULT_SYNC_LEDGER = Path("~/.agentkit/state/store-sync.json")
DEFAULT_TRANSCRIPT_ROOTS = (
    "~/.claude/projects",
    "~/.codex/sessions",
    "~/.gemini/antigravity-cli/brain",
)


def _default_t3_db_path() -> Path | None:
    base = _resolve_t3_base_dir(None)
    if not base:
        return None
    return Path(base).expanduser() / "statev2.sqlite"


def _parse_alias_flags(raw_aliases: Sequence[str]) -> list[tuple[AliasNamespace, str]]:
    out: list[tuple[AliasNamespace, str]] = []
    for item in raw_aliases:
        if ":" not in item:
            raise StoreConfigError(f"alias must be NAMESPACE:ID, got {item!r}")
        ns_raw, ext = item.split(":", 1)
        ns = validate_namespace(ns_raw.strip())
        out.append((ns, ext.strip()))
    return out


def _client_from_args(args: argparse.Namespace) -> StoreClient:
    cfg = resolve_client_config(
        url=getattr(args, "url", None),
        token_file=getattr(args, "token_file", None),
    )
    return StoreClient(cfg)


def _cmd_put(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    if args.path == "-":
        data = sys.stdin.buffer.read()
        filename = args.filename
    else:
        src = Path(args.path).expanduser()
        if src.is_symlink() or not src.is_file():
            raise StoreConfigError(f"input file not found: {args.path}")
        data = src.read_bytes()
        filename = args.filename or src.name
    aliases = _parse_alias_flags(args.alias or ())
    meta = json.loads(args.meta) if args.meta else None
    result = client.put_bytes(
        data,
        kind="blob",
        filename=filename,
        content_type=args.content_type,
        meta=meta,
        aliases=aliases,
        artifact_id=args.id,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["id"])
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    data, _headers = client.get_bytes(args.id)
    if args.output:
        atomic_write_bytes(Path(args.output).expanduser(), data, mode=0o644)
    else:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    return 0


def _cmd_meta(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    result = client.meta(args.id)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"{result['id']}  {result['kind']}  v{result['version']}  "
            f"{result['size_bytes']}B  {result['storage_state']}  owner={result['owner']}"
        )
        for alias in result.get("aliases", []):
            print(f"  alias  {alias['namespace']}:{alias['external_id']}")
    return 0


def _cmd_resolve(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    matches = client.resolve(args.target, namespace=args.namespace)
    if args.json:
        print(json.dumps({"matches": matches}, ensure_ascii=False, indent=2))
    else:
        if not matches:
            return 1
        for item in matches:
            aliases = ", ".join(
                f"{a['namespace']}:{a['external_id']}" for a in item.get("aliases", [])
            )
            suffix = f"  [{aliases}]" if aliases else ""
            print(
                f"{item['id']}  {item['kind']}  v{item['version']}  "
                f"owner={item['owner']}{suffix}"
            )
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    payload = client.view(
        args.target,
        view=args.view,
        limit=args.limit,
        namespace=args.namespace,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        text = payload.get("text", "")
        if text:
            print(text)
    return 0


def _cmd_push_session(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    extra_aliases = _parse_alias_flags(args.alias or ())
    candidate = Path(args.target).expanduser()
    if candidate.is_file():
        packed = pack_jsonl_file(candidate, extra_aliases=extra_aliases)
    else:
        t3_db = Path(args.t3_db).expanduser() if args.t3_db else _default_t3_db_path()
        if t3_db is None:
            raise StoreConfigError(
                "pass --t3-db or set T3CODE_BASE_DIR to push a T3 thread"
            )
        packed = pack_t3_thread(t3_db, args.target, extra_aliases=extra_aliases)
    result = client.put_bytes(
        packed.payload,
        kind="transcript",
        filename=packed.filename,
        content_type=packed.content_type,
        meta=packed.meta,
        aliases=packed.aliases,
        artifact_id=args.id,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["id"])
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    roots = [
        Path(p).expanduser()
        for p in (
            args.transcript_root if args.transcript_root else DEFAULT_TRANSCRIPT_ROOTS
        )
    ]
    t3_db = Path(args.t3_db).expanduser() if args.t3_db else _default_t3_db_path()
    chat_dir = Path(args.chat_data_dir).expanduser() if args.chat_data_dir else None
    summary = sync_local_sessions(
        client,
        ledger_path=Path(args.ledger).expanduser(),
        t3_state_db=t3_db,
        transcript_roots=roots,
        chat_data_dir=chat_dir,
    )
    if args.json:
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    else:
        print(
            f"scanned={summary.scanned} uploaded={summary.uploaded} "
            f"updated={summary.updated} unchanged={summary.unchanged} "
            f"failed={summary.failed}"
        )
    return 0 if summary.failed == 0 else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    db = StoreDB(Path(args.state_dir).expanduser() / "catalog.sqlite")
    storage = BlobStorage(
        db,
        Path(args.cache_dir).expanduser(),
        Path(args.cold_dir).expanduser() if args.cold_dir else None,
        cache_max_bytes=args.cache_max_bytes,
        max_upload_bytes=args.max_upload_bytes,
    )
    httpd = StoreHTTPServer(
        (args.host, args.port),
        db,
        storage,
        rotate_interval=args.rotate_interval,
    )
    httpd.start_background_rotation()

    def _stop(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0


def _cmd_rotate(args: argparse.Namespace) -> int:
    db = StoreDB(Path(args.state_dir).expanduser() / "catalog.sqlite")
    storage = BlobStorage(
        db,
        Path(args.cache_dir).expanduser(),
        Path(args.cold_dir).expanduser(),
        cache_max_bytes=args.cache_max_bytes,
    )
    report = storage.rotate()
    if args.json:
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        print(
            f"archived={report.archived} evicted={report.evicted} "
            f"evicted_bytes={report.evicted_bytes}"
        )
    return 0


def _cmd_token(args: argparse.Namespace) -> int:
    db = StoreDB(Path(args.state_dir).expanduser() / "catalog.sqlite")
    if args.token_cmd == "ensure":
        out_path = Path(args.out).expanduser()
        if not args.rotate:
            try:
                existing = read_token_file(out_path)
                rec = db.tokens.authenticate(existing)
            except (StoreConfigError, StoreAuthError):
                rec = None
            if (
                rec is not None
                and rec.principal == args.principal
                and rec.role == args.role
            ):
                return 0
        raw_token, _record = db.tokens.mint_token(
            args.principal, args.role, replace=True
        )
        atomic_write_bytes(out_path, (raw_token + "\n").encode("utf-8"), mode=0o600)
        return 0
    if args.token_cmd == "revoke":
        count = db.tokens.revoke_token(args.principal)
        if args.json:
            print(json.dumps({"principal": args.principal, "revoked": count}))
        else:
            print(f"revoked={count}")
        return 0
    rows = db.tokens.list_tokens(include_revoked=args.all)
    if args.json:
        print(json.dumps([r.to_dict() for r in rows], ensure_ascii=False, indent=2))
    else:
        for r in rows:
            state = "active" if r.revoked_at is None else f"revoked:{r.revoked_at}"
            print(
                f"{r.principal}  {r.role}  {state}  "
                f"created={r.created_at}  last_used={r.last_used_at or '-'}"
            )
    return 0


def _add_client_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--url", help="Override store base URL.")
    parser.add_argument("--token-file", help="Override path to bearer token file.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentkit store",
        description="Store and retrieve artifacts and cross-machine transcripts.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_put = sub.add_parser(
        "put", help="Upload a file or stdin and print its artifact ID."
    )
    _add_client_flags(p_put)
    p_put.add_argument("path", help="Local file path or '-' for stdin.")
    p_put.add_argument("--filename", help="Optional display filename.")
    p_put.add_argument("--content-type", help="Optional MIME content type.")
    p_put.add_argument("--id", help="Existing artifact ID to overwrite (owner only).")
    p_put.add_argument("--meta", help="Optional JSON metadata object.")
    p_put.add_argument(
        "--alias", action="append", help="Attach NAMESPACE:EXTERNAL_ID alias."
    )
    p_put.add_argument("--json", action="store_true", help="Print JSON metadata.")

    p_get = sub.add_parser("get", help="Download an artifact by ID.")
    _add_client_flags(p_get)
    p_get.add_argument("id", help="Artifact ID (art_...).")
    p_get.add_argument(
        "-o", "--output", help="Write payload to file instead of stdout."
    )

    p_meta = sub.add_parser("meta", help="Show artifact metadata and aliases.")
    _add_client_flags(p_meta)
    p_meta.add_argument("id", help="Artifact ID (art_...).")
    p_meta.add_argument("--json", action="store_true", help="Print JSON output.")

    p_res = sub.add_parser(
        "resolve", help="Resolve any unified or external session ID."
    )
    _add_client_flags(p_res)
    p_res.add_argument(
        "target", help="Artifact ID, T3 ID, native session ID, or chat thread ID."
    )
    p_res.add_argument("--namespace", help="Optional alias namespace filter.")
    p_res.add_argument("--json", action="store_true", help="Print JSON output.")

    p_view = sub.add_parser("view", help="Render a transcript view from the store.")
    _add_client_flags(p_view)
    p_view.add_argument(
        "target", help="Artifact ID, T3 ID, native session ID, or chat thread ID."
    )
    p_view.add_argument(
        "--view", default="messages", choices=("messages", "trace", "activity")
    )
    p_view.add_argument("--limit", type=int, help="Limit number of trailing events.")
    p_view.add_argument("--namespace", help="Optional alias namespace filter.")
    p_view.add_argument("--json", action="store_true", help="Print JSON view.")

    p_push = sub.add_parser(
        "push-session", help="Pack and upload one T3 or JSONL session."
    )
    _add_client_flags(p_push)
    p_push.add_argument("target", help="JSONL transcript path or T3 thread ID.")
    p_push.add_argument(
        "--t3-db",
        default=None,
        help="Path to T3 statev2.sqlite (defaults to T3CODE_BASE_DIR/statev2.sqlite).",
    )
    p_push.add_argument("--id", help="Existing artifact ID to overwrite.")
    p_push.add_argument(
        "--alias", action="append", help="Extra NAMESPACE:EXTERNAL_ID alias."
    )
    p_push.add_argument("--json", action="store_true", help="Print JSON metadata.")

    p_sync = sub.add_parser(
        "sync", help="Incrementally upload local T3 and CLI transcripts."
    )
    _add_client_flags(p_sync)
    p_sync.add_argument(
        "--t3-db",
        default=None,
        help="Path to T3 statev2.sqlite (defaults to T3CODE_BASE_DIR/statev2.sqlite).",
    )
    p_sync.add_argument(
        "--transcript-root", action="append", help="CLI JSONL transcript root."
    )
    p_sync.add_argument(
        "--chat-data-dir", help="Optional chat data dir for chat thread aliases."
    )
    p_sync.add_argument(
        "--ledger", default=str(DEFAULT_SYNC_LEDGER), help="Local sync ledger path."
    )
    p_sync.add_argument("--json", action="store_true", help="Print JSON summary.")

    p_serve = sub.add_parser(
        "serve", help="Run the central artifact and transcript store server."
    )
    p_serve.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)."
    )
    p_serve.add_argument(
        "--port", type=int, default=17898, help="Bind port (default 17898)."
    )
    p_serve.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_serve.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_serve.add_argument(
        "--cold-dir", help="Cold archive directory (e.g. /cloud/store)."
    )
    p_serve.add_argument("--cache-max-bytes", type=int, default=DEFAULT_CACHE_MAX_BYTES)
    p_serve.add_argument(
        "--max-upload-bytes", type=int, default=DEFAULT_MAX_UPLOAD_BYTES
    )
    p_serve.add_argument(
        "--rotate-interval", type=float, default=DEFAULT_ROTATE_INTERVAL_SECONDS
    )

    p_rot = sub.add_parser(
        "rotate", help="Sync hot cache to cold archive and evict LRU entries."
    )
    p_rot.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_rot.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_rot.add_argument("--cold-dir", required=True)
    p_rot.add_argument("--cache-max-bytes", type=int, default=DEFAULT_CACHE_MAX_BYTES)
    p_rot.add_argument("--json", action="store_true")

    p_tok = sub.add_parser(
        "token", help="Manage per-machine and per-sandbox bearer tokens."
    )
    tok_sub = p_tok.add_subparsers(dest="token_cmd", required=True)

    p_ensure = tok_sub.add_parser(
        "ensure", help="Idempotently provision a bearer token file."
    )
    p_ensure.add_argument("principal", help="Machine or sandbox principal name.")
    p_ensure.add_argument("--role", default="sandbox", choices=("trusted", "sandbox"))
    p_ensure.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_ensure.add_argument("--out", required=True, help="Output file path (mode 0600).")
    p_ensure.add_argument(
        "--rotate", action="store_true", help="Force minting a new token."
    )

    p_rev = tok_sub.add_parser("revoke", help="Revoke active tokens for a principal.")
    p_rev.add_argument("principal", help="Principal name to revoke.")
    p_rev.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_rev.add_argument("--json", action="store_true")

    p_list = tok_sub.add_parser("list", help="List token metadata without secrets.")
    p_list.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_list.add_argument("--all", action="store_true", help="Include revoked tokens.")
    p_list.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handlers = {
        "put": _cmd_put,
        "get": _cmd_get,
        "meta": _cmd_meta,
        "resolve": _cmd_resolve,
        "view": _cmd_view,
        "push-session": _cmd_push_session,
        "sync": _cmd_sync,
        "serve": _cmd_serve,
        "rotate": _cmd_rotate,
        "token": _cmd_token,
    }
    try:
        return handlers[args.cmd](args)
    except StoreError as exc:
        print(f"agentkit store: {exc}", file=sys.stderr)
        return 1
