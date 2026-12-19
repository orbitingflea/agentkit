"""Git push argument parsing, option-value skipping, and remote host classification."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

from agentkit.review import InputError
from agentkit.review._git import parse_repo_slug

_GLOBAL_OPTS_WITH_VALUE: frozenset[str] = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--exec-path",
        "--config-env",
        "--super-prefix",
        "--list-cmds",
        "--attr-source",
    }
)
_GLOBAL_VALUE_PREFIXES: tuple[str, ...] = (
    "--git-dir=",
    "--work-tree=",
    "--namespace=",
    "--exec-path=",
    "--config-env=",
    "--super-prefix=",
    "--list-cmds=",
    "--attr-source=",
    "-C",
    "-c",
)
# Value-taking `git push` long options as (full_name, shortest_unambiguous_prefix).
_PUSH_VALUE_LONG_OPTS: tuple[tuple[str, str], ...] = (
    ("--push-option", "--push"),
    ("--repo", "--rep"),
    ("--receive-pack", "--rece"),
    ("--exec", "--e"),
    ("--recurse-submodules", "--recu"),
)
_HTTP_REMOTE_RE = re.compile(
    r"^https?://(?:[^/@]+@)?([^/:]+)(?::\d+)?/(.+?)/?$", re.IGNORECASE
)
_SSH_URL_REMOTE_RE = re.compile(
    r"^ssh://(?:[^/@]+@)?([^/:]+)(?::\d+)?/(.+?)/?$", re.IGNORECASE
)
_SCP_REMOTE_RE = re.compile(r"^(?:[^/@:]+@)?([^/:]+):(.+?)/?$")


@dataclass(frozen=True, slots=True)
class ParsedPushCommand:
    """Split git global options and push arguments."""

    global_opts: tuple[str, ...]
    push_args: tuple[str, ...]
    is_help: bool
    is_dry_run: bool


def _matches_long_opt(tok: str, full: str, min_prefix: str) -> bool:
    return tok.startswith(min_prefix) and full.startswith(tok)


def _is_push_value_long_opt(tok: str) -> bool:
    return "=" not in tok and any(
        _matches_long_opt(tok, full, prefix) for full, prefix in _PUSH_VALUE_LONG_OPTS
    )


def _scan_short_cluster(tok: str) -> tuple[bool, bool, bool]:
    """Return (has_help, has_dry_run, consumes_next_arg) for a short-option token."""
    has_help = False
    has_dry_run = False
    for idx, ch in enumerate(tok[1:], start=1):
        if ch == "o":
            return has_help, has_dry_run, idx == len(tok) - 1
        if ch == "h":
            has_help = True
        elif ch == "n":
            has_dry_run = True
    return has_help, has_dry_run, False


def _strip_short_dry_run(tok: str) -> tuple[str | None, bool]:
    """Strip -n flags before any -o value in a short cluster; return (kept_tok, consumes_next)."""
    kept: list[str] = []
    for idx, ch in enumerate(tok[1:], start=1):
        if ch == "o":
            kept.append(tok[idx:])
            return "-" + "".join(kept), idx == len(tok) - 1
        if ch != "n":
            kept.append(ch)
    return ("-" + "".join(kept)) if kept else None, False


def parse_git_push_args(git_args: Sequence[str]) -> ParsedPushCommand:
    """Split git global options from `push` arguments without misreading option values."""
    args = list(git_args)
    i = 0
    n = len(args)
    global_opts: list[str] = []
    subcmd: str | None = None
    global_help = False
    while i < n:
        tok = args[i]
        if tok in _GLOBAL_OPTS_WITH_VALUE:
            global_opts.append(tok)
            i += 1
            if i < n:
                global_opts.append(args[i])
                i += 1
            continue
        if tok.startswith(_GLOBAL_VALUE_PREFIXES) and tok not in ("-C", "-c"):
            global_opts.append(tok)
            i += 1
            continue
        if tok == "--":
            i += 1
            if i < n:
                subcmd = args[i]
                i += 1
            break
        if tok.startswith("-"):
            if tok in ("-h", "--help", "-v", "--version"):
                global_help = True
            global_opts.append(tok)
            i += 1
            continue
        subcmd = tok
        i += 1
        break

    if subcmd != "push":
        raise InputError(f"git-push-gate expects a 'push' subcommand, got {subcmd!r}")

    push_args = args[i:]
    is_help = global_help
    is_dry_run = False
    j = 0
    m = len(push_args)
    while j < m:
        tok = push_args[j]
        if tok == "--":
            break
        if _is_push_value_long_opt(tok):
            j += 2
            continue
        if tok.startswith("--"):
            if _matches_long_opt(tok, "--help", "--h"):
                is_help = True
            elif _matches_long_opt(tok, "--dry-run", "--dr"):
                is_dry_run = True
            elif _matches_long_opt(tok, "--no-dry-run", "--no-dr"):
                is_dry_run = False
            j += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            h, d, takes_val = _scan_short_cluster(tok)
            if h:
                is_help = True
            if d:
                is_dry_run = True
            j += 2 if takes_val else 1
            continue
        j += 1
    return ParsedPushCommand(
        global_opts=tuple(global_opts),
        push_args=tuple(push_args),
        is_help=is_help,
        is_dry_run=is_dry_run,
    )


def prepare_push_args(
    push_args: Sequence[str], *, force_dry_run: bool
) -> tuple[list[str], bool]:
    """Strip verify/dry-run flags outside option values and append --verify before --."""
    out: list[str] = ["--dry-run"] if force_dry_run else []
    user_no_verify = False
    i = 0
    n = len(push_args)
    inserted_verify = False
    while i < n:
        tok = push_args[i]
        if tok == "--":
            out.append("--verify")
            inserted_verify = True
            out.extend(push_args[i:])
            break
        if _is_push_value_long_opt(tok):
            out.append(tok)
            if i + 1 < n:
                out.append(push_args[i + 1])
            i += 2
            continue
        if tok.startswith("--"):
            if _matches_long_opt(tok, "--no-verify", "--no-veri"):
                user_no_verify = True
                i += 1
                continue
            if _matches_long_opt(tok, "--verify", "--veri"):
                user_no_verify = False
                i += 1
                continue
            if force_dry_run and (
                _matches_long_opt(tok, "--dry-run", "--dr")
                or _matches_long_opt(tok, "--no-dry-run", "--no-dr")
            ):
                i += 1
                continue
            out.append(tok)
            i += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            if force_dry_run:
                kept, takes_val = _strip_short_dry_run(tok)
                if kept is not None:
                    out.append(kept)
                if takes_val and i + 1 < n:
                    out.append(push_args[i + 1])
                i += 2 if takes_val else 1
            else:
                _, _, takes_val = _scan_short_cluster(tok)
                out.append(tok)
                if takes_val and i + 1 < n:
                    out.append(push_args[i + 1])
                i += 2 if takes_val else 1
            continue
        out.append(tok)
        i += 1
    if not inserted_verify:
        out.append("--verify")
    return out, user_no_verify


def _resolve_ssh_hostname(host_alias: str) -> str | None:
    if not shutil.which("ssh") or not host_alias or host_alias.startswith("-"):
        return None
    try:
        proc = subprocess.run(
            ["ssh", "-G", "--", host_alias],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        key, _, val = line.strip().partition(" ")
        if key.lower() == "hostname" and val:
            return val.strip().lower()
    return None


def _slug_from_remote_path(raw_path: str) -> str | None:
    clean = raw_path.strip("/").removesuffix(".git")
    parts = [p for p in clean.split("/") if p]
    if len(parts) != 2:
        return None
    try:
        return parse_repo_slug(f"{parts[0]}/{parts[1]}")
    except ValueError:
        return None


def classify_git_remote(
    remote_url: str,
    *,
    gated_hosts: Sequence[str],
    gate_all_remotes: bool = False,
) -> tuple[bool, str | None]:
    """Return (is_gated, repo_slug) for a git remote URL."""
    url = remote_url.strip()
    gated_set = {h.lower() for h in gated_hosts}
    if not url:
        return gate_all_remotes, None
    if url.startswith(("file://", "/", "./", "../")):
        return gate_all_remotes, None

    host: str | None = None
    path_part = ""
    is_ssh = False
    if (m := _HTTP_REMOTE_RE.match(url)) is not None:
        host = m.group(1).lower()
        path_part = m.group(2)
    elif (m := _SSH_URL_REMOTE_RE.match(url)) is not None or (
        "://" not in url and (m := _SCP_REMOTE_RE.match(url)) is not None
    ):
        host = m.group(1).lower()
        path_part = m.group(2)
        is_ssh = True

    if host is None:
        return gate_all_remotes, None
    slug = _slug_from_remote_path(path_part)
    if host in gated_set:
        return True, slug
    if is_ssh:
        resolved = _resolve_ssh_hostname(host)
        if resolved is not None and resolved in gated_set:
            return True, slug
    return gate_all_remotes, slug if gate_all_remotes else None
