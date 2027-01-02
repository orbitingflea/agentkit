"""Git push privacy gate inspecting exact pushed commit ranges and full commit messages."""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TextIO

from agentkit.review import AgentKitReviewError, InputError, RunnerFn
from agentkit.review._config import (
    DEFAULT_HOST_CONFIG,
    PRIVACY_PASS_CHOICE,
    HostConfig,
    _expand_abs_path,
    load_host_config,
)
from agentkit.review._egress import unix_socket
from agentkit.review._egress.git_push_args import (
    _GLOBAL_OPTS_WITH_VALUE,
    ParsedPushCommand,
    classify_git_remote,
    parse_git_push_args,
    prepare_push_args,
)
from agentkit.review._egress.git_push_checks import (
    PUSH_REBUTTAL_ENV,
    BranchCheck,
    branch_checks,
    run_push_gate_checks,
)
from agentkit.review._egress.git_push_commits import (
    PushRefUpdate,
    prepare_ref_update,
    read_published_commits,
)
from agentkit.review._git import clean_env, discover_repo, git_program
from agentkit.review._workflow.privacy import CHECK_ERRORS, execute_privacy_check
from agentkit.review._workspace import PUSH_GATE_STAGE_PREFIX, open_stage
from agentkit.review._workspace.inputs import repo_roots
from agentkit.review._workspace.stage import _ancestor_dir_ids

_ZERO_SHA_RE = re.compile(r"^0+$")
_MAX_HOOK_PAYLOAD_BYTES = 16 * 1024 * 1024
_SELF_TEST_SECONDS = 30.0
_HOOK_HELPER_PY = (
    "import os, socket, subprocess, sys\n"
    "sys.path.insert(0, os.path.dirname(sys.argv[0]))\n"
    "from unix_socket import connect_unix\n"
    "body = sys.stdin.buffer.read()\n"
    "s = connect_unix(os.path.normpath(sys.argv[1]))\n"
    "hdr = f'{sys.argv[2]}\\t{sys.argv[3]}\\n'.encode('utf-8', 'surrogateescape')\n"
    "s.sendall(hdr + body)\n"
    "s.shutdown(socket.SHUT_WR)\n"
    "resp = s.recv(16)\n"
    "s.close()\n"
    "if resp != b'OK':\n"
    "    sys.exit(1)\n"
    "if len(sys.argv) > 4:\n"
    "    env = os.environ.copy()\n"
    "    gp = env.get('GIT_CONFIG_PARAMETERS', '')\n"
    "    hp = os.path.dirname(sys.argv[0]) + '/hooks'\n"
    "    tok = \"'core.hooksPath'='\" + hp.replace(\"'\", \"'\\\\''\") + \"'\"\n"
    "    if gp == tok:\n"
    "        env.pop('GIT_CONFIG_PARAMETERS', None)\n"
    "    elif gp.endswith(' ' + tok):\n"
    "        env['GIT_CONFIG_PARAMETERS'] = gp[: -(len(tok) + 1)]\n"
    "    cmd = [sys.argv[4], sys.argv[2], sys.argv[3]]\n"
    "    if sys.platform == 'win32':\n"
    "        env.pop('MSYS_NO_PATHCONV', None)\n"
    "        dirs = [d for d in os.get_exec_path() if os.path.isabs(d)]\n"
    "        shells = [p for d in dirs if os.path.isfile(p := os.path.join(d, 'sh.exe'))]\n"
    "        cmd = [*shells[:1], '-c', 'exec \"$0\" \"$@\"', *cmd]\n"
    "    try:\n"
    "        res = subprocess.run(cmd, input=body, env=env, check=False)\n"
    "    except OSError as exc:\n"
    "        print(f'error: failed to run pre-push hook {sys.argv[4]}: {exc}', file=sys.stderr)\n"
    "        sys.exit(1)\n"
    "    sys.exit(res.returncode)\n"
)


def _sh_path(path: Path) -> str:
    """Quote ``path`` for sh, with the forward slashes that it needs on Windows."""
    return shlex.quote(path.as_posix())


def _split_git_lines(data: bytes) -> list[bytes]:
    """Split Git newline-delimited output without breaking on Unix carriage returns."""
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    if sys.platform == "win32":
        return [line[:-1] if line.endswith(b"\r") else line for line in lines]
    return lines


def _locate_repo_dirs(
    real_git: str, global_opts: Sequence[str], cwd: Path | None
) -> tuple[Path, Path, tuple[Path, ...]]:
    gdir = subprocess.run(
        [
            real_git,
            *global_opts,
            "rev-parse",
            "--path-format=absolute",
            "--git-dir",
            "--git-common-dir",
        ],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        check=False,
    )
    lines = [os.fsdecode(line) for line in _split_git_lines(gdir.stdout) if line]
    if gdir.returncode == 0 and len(lines) >= 2:
        raw_git, raw_common = Path(lines[0]), Path(lines[1])
        return (
            Path(os.path.realpath(raw_git)),
            Path(os.path.realpath(raw_common)),
            (raw_git, raw_common),
        )
    detail = gdir.stderr.decode("utf-8", "replace").strip() or "not a git repository"
    raise InputError(f"cannot locate git repository: {detail}")


def _locate_work_tree(
    real_git: str, global_opts: Sequence[str], cwd: Path | None
) -> Path | None:
    proc = subprocess.run(
        [
            real_git,
            *global_opts,
            "rev-parse",
            "--path-format=absolute",
            "--show-toplevel",
        ],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0 and (lines := _split_git_lines(proc.stdout)) and lines[0]:
        return Path(os.fsdecode(lines[0]))
    return None


def _global_opt_paths(
    global_opts: Sequence[str], cwd: Path | None
) -> tuple[list[Path], Path]:
    """Return raw path arguments from cwd/global options and the final effective cwd."""
    base = (
        cwd
        if cwd is not None and cwd.is_absolute()
        else (Path.cwd() if cwd is None else Path.cwd() / cwd)
    )
    cur = base
    paths: list[Path] = [base]
    deferred: list[str] = []
    i = 0
    n = len(global_opts)
    while i < n:
        tok = global_opts[i]
        if tok == "-C" and i + 1 < n:
            val = global_opts[i + 1]
            if val:
                cur = cur / val
                paths.append(cur)
            i += 2
            continue
        if tok.startswith("-C") and len(tok) > 2:
            val = tok[2:]
            if val:
                cur = cur / val
                paths.append(cur)
            i += 1
            continue
        if tok in ("--git-dir", "--work-tree") and i + 1 < n:
            val = global_opts[i + 1]
            if val:
                deferred.append(val)
            i += 2
            continue
        if tok in _GLOBAL_OPTS_WITH_VALUE:
            i += 2
            continue
        if tok.startswith(("--git-dir=", "--work-tree=")):
            val = tok.partition("=")[2]
            if val:
                deferred.append(val)
            i += 1
            continue
        i += 1
    for env_key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        if val := os.environ.get(env_key):
            deferred.append(val)
    for val in deferred:
        paths.append(cur / val)
    return paths, cur


def _local_remote_path(remote_url: str) -> Path | None:
    """Return the local filesystem path for a local Git remote URL, or None."""
    if not remote_url:
        return None
    if remote_url.startswith("file://"):
        rest = remote_url[7:]
        if rest.startswith("/"):
            raw_path = rest
        else:
            host, sep, tail = rest.partition("/")
            if not sep:
                return None
            if sys.platform == "win32" and host and host.lower() != "localhost":
                raw_path = f"//{host}/{tail}"
            else:
                raw_path = f"/{tail}"
        if sys.platform == "win32":
            decoded = urllib.parse.unquote(raw_path)
            if (
                len(decoded) >= 3
                and decoded[0] == "/"
                and decoded[1].isalpha()
                and decoded[2] == ":"
            ):
                decoded = decoded[1:]
        else:
            decoded = os.fsdecode(
                urllib.parse.unquote_to_bytes(
                    raw_path.encode("utf-8", "surrogateescape")
                )
            )
        return Path(decoded)
    if os.path.splitdrive(remote_url)[0]:
        return Path(remote_url)
    colon = remote_url.find(":")
    if colon != -1:
        slash = remote_url.find("/")
        if sys.platform == "win32":
            bslash = remote_url.find("\\")
            if bslash != -1 and (slash == -1 or bslash < slash):
                slash = bslash
        if slash == -1 or colon < slash:
            return None
    path = Path(remote_url)
    if remote_url.startswith("~"):
        with contextlib.suppress(RuntimeError):
            path = path.expanduser()
    return path


def _push_remote_urls(
    real_git: str,
    global_opts: Sequence[str],
    cwd: Path | None,
    remote_name: str,
    remote_url: str,
) -> list[str]:
    """Return remote_url plus configured push URLs for remote_name if it is a named remote."""
    urls: list[str] = [remote_url]
    if remote_name:
        proc = subprocess.run(
            [
                real_git,
                *global_opts,
                "remote",
                "get-url",
                "--push",
                "--all",
                "--",
                remote_name,
            ],
            cwd=None if cwd is None else str(cwd),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            for raw_line in _split_git_lines(proc.stdout):
                line = os.fsdecode(raw_line)
                if line and line not in urls:
                    urls.append(line)
    return urls


_GIT_C_ESCAPES: dict[int, int] = {
    ord("a"): 0x07,
    ord("b"): 0x08,
    ord("t"): 0x09,
    ord("n"): 0x0A,
    ord("v"): 0x0B,
    ord("f"): 0x0C,
    ord("r"): 0x0D,
    ord('"'): 0x22,
    ord("\\"): 0x5C,
}


def _unquote_git_bytes(raw: bytes) -> bytes:
    """Decode Git C-style quoted path bytes (including octal escapes)."""
    if len(raw) < 2 or raw[0] != 0x22 or raw[-1] != 0x22:
        return raw
    body = raw[1:-1]
    out = bytearray()
    i = 0
    n = len(body)
    while i < n:
        b = body[i]
        if b != 0x5C or i + 1 >= n:
            out.append(b)
            i += 1
            continue
        nxt = body[i + 1]
        if nxt in _GIT_C_ESCAPES:
            out.append(_GIT_C_ESCAPES[nxt])
            i += 2
        elif 0x30 <= nxt <= 0x37:
            end = min(i + 4, n)
            j = i + 1
            val = 0
            while j < end and 0x30 <= body[j] <= 0x37:
                val = (val << 3) | (body[j] - 0x30)
                j += 1
            out.append(val & 0xFF)
            i = j
        else:
            out.append(nxt)
            i += 2
    return bytes(out)


def _dir_and_symlinks(directory: Path) -> list[Path]:
    """Return directory plus any direct symlink children so their targets stay protected."""
    out = [directory]
    with contextlib.suppress(OSError), os.scandir(directory) as it:
        for entry in it:
            with contextlib.suppress(OSError):
                if entry.is_symlink():
                    out.append(Path(entry.path))
    return out


def _object_dir_paths(obj_dir: Path) -> list[Path]:
    """Return an object directory and symlinked entries in its root, pack, and info dirs."""
    return [
        *_dir_and_symlinks(obj_dir),
        *_dir_and_symlinks(obj_dir / "pack"),
        *_dir_and_symlinks(obj_dir / "info"),
    ]


def _repo_protected_paths(
    real_git: str,
    git_dir: Path,
    common_dir: Path,
    *,
    cwd: Path | None,
    effective_cwd: Path | None = None,
    preserve_source_env: bool = False,
) -> list[Path]:
    """Return metadata, object storage, alternates, and worktrees for one Git repository."""
    obj_dirs: list[Path] = [common_dir / "objects"]
    extra_env: dict[str, str] = {}
    if preserve_source_env:
        if raw_common := os.environ.get("GIT_COMMON_DIR"):
            extra_env["GIT_COMMON_DIR"] = raw_common
        if raw_obj := os.environ.get("GIT_OBJECT_DIRECTORY"):
            obj_dir = (
                effective_cwd / raw_obj if effective_cwd is not None else Path(raw_obj)
            )
            obj_dirs.append(obj_dir)
            extra_env["GIT_OBJECT_DIRECTORY"] = str(obj_dir)
        if raw_alts := os.environ.get("GIT_ALTERNATE_OBJECT_DIRECTORIES"):
            extra_env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = raw_alts

    paths: list[Path] = [
        *_dir_and_symlinks(git_dir),
        *_dir_and_symlinks(common_dir),
        *_dir_and_symlinks(common_dir / "refs"),
    ]
    for obj_dir in obj_dirs:
        paths.extend(_object_dir_paths(obj_dir))

    env = clean_env(extra_env or None, preserve_user_config=True)
    run_cwd = None if cwd is None else str(cwd)
    base_cmd = [real_git]
    if effective_cwd is not None:
        base_cmd.extend(("-C", str(effective_cwd)))
    base_cmd.extend(
        (
            "--git-dir",
            str(git_dir),
            "-c",
            "safe.bareRepository=all",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
        )
    )
    alt_envs: list[dict[str, str]] = []
    if bool(extra_env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")) or (
        (obj_dirs[-1] / "info" / "alternates").is_file()
    ):
        alt_envs.append(env)
    if (
        "GIT_OBJECT_DIRECTORY" in extra_env
        and (common_dir / "objects" / "info" / "alternates").is_file()
    ):
        common_extra = (
            {"GIT_COMMON_DIR": extra_env["GIT_COMMON_DIR"]}
            if "GIT_COMMON_DIR" in extra_env
            else None
        )
        alt_envs.append(clean_env(common_extra, preserve_user_config=True))
    for alt_env in alt_envs:
        count = subprocess.run(
            [*base_cmd, "-c", "core.quotePath=false", "count-objects", "-v"],
            cwd=run_cwd,
            capture_output=True,
            env=alt_env,
            check=False,
        )
        if count.returncode == 0:
            for raw_line in _split_git_lines(count.stdout):
                if not raw_line.startswith(b"alternate: "):
                    continue
                raw = os.fsdecode(
                    _unquote_git_bytes(raw_line.removeprefix(b"alternate: "))
                )
                if raw:
                    paths.extend(_object_dir_paths(Path(raw)))
    wt_list = subprocess.run(
        [*base_cmd, "worktree", "list", "--porcelain", "-z"],
        cwd=run_cwd,
        capture_output=True,
        env=env,
        check=False,
    )
    if wt_list.returncode == 0:
        for entry in wt_list.stdout.split(b"\0"):
            if entry.startswith(b"worktree "):
                wt_raw = os.fsdecode(entry.removeprefix(b"worktree "))
                if wt_raw:
                    paths.append(Path(wt_raw))
    top = subprocess.run(
        [*base_cmd, "rev-parse", "--path-format=absolute", "--show-toplevel"],
        cwd=run_cwd,
        capture_output=True,
        env=env,
        check=False,
    )
    if (
        top.returncode == 0
        and (top_lines := _split_git_lines(top.stdout))
        and top_lines[0]
    ):
        paths.append(Path(os.fsdecode(top_lines[0])))
    return paths


def _destination_repo_paths(
    real_git: str, probe: Path, *, cwd: Path | None
) -> list[Path]:
    """Return metadata, object storage, and worktrees of a local destination."""
    args = (
        [real_git, "--git-dir", str(probe)]
        if probe.is_file()
        else [real_git, "-C", str(probe)]
    )
    proc = subprocess.run(
        [
            *args,
            "-c",
            "safe.bareRepository=all",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "rev-parse",
            "--path-format=absolute",
            "--git-dir",
            "--git-common-dir",
        ],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        env=clean_env(preserve_user_config=True),
        check=False,
    )
    if proc.returncode != 0:
        return []
    lines = [Path(os.fsdecode(line)) for line in _split_git_lines(proc.stdout) if line]
    if len(lines) < 2:
        return lines
    return _repo_protected_paths(real_git, lines[0], lines[1], cwd=cwd)


def _local_destination_paths(
    real_git: str,
    urls: Sequence[str],
    base_dirs: Sequence[Path],
    *,
    cwd: Path | None,
) -> list[Path]:
    """Resolve existing local Git destination paths and their repo roots for stage protection."""
    protected: list[Path] = []
    seen_candidates: set[Path] = set()
    for url in urls:
        local = _local_remote_path(url)
        if local is None:
            continue
        candidates = (
            [local] if local.is_absolute() else [base / local for base in base_dirs]
        )
        for cand in candidates:
            probes = [cand]
            if cand.name not in ("", ".", ".."):
                probes.append(cand.with_name(f"{cand.name}.git"))
            for probe in probes:
                if probe in seen_candidates:
                    continue
                seen_candidates.add(probe)
                if not os.path.lexists(probe):
                    continue
                protected.append(probe)
                protected.extend(_destination_repo_paths(real_git, probe, cwd=cwd))
    return protected


def _find_original_pre_push_hook(
    real_git: str, global_opts: Sequence[str], cwd: Path | None
) -> Path | None:
    proc = subprocess.run(
        [
            real_git,
            *global_opts,
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            "hooks/pre-push",
        ],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    raw = proc.stdout.decode("utf-8", "replace").strip()
    if not raw:
        return None
    cand = Path(raw)
    return cand if cand.is_file() and os.access(cand, os.X_OK) else None


def _read_bounded(conn: socket.socket, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        data = conn.recv(65536)
        if not data:
            break
        total += len(data)
        if total > limit:
            raise InputError(f"pre-push hook payload exceeds {limit} bytes")
        chunks.append(data)
    return b"".join(chunks)


def _serve_hook_socket(
    sock: socket.socket,
    on_invocation: Callable[[str, str, bytes], bool],
    err_out: TextIO,
) -> None:
    while True:
        try:
            conn = unix_socket.accept_unix(sock)
        except OSError:
            break
        with conn:
            allow = False
            try:
                raw = _read_bounded(conn, _MAX_HOOK_PAYLOAD_BYTES)
                header, sep, body = raw.partition(b"\n")
                if sep:
                    hdr_str = header.decode("utf-8", "surrogateescape")
                    remote_name, tab, remote_url = hdr_str.partition("\t")
                    if tab:
                        allow = on_invocation(remote_name, remote_url, body)
            except CHECK_ERRORS as exc:
                print(f"error: git push blocked: {exc}", file=err_out)
            with contextlib.suppress(OSError):
                conn.sendall(b"OK" if allow else b"BLOCK")


def _check_invocation(
    *,
    remote_name: str = "",
    remote_url: str,
    stdin_bytes: bytes,
    host: HostConfig,
    host_config: Path | None,
    real_git: str,
    parsed: ParsedPushCommand,
    cwd: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
    err_out: TextIO,
    rebuttal: str,
) -> tuple[bool, bool]:
    """Validate one pre-push hook call against host privacy policy."""
    updates: list[PushRefUpdate] = []
    for raw_line in stdin_bytes.decode("utf-8", "replace").splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split()
        if len(parts) != 4:
            print(
                f"error: git push blocked: unexpected pre-push hook line: {raw_line!r}",
                file=err_out,
            )
            return False, False
        updates.append(PushRefUpdate(parts[0], parts[1], parts[2], parts[3]))

    is_gated, repo_slug = classify_git_remote(
        remote_url,
        gated_hosts=host.privacy_check.git_gated_hosts,
        gate_all_remotes=host.privacy_check.gate_all_git_remotes,
    )
    active_updates = [
        u
        for u in updates
        if not _ZERO_SHA_RE.fullmatch(u.local_sha) and u.local_sha != u.remote_sha
    ]
    if is_gated and active_updates:
        repo_path, common_dir, raw_repo_dirs = _locate_repo_dirs(
            real_git, parsed.global_opts, cwd
        )
        work_tree = _locate_work_tree(real_git, parsed.global_opts, cwd)
        opt_paths, effective_cwd = _global_opt_paths(parsed.global_opts, cwd)
        dest_base_dirs = list(
            dict.fromkeys(
                p for p in (work_tree, effective_cwd, repo_path) if p is not None
            )
        )
        remote_urls = _push_remote_urls(
            real_git, parsed.global_opts, cwd, remote_name, remote_url
        )
        active_checks = [
            check for check in host.push_gate.checks if not check.should_skip(repo_slug)
        ]
        checks: list[BranchCheck] = []
        source_repo = discover_repo(repo_path)
        protected_paths = [
            *host.stage_protected_paths(),
            *repo_roots(source_repo),
            *raw_repo_dirs,
            *_repo_protected_paths(
                real_git,
                repo_path,
                common_dir,
                cwd=cwd,
                effective_cwd=effective_cwd,
                preserve_source_env=True,
            ),
            *opt_paths,
            *_local_destination_paths(real_git, remote_urls, dest_base_dirs, cwd=cwd),
        ]
        if work_tree is not None:
            protected_paths.append(work_tree)
        host.limits.staging_dir.mkdir(parents=True, exist_ok=True)
        with open_stage(
            host.limits.staging_dir,
            prefix=PUSH_GATE_STAGE_PREFIX,
            protected_dirs=_ancestor_dir_ids(protected_paths),
        ) as scratch_root:
            published = read_published_commits(
                repo_path,
                remote_url=remote_url,
                real_git=real_git,
                global_opts=parsed.global_opts,
                cwd=cwd,
                scratch_root=scratch_root,
            )
            for idx, upd in enumerate(active_updates):
                try:
                    privacy_target, branch = prepare_ref_update(
                        repo_path,
                        upd,
                        published,
                        ref_dir=scratch_root / f"ref-{idx}",
                        check_branch=bool(active_checks),
                    )
                    if branch is not None:
                        checks.extend(
                            branch_checks(upd.remote_ref, branch, active_checks)
                        )
                    result = execute_privacy_check(
                        privacy_target,
                        host_config=host_config,
                        attachments={},
                        runner_override=runner_override,
                        repo_slug=repo_slug,
                    )
                except CHECK_ERRORS as exc:
                    print(
                        f"error: git push blocked for {upd.remote_ref} "
                        f"(checker failed): {type(exc).__name__}: {exc}",
                        file=err_out,
                    )
                    return False, False

                if result.status != "ok" or result.choice is None:
                    detail = result.reason or result.status
                    print(
                        f"error: git push blocked by privacy gate for {upd.remote_ref} "
                        f"(checker {result.status}): {detail}",
                        file=err_out,
                    )
                    return False, False

                if result.choice != PRIVACY_PASS_CHOICE:
                    print(
                        f"error: git push blocked by privacy gate for {upd.remote_ref}: "
                        f"{result.reason}",
                        file=err_out,
                    )
                    if result.recheck_hint:
                        print(result.recheck_hint, file=err_out)
                    return False, False

            return run_push_gate_checks(
                checks=checks,
                host=host,
                host_config=host_config,
                runner_override=runner_override,
                err_out=err_out,
                rebuttal=rebuttal,
            )
    return True, False


def run_git_push_gate(
    git_args: Sequence[str],
    *,
    host_config: Path | None = None,
    real_git: str = "git",
    cwd: Path | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    stderr: TextIO | None = None,
    execute: bool = False,
) -> int:
    """Validate (and with execute=True run) an outbound git push against host privacy policy."""
    err_out = sys.stderr if stderr is None else stderr
    try:
        parsed = parse_git_push_args(git_args)
        if real_git == "git":
            real_git = git_program()
    except InputError as exc:
        print(f"error: {exc}", file=err_out)
        return 2
    if parsed.is_help or parsed.is_dry_run:
        if not execute:
            return 0
        try:
            proc = subprocess.run(
                [real_git, *git_args],
                cwd=None if cwd is None else str(cwd),
                check=False,
            )
        except OSError as exc:
            print(f"error: failed to run git: {exc}", file=err_out)
            return 1
        return proc.returncode

    try:
        host_path = (
            host_config
            if host_config is not None
            else _expand_abs_path(DEFAULT_HOST_CONFIG, "host config")
        )
        host = load_host_config(host_path)
    except AgentKitReviewError as exc:
        print(f"error: git push blocked (config error): {exc}", file=err_out)
        return 2

    push_args, user_no_verify = prepare_push_args(
        parsed.push_args, force_dry_run=not execute
    )
    orig_hook = (
        _find_original_pre_push_hook(real_git, parsed.global_opts, cwd)
        if execute and not user_no_verify
        else None
    )

    with contextlib.ExitStack() as stack:
        td = stack.enter_context(tempfile.TemporaryDirectory(prefix="ar-pg-"))
        root = Path(td)
        hooks_dir = root / "hooks"
        hooks_dir.mkdir(mode=0o700)
        helper_path = root / "helper.py"
        helper_path.write_text(_HOOK_HELPER_PY, encoding="utf-8")
        shutil.copyfile(unix_socket.__file__, root / "unix_socket.py")

        sock_path = root / "g.sock"
        if sys.platform != "win32" and len(str(sock_path).encode("utf-8")) > 95:
            sock_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="ar-pgs-", dir="/tmp")
            )
            sock_path = Path(sock_dir) / "g.sock"

        head = [_sh_path(p) for p in (Path(sys.executable), helper_path, sock_path)]
        chain_arg = "" if orig_hook is None else f" {_sh_path(orig_hook)}"
        hook_path = hooks_dir / "pre-push"
        # Git for Windows' sh rewrites arguments that look like POSIX paths.
        prefix = "MSYS_NO_PATHCONV=1 " if sys.platform == "win32" else ""
        hook_script = (
            "#!/bin/sh\n"
            'if [ "${1:-}" = "--self-test" ]; then exit 0; fi\n'
            f'{prefix}exec {" ".join(head)} "${{1:-}}" "${{2:-}}"{chain_arg}\n'
        )
        hook_path.write_text(hook_script, encoding="utf-8", newline="\n")
        os.chmod(hook_path, 0o755)

        gated_git = [
            real_git,
            *parsed.global_opts,
            "-c",
            f"core.hooksPath={hooks_dir.as_posix()}",
        ]
        self_test_cmd = [str(hook_path), "--self-test"]
        if sys.platform == "win32":
            # Only Git can start a hook script on Windows.
            self_test_cmd = [*gated_git, "hook", "run", "pre-push", "--", "--self-test"]
        try:
            self_test = subprocess.run(
                self_test_cmd,
                cwd=cwd,
                capture_output=True,
                timeout=_SELF_TEST_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(
                f"error: git push blocked: pre-push hook is not executable: {exc}",
                file=err_out,
            )
            return 1
        if self_test.returncode != 0:
            print(
                "error: git push blocked: pre-push hook self-test failed",
                file=err_out,
            )
            return 1

        try:
            srv = unix_socket.bind_unix(str(sock_path))
            stack.callback(srv.close)
            srv.listen(4)
        except OSError as exc:
            print(
                f"error: git push blocked: cannot listen for the pre-push hook: {exc}",
                file=err_out,
            )
            return 1

        hook_calls = 0
        blocked_by_gate = False
        rebuttal = " ".join(os.environ.get(PUSH_REBUTTAL_ENV, "").split())

        def _on_invocation(
            remote_name: str, remote_url: str, stdin_bytes: bytes
        ) -> bool:
            nonlocal hook_calls, blocked_by_gate, rebuttal
            hook_calls += 1
            allow, used_rebuttal = _check_invocation(
                remote_name=remote_name,
                remote_url=remote_url,
                stdin_bytes=stdin_bytes,
                host=host,
                host_config=host_config,
                real_git=real_git,
                parsed=parsed,
                cwd=cwd,
                runner_override=runner_override,
                err_out=err_out,
                rebuttal=rebuttal,
            )
            if used_rebuttal:
                rebuttal = ""
            if not allow:
                blocked_by_gate = True
            return allow

        listener = threading.Thread(
            target=_serve_hook_socket,
            args=(srv, _on_invocation, err_out),
            daemon=True,
        )
        listener.start()
        try:
            proc = subprocess.run(
                [*gated_git, "push", *push_args],
                cwd=None if cwd is None else str(cwd),
                capture_output=not execute,
                check=False,
            )
        except OSError as exc:
            print(f"error: failed to run git push: {exc}", file=err_out)
            return 1
        finally:
            try:
                srv.shutdown(socket.SHUT_RDWR)
            except OSError:
                srv.close()
            listener.join(timeout=5.0)

    if blocked_by_gate:
        return 1
    if proc.returncode != 0:
        if not execute:
            detail = (
                proc.stderr.decode("utf-8", "replace").strip()
                or proc.stdout.decode("utf-8", "replace").strip()
                or f"git push --dry-run exited with status {proc.returncode}"
            )
            print(detail, file=err_out)
        return proc.returncode
    if hook_calls == 0:
        print(
            "error: git push blocked: pre-push privacy hook did not run",
            file=err_out,
        )
        return 1
    return 0
