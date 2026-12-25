"""Git push privacy gate inspecting exact pushed commit ranges and full commit messages."""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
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
from agentkit.review._egress.git_push_args import (
    ParsedPushCommand,
    classify_git_remote,
    parse_git_push_args,
    prepare_push_args,
)
from agentkit.review._egress.git_push_checks import (
    BranchCheck,
    branch_checks,
    run_push_gate_checks,
)
from agentkit.review._egress.git_push_commits import (
    PushRefUpdate,
    list_other_github_slugs,
    prepare_ref_update,
)
from agentkit.review._workflow.privacy import execute_privacy_check

_ZERO_SHA_RE = re.compile(r"^0+$")
_MAX_HOOK_PAYLOAD_BYTES = 16 * 1024 * 1024
_HOOK_HELPER_PY = (
    "import os, socket, subprocess, sys\n"
    "body = sys.stdin.buffer.read()\n"
    "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
    "s.connect(sys.argv[1])\n"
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
    "    hp = os.path.join(os.path.dirname(sys.argv[0]), 'hooks')\n"
    "    tok = \"'core.hooksPath'='\" + hp.replace(\"'\", \"'\\\\''\") + \"'\"\n"
    "    if gp == tok:\n"
    "        env.pop('GIT_CONFIG_PARAMETERS', None)\n"
    "    elif gp.endswith(' ' + tok):\n"
    "        env['GIT_CONFIG_PARAMETERS'] = gp[: -(len(tok) + 1)]\n"
    "    try:\n"
    "        res = subprocess.run([sys.argv[4], sys.argv[2], sys.argv[3]], input=body, env=env, check=False)\n"
    "    except OSError as exc:\n"
    "        print(f'error: failed to run pre-push hook {sys.argv[4]}: {exc}', file=sys.stderr)\n"
    "        sys.exit(1)\n"
    "    sys.exit(res.returncode)\n"
)


def _locate_repo(real_git: str, global_opts: Sequence[str], cwd: Path | None) -> Path:
    gdir = subprocess.run(
        [real_git, *global_opts, "rev-parse", "--path-format=absolute", "--git-dir"],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        check=False,
    )
    if gdir.returncode == 0 and (val := gdir.stdout.decode("utf-8", "replace").strip()):
        return Path(os.path.realpath(val))
    detail = gdir.stderr.decode("utf-8", "replace").strip() or "not a git repository"
    raise InputError(f"cannot locate git repository: {detail}")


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
    stop: threading.Event,
    on_invocation: Callable[[str, str, bytes], bool],
) -> None:
    while not stop.is_set():
        try:
            conn, _ = sock.accept()
        except TimeoutError:
            continue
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
            except (
                AgentKitReviewError,
                OSError,
                RuntimeError,
                ValueError,
                sqlite3.Error,
            ):
                allow = False
            with contextlib.suppress(OSError):
                conn.sendall(b"OK" if allow else b"BLOCK")


def _check_invocation(
    *,
    remote_url: str,
    stdin_bytes: bytes,
    host: HostConfig,
    host_config: Path | None,
    real_git: str,
    parsed: ParsedPushCommand,
    cwd: Path | None,
    runner_override: Mapping[str, RunnerFn] | None,
    err_out: TextIO,
    repo_cache: list[Path | None],
) -> bool:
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
            return False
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
        if repo_cache[0] is None:
            try:
                host.limits.staging_dir.mkdir(parents=True, exist_ok=True)
                repo_cache[0] = _locate_repo(real_git, parsed.global_opts, cwd)
            except (InputError, OSError) as exc:
                print(f"error: git push blocked: {exc}", file=err_out)
                return False
        repo_path = repo_cache[0]
        other_github_slugs = list_other_github_slugs(
            real_git, parsed.global_opts, cwd, remote_url=remote_url
        )
        negotiate_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        active_checks = [
            check for check in host.push_gate.checks if not check.should_skip(repo_slug)
        ]
        checks: list[BranchCheck] = []
        with tempfile.TemporaryDirectory(
            prefix="agentkit-review-push-gate-", dir=host.limits.staging_dir
        ) as td:
            scratch_root = Path(td)
            os.chmod(scratch_root, 0o700)
            for idx, upd in enumerate(active_updates):
                try:
                    privacy_target, branch = prepare_ref_update(
                        repo_path,
                        upd,
                        remote_url=remote_url,
                        other_github_slugs=other_github_slugs,
                        real_git=real_git,
                        global_opts=parsed.global_opts,
                        cwd=cwd,
                        scratch_root=scratch_root,
                        ref_index=idx,
                        negotiate_cache=negotiate_cache,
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
                except (
                    AgentKitReviewError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    sqlite3.Error,
                ) as exc:
                    print(
                        f"error: git push blocked for {upd.remote_ref} "
                        f"(checker failed): {type(exc).__name__}: {exc}",
                        file=err_out,
                    )
                    return False

                if result.status != "ok" or result.choice is None:
                    detail = result.reason or result.status
                    print(
                        f"error: git push blocked by privacy gate for {upd.remote_ref} "
                        f"(checker {result.status}): {detail}",
                        file=err_out,
                    )
                    return False

                if result.choice != PRIVACY_PASS_CHOICE:
                    print(
                        f"error: git push blocked by privacy gate for {upd.remote_ref}: "
                        f"{result.reason}",
                        file=err_out,
                    )
                    if result.recheck_hint:
                        print(result.recheck_hint, file=err_out)
                    return False

            return run_push_gate_checks(
                checks=checks,
                host=host,
                host_config=host_config,
                runner_override=runner_override,
                err_out=err_out,
            )
    return True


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
        os.chmod(root, 0o700)
        hooks_dir = root / "hooks"
        hooks_dir.mkdir(mode=0o700)
        helper_path = root / "helper.py"
        helper_path.write_text(_HOOK_HELPER_PY, encoding="utf-8")

        sock_path = root / "g.sock"
        if len(str(sock_path).encode("utf-8")) > 95:
            sock_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="ar-pgs-", dir="/tmp")
            )
            os.chmod(sock_dir, 0o700)
            sock_path = Path(sock_dir) / "g.sock"

        chain_arg = f" {shlex.quote(str(orig_hook))}" if orig_hook is not None else ""
        hook_path = hooks_dir / "pre-push"
        hook_script = (
            "#!/bin/sh\n"
            'if [ "${1:-}" = "--self-test" ]; then exit 0; fi\n'
            f"exec {shlex.quote(sys.executable)} {shlex.quote(str(helper_path))} "
            f'{shlex.quote(str(sock_path))} "${{1:-}}" "${{2:-}}"{chain_arg}\n'
        )
        hook_path.write_text(hook_script, encoding="utf-8")
        os.chmod(hook_path, 0o755)

        try:
            self_test = subprocess.run(
                [str(hook_path), "--self-test"],
                capture_output=True,
                timeout=5.0,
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

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stack.callback(srv.close)
        srv.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        srv.listen(4)
        srv.settimeout(0.1)

        hook_calls = 0
        blocked_by_gate = False
        repo_cache: list[Path | None] = [None]

        def _on_invocation(
            _remote_name: str, remote_url: str, stdin_bytes: bytes
        ) -> bool:
            nonlocal hook_calls, blocked_by_gate
            hook_calls += 1
            allow = _check_invocation(
                remote_url=remote_url,
                stdin_bytes=stdin_bytes,
                host=host,
                host_config=host_config,
                real_git=real_git,
                parsed=parsed,
                cwd=cwd,
                runner_override=runner_override,
                err_out=err_out,
                repo_cache=repo_cache,
            )
            if not allow:
                blocked_by_gate = True
            return allow

        stop = threading.Event()
        listener = threading.Thread(
            target=_serve_hook_socket,
            args=(srv, stop, _on_invocation),
            daemon=True,
        )
        listener.start()
        cmd = [
            real_git,
            *parsed.global_opts,
            "-c",
            f"core.hooksPath={hooks_dir}",
            "push",
            *push_args,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=None if cwd is None else str(cwd),
                capture_output=not execute,
                check=False,
            )
        except OSError as exc:
            print(f"error: failed to run git push: {exc}", file=err_out)
            return 1
        finally:
            stop.set()
            with contextlib.suppress(OSError):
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


__all__ = [
    "ParsedPushCommand",
    "PushRefUpdate",
    "classify_git_remote",
    "parse_git_push_args",
    "run_git_push_gate",
]
