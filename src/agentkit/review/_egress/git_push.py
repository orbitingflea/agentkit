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
    ParsedPushCommand,
    classify_git_remote,
    configured_remote_urls,
    global_opt_paths,
    local_remote_protected_paths,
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
from agentkit.review._git import discover_repo, git_program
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


def _locate_repo(
    real_git: str, global_opts: Sequence[str], cwd: Path | None
) -> tuple[Path, tuple[Path, ...]]:
    gdir = subprocess.run(
        [real_git, *global_opts, "rev-parse", "--path-format=absolute", "--git-dir"],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        check=False,
    )
    if not (
        gdir.returncode == 0 and (val := gdir.stdout.decode("utf-8", "replace").strip())
    ):
        detail = (
            gdir.stderr.decode("utf-8", "replace").strip() or "not a git repository"
        )
        raise InputError(f"cannot locate git repository: {detail}")
    raw_git_dir = Path(val)
    git_dir = Path(os.path.realpath(val))
    extra: list[Path] = [raw_git_dir]
    top = subprocess.run(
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
    if top.returncode == 0 and (tval := top.stdout.decode("utf-8", "replace").strip()):
        extra.append(Path(tval))
        extra.append(Path(os.path.realpath(tval)))
    gitdir_file = git_dir / "gitdir"
    if gitdir_file.is_file():
        with contextlib.suppress(OSError):
            raw_wt_git = gitdir_file.read_text(
                encoding="utf-8", errors="surrogateescape"
            ).strip()
            if raw_wt_git:
                linked = Path(raw_wt_git)
                if not linked.is_absolute():
                    linked = git_dir / linked
                extra.append(linked.parent)
                extra.append(Path(os.path.realpath(linked.parent)))
    return git_dir, tuple(dict.fromkeys(extra))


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
    on_invocation: Callable[[str, bytes], bool],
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
                    _, tab, remote_url = hdr_str.partition("\t")
                    if tab:
                        allow = on_invocation(remote_url, body)
            except CHECK_ERRORS as exc:
                print(f"error: git push blocked: {exc}", file=err_out)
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
        repo_path, extra_repo_paths = _locate_repo(real_git, parsed.global_opts, cwd)
        repo_info = discover_repo(repo_path)
        effective_cwd, opt_paths = global_opt_paths(parsed.global_opts, cwd)
        active_checks = [
            check for check in host.push_gate.checks if not check.should_skip(repo_slug)
        ]
        checks: list[BranchCheck] = []
        base_dirs = tuple(
            dict.fromkeys(
                d
                for d in (
                    effective_cwd,
                    *extra_repo_paths,
                    repo_path,
                    repo_path.parent,
                    repo_info.common_dir,
                    repo_info.common_dir.parent,
                )
                if d is not None
            )
        )
        remote_urls = tuple(
            dict.fromkeys(
                (
                    remote_url,
                    *configured_remote_urls(real_git, parsed.global_opts, cwd),
                )
            )
        )
        protected_paths = [
            *host.stage_protected_paths(),
            *repo_roots(repo_info),
            *extra_repo_paths,
            *opt_paths,
            *(
                p
                for url in remote_urls
                for p in local_remote_protected_paths(url, base_dirs)
            ),
        ]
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

        def _on_invocation(remote_url: str, stdin_bytes: bytes) -> bool:
            nonlocal hook_calls, blocked_by_gate, rebuttal
            hook_calls += 1
            allow, used_rebuttal = _check_invocation(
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
