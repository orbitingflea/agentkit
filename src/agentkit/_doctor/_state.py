"""Sync, hook rules, recent failures, and subscription state diagnostics."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

from agentkit._doctor._types import DoctorCheck
from agentkit.agent._errors import SubscriptionError
from agentkit.agent._sub_state import parse_state

_MAX_DETAIL_LINES = 20
_MAX_ERROR_LOG_TAIL_BYTES = 65_536
_RECENT_FAILURES_LIMIT = 5
_SUBPROC_TIMEOUT_S = 15.0


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _bounded(lines: list[str]) -> tuple[str, ...]:
    if len(lines) <= _MAX_DETAIL_LINES:
        return tuple(lines)
    extra = len(lines) - _MAX_DETAIL_LINES
    return (*lines[:_MAX_DETAIL_LINES], f"... and {extra} more")


def _run_sync_check(
    label: str,
    sync_args: list[str],
    *,
    home: Path,
    node_path: str,
    runner_path: str | None,
    fix_hint: str,
) -> DoctorCheck:
    root = _package_root()
    script = root / "_sync" / "sync" / "cli.ts"
    env = os.environ.copy()
    env["AGENTKIT_ASSETS_DIR"] = str(root / "assets")
    if runner_path is not None:
        env["AGENTKIT_HOOKS_RUNNER_BIN"] = runner_path
    try:
        proc = subprocess.run(
            [node_path, str(script), "check", "--home", str(home), *sync_args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_SUBPROC_TIMEOUT_S,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return DoctorCheck("sync", label, "error", f"could not run sync check: {exc}")

    fixes: list[str] = []
    conflicts: list[str] = []
    problems: list[str] = []
    notes: list[str] = []
    other: list[str] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or line == "In sync." or line.startswith("recent failure:"):
            continue
        if line.startswith("fix:"):
            fixes.append(line)
        elif line.startswith("conflict:"):
            conflicts.append(line)
        elif line.startswith("problem:"):
            problems.append(line)
        elif line.startswith("note:"):
            notes.append(line)
        else:
            other.append(line)

    if proc.returncode == 0:
        summary = "in sync" if not notes else f"in sync ({len(notes)} note(s))"
        return DoctorCheck("sync", label, "ok", summary, detail=_bounded(notes))

    stderr = proc.stderr.strip()
    if stderr and not (fixes or conflicts or problems):
        other.append(stderr)
    counts: list[str] = []
    if conflicts:
        counts.append(f"{len(conflicts)} conflict(s)")
    if problems:
        counts.append(f"{len(problems)} problem(s)")
    if fixes:
        counts.append(f"{len(fixes)} fix(es)")
    summary = ", ".join(counts) if counts else f"check exited {proc.returncode}"
    hint: str | None = None
    if conflicts:
        hint = "resolve conflicts (see unify-agent-config) or run: agentkit hooks setup for hooks only"
    elif fixes and not problems:
        hint = fix_hint
    elif fixes:
        hint = f"{fix_hint} after addressing problems"
    return DoctorCheck(
        "sync",
        label,
        "error",
        summary,
        detail=_bounded(conflicts + problems + fixes + other),
        hint=hint,
    )


def _check_hook_rules(
    home: Path, project: Path | None, runner_path: str
) -> DoctorCheck:
    args = [runner_path, "--home", str(home), "inspect", "--json", "--user"]
    if project is not None and project.is_dir():
        args.extend(["--project-of", str(project)])
    try:
        proc = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_SUBPROC_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return DoctorCheck("hooks", "rules", "error", f"could not inspect rules: {exc}")
    if proc.returncode != 0:
        msg = proc.stdout.strip() or proc.stderr.strip() or f"exit {proc.returncode}"
        return DoctorCheck("hooks", "rules", "error", f"inspect failed: {msg}")
    try:
        report: Any = json.loads(proc.stdout)
    except ValueError as exc:
        return DoctorCheck("hooks", "rules", "error", f"invalid inspect JSON: {exc}")

    config = report.get("config") or {}
    user = report.get("user") or {}
    user_rules = user.get("rules") or []
    user_all = set(user.get("allNames") or [])
    disabled = config.get("disabledHooks") or []
    unused_disabled = sorted(name for name in disabled if name not in user_all)
    projects = report.get("projects") or []
    project_rules = sum(len(item.get("rules") or []) for item in projects)

    issues: list[str] = []
    for problem in config.get("problems") or []:
        path = str(problem.get("path", ""))
        if path.endswith("module-sources.json"):
            issues.append(f"{path}: {problem.get('text', '')}")
    for conflict in user.get("conflicts") or []:
        issues.append(f"{conflict.get('path', '')}: {conflict.get('text', '')}")
    issues.extend(user.get("problems") or [])
    for item in projects:
        issues.extend(item.get("problems") or [])

    parts = [f"{len(user_rules)} active user rule(s)"]
    if project is not None and project.is_dir():
        parts.append(f"{project_rules} project rule(s)")
    if disabled:
        parts.append(f"{len(disabled)} disabled")
    summary = ", ".join(parts)
    if issues:
        return DoctorCheck(
            "hooks",
            "rules",
            "error",
            f"{summary}; {len(issues)} rule issue(s)",
            detail=_bounded(issues),
        )
    if unused_disabled:
        return DoctorCheck(
            "hooks",
            "rules",
            "warn",
            f"{summary}; {len(unused_disabled)} unused disabledHooks entry(s)",
            detail=tuple(
                f'disabled hook "{name}" matches no user rule'
                for name in unused_disabled
            ),
        )
    return DoctorCheck("hooks", "rules", "ok", summary)


def _format_error_line(raw: str) -> str:
    try:
        rec = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(rec, dict):
        return raw
    stamp = rec.get("time") or ""
    who = rec.get("hook") or rec.get("source") or "hook"
    event = rec.get("event")
    agent = rec.get("agent")
    problem = rec.get("problem") or raw
    ctx = "/".join(part for part in (event, agent) if isinstance(part, str) and part)
    prefix = f"{stamp} " if isinstance(stamp, str) and stamp else ""
    tag = f"{who} ({ctx})" if ctx else str(who)
    return f"{prefix}{tag}: {problem}"


def _check_recent_failures(home: Path) -> DoctorCheck:
    state_dir = home / ".agentkit" / "state"
    state_ok, state_err = _lstat_dir(state_dir)
    if state_err is not None:
        return DoctorCheck("hooks", "recent failures", "error", state_err)
    if not state_ok:
        return DoctorCheck("hooks", "recent failures", "ok", "none")
    log_path = state_dir / "errors.jsonl"
    try:
        st = os.lstat(log_path)
    except FileNotFoundError:
        return DoctorCheck("hooks", "recent failures", "ok", "none")
    except OSError as exc:
        return DoctorCheck(
            "hooks", "recent failures", "error", f"cannot inspect {log_path}: {exc}"
        )
    if not stat.S_ISREG(st.st_mode):
        return DoctorCheck(
            "hooks", "recent failures", "error", f"{log_path} is not a regular file"
        )
    if st.st_size == 0:
        return DoctorCheck("hooks", "recent failures", "ok", "none")
    try:
        with log_path.open("rb") as fh:
            if st.st_size > _MAX_ERROR_LOG_TAIL_BYTES:
                fh.seek(st.st_size - _MAX_ERROR_LOG_TAIL_BYTES)
                chunk = fh.read()
                nl = chunk.find(b"\n")
                chunk = chunk[nl + 1 :] if nl >= 0 else chunk
            else:
                chunk = fh.read()
    except OSError as exc:
        return DoctorCheck(
            "hooks", "recent failures", "error", f"cannot read {log_path}: {exc}"
        )
    nonempty = [
        line.strip()
        for line in chunk.decode("utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if not nonempty:
        return DoctorCheck("hooks", "recent failures", "ok", "none")
    recent = nonempty[-_RECENT_FAILURES_LIMIT:]
    formatted = tuple(_format_error_line(line) for line in recent)
    return DoctorCheck(
        "hooks",
        "recent failures",
        "warn",
        f"{len(recent)} recent failure(s) in {log_path}",
        detail=formatted,
    )


def check_sync_and_hooks(
    home: Path,
    project: Path | None,
    *,
    node_path: str | None,
    runner_path: str | None,
    is_windows: bool,
) -> list[DoctorCheck]:
    """Check global/project sync status, hook rules, and recent hook failures."""
    checks: list[DoctorCheck] = []
    can_sync = node_path is not None and (is_windows or runner_path is not None)
    if can_sync and node_path is not None:
        checks.append(
            _run_sync_check(
                "global",
                ["global"],
                home=home,
                node_path=node_path,
                runner_path=runner_path,
                fix_hint="run: agentkit sync global",
            )
        )
        if project is not None:
            if not project.is_dir():
                checks.append(
                    DoctorCheck(
                        "sync",
                        "project",
                        "error",
                        f"project folder does not exist: {project}",
                    )
                )
            else:
                checks.append(
                    _run_sync_check(
                        "project",
                        ["project", str(project)],
                        home=home,
                        node_path=node_path,
                        runner_path=runner_path,
                        fix_hint=f"run: agentkit sync project {project}",
                    )
                )
    else:
        why = "Node.js 22.18+" if node_path is None else "agentkit-hooks-runner"
        checks.append(
            DoctorCheck("sync", "global", "warn", f"skipped (requires {why})")
        )

    if not is_windows:
        if runner_path is not None:
            checks.append(_check_hook_rules(home, project, runner_path))
        checks.append(_check_recent_failures(home))
    return checks


def _lstat_dir(path: Path) -> tuple[bool, str | None]:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False, None
    except OSError as exc:
        return False, f"cannot inspect {path}: {exc}"
    if not stat.S_ISDIR(st.st_mode):
        return False, f"{path} is not a directory"
    return True, None


def check_subscriptions(home: Path, *, is_windows: bool) -> list[DoctorCheck]:
    """Inspect subscription state files and pending unread sentinels."""
    if is_windows:
        return []
    state_dir = home / ".agentkit" / "state"
    state_ok, state_err = _lstat_dir(state_dir)
    if state_err is not None:
        return [DoctorCheck("subscriptions", "state", "error", state_err)]
    if not state_ok:
        return [DoctorCheck("subscriptions", "state", "ok", "no active scopes")]

    subs_dir = state_dir / "subscriptions"
    subs_ok, subs_err = _lstat_dir(subs_dir)
    if subs_err is not None:
        return [DoctorCheck("subscriptions", "state", "error", subs_err)]
    if not subs_ok:
        return [DoctorCheck("subscriptions", "state", "ok", "no active scopes")]

    valid_scopes = 0
    pending_scopes: set[str] = set()
    corrupt: list[str] = []
    try:
        entries = sorted(os.scandir(subs_dir), key=lambda entry: entry.name)
    except OSError as exc:
        return [
            DoctorCheck(
                "subscriptions", "state", "error", f"cannot list {subs_dir}: {exc}"
            )
        ]
    for entry in entries:
        if not entry.name.endswith(".json"):
            continue
        path = Path(entry.path)
        try:
            est = os.lstat(path)
            if not stat.S_ISREG(est.st_mode):
                corrupt.append(f"{entry.name}: not a regular file")
                continue
            state = parse_state(path, path.read_bytes())
        except (OSError, SubscriptionError) as exc:
            corrupt.append(f"{entry.name}: {exc}")
            continue
        valid_scopes += 1
        if state.read_tracker is not None and state.read_tracker.pending:
            pending_scopes.add(entry.name[: -len(".json")])

    orphaned_sentinels: list[str] = []
    pending_dir = subs_dir / ".pending"
    pending_ok, pending_err = _lstat_dir(pending_dir)
    if pending_err is not None:
        corrupt.append(pending_err)
    elif pending_ok:
        try:
            for sentinel in sorted(os.scandir(pending_dir), key=lambda e: e.name):
                try:
                    sst = os.lstat(sentinel.path)
                except OSError as exc:
                    corrupt.append(f".pending/{sentinel.name}: {exc}")
                    continue
                if not stat.S_ISREG(sst.st_mode):
                    corrupt.append(f".pending/{sentinel.name}: not a regular file")
                    continue
                if sentinel.name not in pending_scopes:
                    orphaned_sentinels.append(sentinel.name)
        except OSError as exc:
            corrupt.append(f".pending: {exc}")

    if corrupt:
        return [
            DoctorCheck(
                "subscriptions",
                "state",
                "error",
                f"{len(corrupt)} corrupt state entry(s) ({valid_scopes} valid scope(s))",
                detail=_bounded(corrupt),
            )
        ]
    if orphaned_sentinels:
        return [
            DoctorCheck(
                "subscriptions",
                "state",
                "warn",
                f"{valid_scopes} active scope(s), {len(pending_scopes)} pending, "
                f"{len(orphaned_sentinels)} stale .pending sentinel(s)",
                detail=_bounded(
                    [f"stale sentinel: {name}" for name in orphaned_sentinels]
                ),
            )
        ]
    return [
        DoctorCheck(
            "subscriptions",
            "state",
            "ok",
            f"{valid_scopes} active scope(s), {len(pending_scopes)} with pending unread files",
        )
    ]
