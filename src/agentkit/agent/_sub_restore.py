"""Session startup, handoff, and post-compaction restoration."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from agentkit.agent._errors import AgentKitAgentError, ConfigError, SubscriptionError

if TYPE_CHECKING:
    from agentkit.agent._sub_scope import SubscriptionScope
    from agentkit.agent._view import read_session_view
else:

    def read_session_view(*args: Any, **kwargs: Any) -> Any:
        from agentkit.agent._view import read_session_view as _read_session_view

        return _read_session_view(*args, **kwargs)


DEFAULT_MAX_NUDGES: Final[int] = 3
RESTORATION_BUDGETS: Final[dict[str, int]] = {
    "claude": 7_000,
    "codex": 48_000,
    "agy": 48_000,
}
DEFAULT_RESTORATION_BUDGET: Final[int] = 7_000
MAX_MESSAGE_CHARS: Final[int] = 10_000
TRUNCATE_EDGE_CHARS: Final[int] = 5_000
HANDOFF_MAX_AGE_SECONDS: Final[float] = 24.0 * 3600.0
VIEW_TIMEOUT_SECONDS: Final[float] = 15.0
DELEGATED_LAUNCHES: Final[frozenset[str]] = frozenset({"t3-delegate", "subagent"})
T3_MAIN_LAUNCHES: Final[frozenset[str]] = frozenset({"t3-thread", "t3-delegate"})
COMPACT_PRECEDENCE: Final[str] = (
    "Your context was compacted. Where the summary and these texts differ,"
    " these texts win."
)


def _handle(
    token: str,
    allowlist: tuple[tuple[str, str], ...] | None = None,
) -> str:
    import shlex

    q = shlex.quote(token)
    arg = "<name|path>..." if allowlist is not None else "<path>..."
    base = (
        f"[subscriptions] target={token}"
        f" | agentkit subscribe --to {q} {arg}"
        f" | agentkit unsubscribe --to {q} {arg}"
        f" | agentkit subscriptions --of {q}"
    )
    if allowlist is not None:
        names = ", ".join(name for name, _ in allowlist) or "(none)"
        return f"{base} | allowed: {names}"
    return base


def _matching_defaults(
    defaults: Sequence[tuple[str, str]],
    *,
    launch: str,
    has_inbox: bool,
    home: Path | None,
    cwd: Path | None,
) -> list[str]:
    if launch in T3_MAIN_LAUNCHES and not has_inbox:
        return []
    if not defaults:
        return []
    from agentkit.agent._sub_nudge import is_regular_file
    from agentkit.agent._sub_scope import expand_path

    matched: list[str] = []
    seen: set[str] = set()
    for default_launch, raw in defaults:
        if default_launch != launch:
            continue
        expanded = expand_path(raw, home=home, cwd=cwd)
        if not is_regular_file(expanded):
            continue
        real = os.path.realpath(expanded)
        if real not in seen:
            matched.append(expanded)
            seen.add(real)
    return matched


def _read_local_view(path_str: str, *, agent: str) -> tuple[Any, str]:
    import shlex

    from agentkit.agent._sub_nudge import resolve_transcript_path

    resolved = resolve_transcript_path(path_str, agent=agent) or path_str
    cmd = f"agentkit view --path {shlex.quote(resolved)} --view messages --all"
    return read_session_view(path=resolved, view="messages", all_items=True), cmd


def _truncate_message(text: str, cmd: str) -> str:
    if len(text) <= MAX_MESSAGE_CHARS:
        return text
    omitted = len(text) - (TRUNCATE_EDGE_CHARS * 2)
    return (
        f"{text[:TRUNCATE_EDGE_CHARS]}\n"
        f"... [truncated {omitted} chars; run {cmd} for full message] ...\n"
        f"{text[-TRUNCATE_EDGE_CHARS:]}"
    )


def _load_messages(
    scope: SubscriptionScope,
    *,
    launch: str,
    agent: str,
    transcript_path: str | None,
    home: Path | None,
    session_id: str,
) -> tuple[list[str], str | None, str | None]:
    import shlex

    from agentkit.agent._sub_store import log_subscription_error

    allowed = (
        frozenset({"user", "agent_message"})
        if launch in DELEGATED_LAUNCHES
        else frozenset({"user"})
    )
    warning: str | None = None
    view_cmd: str | None = None
    if scope.kind == "t3":
        assert scope.thread_id is not None and scope.base_dir is not None
        t3_cmd = (
            f"agentkit view --thread {shlex.quote(scope.thread_id)}"
            f" --base-dir {shlex.quote(scope.base_dir)} --view messages --all"
        )
        view_cmd = t3_cmd
        try:
            view = read_session_view(
                thread_id=scope.thread_id,
                base_dir=scope.base_dir,
                view="messages",
                all_items=True,
                timeout_seconds=VIEW_TIMEOUT_SECONDS,
            )
        except AgentKitAgentError as t3_exc:
            log_subscription_error(
                f"T3 view failed: {t3_exc}",
                home=home,
                scope_id=scope.scope_id,
                session_id=session_id,
            )
            if not transcript_path:
                msg = (
                    f"[subscriptions: could not load messages: {t3_exc}; run {t3_cmd}]"
                )
                return [], msg, t3_cmd
            try:
                view, view_cmd = _read_local_view(transcript_path, agent=agent)
            except AgentKitAgentError as loc_exc:
                log_subscription_error(
                    f"local fallback failed: {loc_exc}",
                    home=home,
                    scope_id=scope.scope_id,
                    session_id=session_id,
                )
                msg = (
                    f"[subscriptions: could not load messages: T3 failed ({t3_exc});"
                    f" local fallback failed ({loc_exc}); run {t3_cmd}]"
                )
                return [], msg, t3_cmd
            warning = (
                f"[subscriptions: T3 view failed ({t3_exc}); fell back to local"
                " transcript; pre-handoff messages may be absent]"
            )
    else:
        if not transcript_path:
            msg = (
                "[subscriptions: could not load messages:"
                " no transcript_path or inbox_target provided]"
            )
            return [], msg, None
        try:
            view, view_cmd = _read_local_view(transcript_path, agent=agent)
        except AgentKitAgentError as exc:
            cmd = f"agentkit view --path {shlex.quote(transcript_path)} --view messages --all"
            log_subscription_error(
                f"local view failed: {exc}",
                home=home,
                scope_id=scope.scope_id,
                session_id=session_id,
            )
            return (
                [],
                f"[subscriptions: could not load messages: {exc}; run {cmd}]",
                cmd,
            )

    messages: list[str] = []
    for item in view.events:
        if item.kind not in allowed or not item.text.strip():
            continue
        idx = len(messages) + 1
        tag = (
            f"[{idx}] (agent_message) " if item.kind == "agent_message" else f"[{idx}] "
        )
        messages.append(tag + _truncate_message(item.text.strip(), view_cmd))
    return messages, warning, view_cmd


def _write_handoff_file(
    content: str, *, home: Path | None, agent: str, scope_id: str
) -> Path:
    import secrets
    import stat
    from datetime import UTC, datetime

    from agentkit.agent._sub_scope import (
        dir_chain,
        prune_old_files,
        resolve_home,
        write_private_file,
    )

    home_dir = resolve_home(home)
    handoff_dir: Path | None = None
    if home_dir == resolve_home(None):
        tmp_dir = Path(f"/tmp/agentkit-subscriptions-{os.getuid()}")
        try:
            try:
                os.mkdir(tmp_dir, 0o700)
            except FileExistsError:
                pass
            st = os.lstat(tmp_dir)
            if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid():
                if (st.st_mode & 0o777) != 0o700:
                    os.chmod(tmp_dir, 0o700)
                handoff_dir = tmp_dir
        except OSError:
            handoff_dir = None
    if handoff_dir is None:
        handoff_dir = dir_chain(
            home_dir / ".agentkit", ("state", "subscriptions", "handoff"), create=True
        )
    assert handoff_dir is not None
    prune_old_files(handoff_dir, max_age_seconds=HANDOFF_MAX_AGE_SECONDS, suffix=".txt")
    stamp = (
        datetime.now(UTC)
        .replace(tzinfo=None)
        .isoformat(timespec="seconds")
        .replace(":", "-")
    )
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in agent)
    target = handoff_dir / f"{safe}-{scope_id[:16]}-{stamp}-{secrets.token_hex(6)}.txt"
    write_private_file(target, content.encode())
    return target


def _handle_post_compact(
    scope: SubscriptionScope,
    *,
    agent: str,
    launch: str,
    session_id: str,
    transcript_path: str | None,
    matching: Sequence[str],
    allowlist: tuple[tuple[str, str], ...] | None,
    max_nudges: int,
    note: str | None,
    home: Path | None,
) -> str:
    from agentkit.agent._sub_nudge import format_entry_line, init_read_tracker
    from agentkit.agent._sub_store import log_subscription_error, sync_scope_state

    state = None
    corrupt: str | None = None
    try:
        state, _ = sync_scope_state(
            scope,
            session_id=session_id,
            default_paths=matching,
            allowlist=allowlist,
            update_session=False,
            home=home,
        )
    except SubscriptionError as exc:
        corrupt = str(exc)
        log_subscription_error(
            corrupt, home=home, scope_id=scope.scope_id, session_id=session_id
        )
    if state is not None:
        init_read_tracker(
            scope,
            agent=agent,
            transcript_path=transcript_path,
            max_nudges=max_nudges,
            home=home,
            session_id=session_id,
            post_compact=True,
        )

    entries = state.entries if state is not None else ()
    effective_allow = state.allowlist if state is not None else allowlist
    parts = [_handle(scope.token, effective_allow), COMPACT_PRECEDENCE]
    if corrupt is not None:
        parts.append(
            f"Warning: subscription state is corrupt ({corrupt}); list may be incomplete."
        )
    if entries:
        listing = "\n".join(format_entry_line(p) for p in entries)
        parts.append(
            f"Subscribed files (read every file in full before continuing):\n{listing}"
        )
    else:
        parts.append("Subscribed files: None")
    if note is not None and note.strip():
        parts.append(note.strip())

    messages, warning, view_cmd = _load_messages(
        scope,
        launch=launch,
        agent=agent,
        transcript_path=transcript_path,
        home=home,
        session_id=session_id,
    )
    if warning is not None:
        parts.append(warning)
    header = "\n\n".join(parts)
    if not messages:
        return header

    section = "Principal messages (verbatim, chronological):\n\n" + "\n\n".join(
        messages
    )
    budget = RESTORATION_BUDGETS.get(agent, DEFAULT_RESTORATION_BUDGET)
    combined = f"{header}\n\n{section}"
    if len(combined) <= budget:
        return combined

    try:
        handoff = _write_handoff_file(
            section + "\n", home=home, agent=agent, scope_id=scope.scope_id
        )
    except (OSError, SubscriptionError) as exc:
        log_subscription_error(
            f"handoff write failed: {exc}",
            home=home,
            scope_id=scope.scope_id,
            session_id=session_id,
        )
        cmd = view_cmd or "agentkit view --view messages --all"
        return f"{header}\n\n[subscriptions: could not write messages handoff file: {exc}; run {cmd}]"
    pointer = (
        f"Principal messages ({len(messages)} messages, {len(section)} chars)"
        f" exceed the {budget}-char inline limit for {agent}.\n"
        f"Read the complete chronological messages file in full before continuing: {handoff}"
    )
    if view_cmd is not None:
        pointer += f"\nFor any individually truncated message, run: {view_cmd}"
    return f"{header}\n\n{pointer}"


def run_restoration(
    event: Mapping[str, Any],
    *,
    note: str | None = None,
    defaults: Sequence[tuple[str, str]] = (),
    allowlist: (
        Mapping[str, Path | str] | Sequence[tuple[str, Path | str]] | None
    ) = None,
    max_nudges: int = DEFAULT_MAX_NUDGES,
    home: Path | None = None,
) -> str | None:
    """Compute hook context for SessionStart, PromptSubmit, PostCompact, or PostTool events."""
    if not isinstance(event, Mapping):
        raise ConfigError("hook event must be a JSON object")
    if (
        isinstance(max_nudges, bool)
        or not isinstance(max_nudges, int)
        or max_nudges < 0
    ):
        raise ConfigError("max_nudges must be a non-negative integer")
    ev_name = event.get("event")
    if ev_name not in {"SessionStart", "PromptSubmit", "PostCompact", "PostTool"}:
        return None
    agent, launch, sid = (
        event.get("agent"),
        event.get("launch"),
        event.get("session_id"),
    )
    if not isinstance(agent, str) or not agent.strip():
        raise ConfigError("hook event missing valid 'agent'")
    if not isinstance(launch, str) or not launch.strip():
        raise ConfigError("hook event missing valid 'launch'")
    if not isinstance(sid, str) or not sid.strip():
        raise ConfigError("hook event missing valid 'session_id'")

    inbox = event.get("inbox_target")
    has_inbox = isinstance(inbox, str) and bool(inbox.strip())
    if (
        ev_name == "SessionStart"
        and agent == "codex"
        and launch != "subagent"
        and not has_inbox
        and os.environ.get("T3CODE_BASE_DIR", "").strip()
    ):
        return None
    if ev_name == "PromptSubmit":
        if agent != "codex":
            return None
        from agentkit.agent._sub_store import is_announced

        if is_announced(sid, home=home):
            return None

    from agentkit.agent._sub_scope import normalize_allowlist, scope_from_event

    scope = scope_from_event(event)
    if ev_name == "PostTool":
        from agentkit.agent._sub_nudge import handle_post_tool

        return handle_post_tool(
            event,
            scope,
            agent=agent,
            session_id=sid,
            max_nudges=max_nudges,
            home=home,
        )
    cwd_raw = event.get("cwd")
    cwd = Path(cwd_raw) if isinstance(cwd_raw, str) and cwd_raw.strip() else None

    norm_allow = normalize_allowlist(allowlist, home=home, cwd=cwd)
    matching = _matching_defaults(
        defaults, launch=launch, has_inbox=has_inbox, home=home, cwd=cwd
    )
    tp_raw = event.get("transcript_path")
    transcript_path = tp_raw if isinstance(tp_raw, str) and tp_raw.strip() else None
    if ev_name == "PostCompact":
        return _handle_post_compact(
            scope,
            agent=agent,
            launch=launch,
            session_id=sid,
            transcript_path=transcript_path,
            matching=matching,
            allowlist=norm_allow,
            max_nudges=max_nudges,
            note=note,
            home=home,
        )

    from agentkit.agent._sub_store import (
        log_subscription_error,
        mark_announced,
        prune_idle_subscriptions,
        sync_scope_state,
    )

    if ev_name == "SessionStart":
        prune_idle_subscriptions(home, exclude_scope_id=scope.scope_id)
    result: str | None
    try:
        state, outcome = sync_scope_state(
            scope,
            session_id=sid,
            default_paths=matching,
            allowlist=norm_allow,
            update_session=True,
            home=home,
        )
    except SubscriptionError as exc:
        log_subscription_error(
            str(exc), home=home, scope_id=scope.scope_id, session_id=sid
        )
        handle = _handle(scope.token, norm_allow)
        result = f"{handle}\nWarning: subscription state is corrupt ({exc}); list may be incomplete."
    else:
        effective_allow = state.allowlist if state is not None else norm_allow
        handle = _handle(scope.token, effective_allow)
        if outcome in {"seeded", "handoff"} and state is not None and state.entries:
            from agentkit.agent._sub_nudge import format_entry_line, init_read_tracker

            init_read_tracker(
                scope,
                agent=agent,
                transcript_path=transcript_path,
                max_nudges=max_nudges,
                home=home,
                session_id=sid,
            )
            lines = "\n".join(format_entry_line(p) for p in state.entries)
            prompt = (
                "Read these subscribed files in full before doing any work:"
                if outcome == "seeded"
                else "Read any subscribed files below that are not already in your context:"
            )
            result = f"{handle}\n{prompt}\n{lines}"
        elif outcome == "same" and ev_name == "PromptSubmit":
            result = None
        else:
            result = handle
    if agent == "codex":
        try:
            mark_announced(sid, home=home)
        except SubscriptionError as exc:
            log_subscription_error(
                str(exc), home=home, scope_id=scope.scope_id, session_id=sid
            )
    return result
