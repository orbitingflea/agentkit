"""Shared config and agent-runner fakes for agentkit helper tests."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]


def helper_hook_bin() -> Path:
    """Resolve the agentkit-hooks-runner binary for helper integration tests."""
    env_bin = os.environ.get("AGENTKIT_HOOKS_RUNNER_BIN", "").strip()
    if env_bin:
        path = Path(os.path.abspath(env_bin))
        assert path.is_file(), f"AGENTKIT_HOOKS_RUNNER_BIN does not exist: {path}"
        return path
    built = _REPO_ROOT / "hooks-rs/target/release/agentkit-hooks-runner"
    if built.is_file():
        return built
    found = shutil.which("agentkit-hooks-runner")
    assert (
        found is not None
    ), "agentkit-hooks-runner not found; build hooks-rs or set AGENTKIT_HOOKS_RUNNER_BIN"
    return Path(found)


def helper_conf(
    plugins: Mapping[str, str],
    *,
    workspace: str = "empty",
    inbox_cmd: list[str] | None = None,
    helper: str = "light",
    launch: Any = None,
    max_concurrency: int | None = None,
    **helper_opts: Any,
) -> dict[str, Any]:
    h: dict[str, Any] = {
        "workspace": workspace,
        "launch": {"model": "m"} if launch is None else launch,
        **helper_opts,
    }
    out: dict[str, Any] = {
        "helper": {helper: h},
        "plugin": {k: {"entry": v, "helper": helper} for k, v in plugins.items()},
    }
    if inbox_cmd is not None:
        out["inbox_cmd"] = list(inbox_cmd)
    if max_concurrency is not None:
        out["max_concurrency"] = max_concurrency
    return out


def make_result(
    *,
    status: str = "ok",
    reply: str | None = "ok",
    error_kind: str | None = None,
    call_id: str | None = None,
    usage: Any = None,
    ok: bool | None = None,
    error_message: str | None = None,
) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "status": status,
        "reply": reply,
        "error_kind": error_kind,
    }
    if call_id is not None:
        fields["call_id"] = call_id
    if usage is not None:
        fields["usage"] = usage
    if ok is not None:
        fields["ok"] = ok
    if error_message is not None:
        fields["error_message"] = error_message
    return SimpleNamespace(record=SimpleNamespace(**fields))


def fake_run_once(
    handler: (
        Callable[[Any, Any, Path, Any, str, str | None], SimpleNamespace] | None
    ) = None,
    *,
    calls: list[dict[str, Any]] | None = None,
    reply: str = "ok",
    ok: bool | None = None,
) -> Callable[..., SimpleNamespace]:
    def _run(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> SimpleNamespace:
        if calls is not None:
            calls.append(
                {
                    "launch": dict(h["launch"]),
                    "tools": list(tools),
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                }
            )
        if handler is not None:
            return handler(h, mcp, cwd, tools, prompt, system_prompt)
        return make_result(reply=reply, ok=ok)

    return _run


def fake_open_session(
    *,
    session_id: str = "llm-1",
    on_open: Callable[[Any, str | None], None] | None = None,
    on_turn: Callable[[str], None] | None = None,
) -> Callable[..., SimpleNamespace]:
    def _open(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        old: str | None,
        *,
        prior_context_tokens: int = 0,
    ) -> SimpleNamespace:
        if on_open is not None:
            on_open(h, old)
        usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)

        def _turn(prompt: str) -> SimpleNamespace:
            if on_turn is not None:
                on_turn(prompt)
            return make_result(usage=usage)

        return SimpleNamespace(session_id=old or session_id, turn=_turn)

    return _open


def scripted_open_session(
    steps: list[dict[str, Any]],
    *,
    on_open: Callable[[Any, str | None, int], None] | None = None,
) -> Callable[..., SimpleNamespace]:
    def _open(
        h: Any,
        mcp: Any,
        cwd: Path,
        tools: Any,
        old: str | None,
        *,
        prior_context_tokens: int = 0,
    ) -> SimpleNamespace:
        if on_open is not None:
            on_open(h, old, prior_context_tokens)
        session = SimpleNamespace(session_id=old)

        def _turn(prompt: str) -> SimpleNamespace:
            step = steps.pop(0)
            if step.get("raise"):
                raise RuntimeError("transport boom")
            session.session_id = step["sid"]
            usage = SimpleNamespace(
                context_tokens=step.get("ctx", 10),
                cache_read_tokens=step.get("cache_read_tokens", 0),
            )
            return make_result(
                status=step.get("status", "ok"),
                reply="ok" if step.get("status", "ok") == "ok" else None,
                error_kind=step.get("error_kind"),
                usage=usage,
            )

        session.turn = _turn
        return session

    return _open
