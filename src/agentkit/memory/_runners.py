"""Runner selection, custom Python runner loading, and lazy built-in dispatch."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import re
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TypeVar

from agentkit.memory import (
    ConfigError,
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    RunnerFn,
    RunnerSpec,
    SeatProfile,
)

__all__ = [
    "_invoke_runner",
    "_open_runner_session",
    "_parse_json_reply",
    "_resolve_seat_runner",
    "_scrub_secret_text",
    "_scrub_secrets",
    "_strip_json_fence",
    "load_custom_runner",
]

_T = TypeVar("_T")

_MIN_SECRET_CHARS = 8
_SECRET_TOKEN_RES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._+/=-]{12,}"), "[REDACTED_SECRET]"),
    (
        re.compile(
            r"""(?i)\b(?:bearer|api[_-]?key|access[_-]?token|auth[_-]?token|secret|password)"""
            r"""(?:\\?['"])?\s*[:=]\s*"""
            r"""(?:\\(['"])(?:(?:\\\\\\\\|\\\\\\\1|\\\\[^\\\r\n]|\\(?!\1)[^\\\r\n]|[^\\\r\n]){12,}\\\1|(?:\\\\\\\\|\\\\\\\1|\\\\[^\\\s]|\\(?!\1)[^\\\s]|[^\\\s]){12,})"""
            r"""|(['"`])(?:(?:\\[^\r\n]|(?!\2)[^\\\r\n]){12,}\2|(?:\\[^\r\n]|(?!\2)[^\\\s]){12,})"""
            r"""|[^\s,'"`]{12,})"""
        ),
        "[REDACTED_SECRET]",
    ),
    (
        re.compile(
            r"""(?i)\btoken(?:\\?['"])?\s*[:=]\s*(?:\\?['"`])?[A-Za-z0-9._+/=-]{16,}(?:\\?['"`])?"""
        ),
        "[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)(https?://[^/\s:@]+:)[^/\s@]+(@)"),
        r"\1[REDACTED_SECRET]\2",
    ),
)
_LOAD_LOCK = threading.Lock()
_LOADED_RUNNERS: dict[tuple[Path, str], RunnerFn] = {}


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _parse_json_reply(
    reply: str,
    *,
    expected: type[_T],
    invalid_prefix: str,
    wrong_type_msg: str,
) -> tuple[_T | None, str]:
    try:
        parsed = json.loads(_strip_json_fence(reply))
    except ValueError as exc:
        return None, f"{invalid_prefix}: {exc}"
    if not isinstance(parsed, expected):
        return None, wrong_type_msg
    return parsed, ""


def _scrub_secrets(text: str, secrets: Sequence[str]) -> str:
    # Match literal and JSON-escaped forms against original text, then mask their union.
    forms = {
        form
        for secret in secrets
        if isinstance(secret, str) and len(secret) >= _MIN_SECRET_CHARS
        for form in (
            secret,
            json.dumps(secret)[1:-1],
            json.dumps(secret, ensure_ascii=False)[1:-1],
        )
        if form
    }
    spans: list[tuple[int, int]] = []
    for form in forms:
        start = 0
        width = len(form)
        while (pos := text.find(form, start)) != -1:
            spans.append((pos, pos + width))
            start = pos + 1
    if not spans:
        return text
    spans.sort()
    merged: list[list[int]] = [[spans[0][0], spans[0][1]]]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(text[cursor:start])
        parts.append("*" * (end - start))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _scrub_secret_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact explicit secret values and common credential token patterns."""
    scrubbed = _scrub_secrets(text, extra_secrets) if extra_secrets else text
    for pat, repl in _SECRET_TOKEN_RES:
        scrubbed = pat.sub(repl, scrubbed)
    return scrubbed


def load_custom_runner(spec: RunnerSpec) -> RunnerFn:
    """Dynamically load a trusted custom Python runner callable via file + func."""
    real_file = Path(os.path.realpath(spec.file))
    key = (real_file, spec.func)
    with _LOAD_LOCK:
        cached = _LOADED_RUNNERS.get(key)
        if cached is not None:
            return cached
        if not real_file.is_file():
            raise ConfigError(f"runner file not found: {spec.file}")
        mod_name = f"agentkit_memory_runner_{hashlib.sha256(f'{real_file}:{spec.func}'.encode()).hexdigest()[:16]}"
        module_spec = importlib.util.spec_from_file_location(mod_name, real_file)
        if module_spec is None or module_spec.loader is None:
            raise ConfigError(f"cannot load Python runner from {spec.file}")
        module = importlib.util.module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except Exception as exc:
            raise ConfigError(f"failed loading runner {spec.file}: {exc}") from exc
        fn = getattr(module, spec.func, None)
        if not callable(fn):
            raise ConfigError(
                f"runner {spec.file} does not define callable {spec.func!r}"
            )
        _LOADED_RUNNERS[key] = fn
        return fn


def _agentkit_missing(req: OrganizerRequest) -> OrganizerResult:
    return OrganizerResult(
        error_kind="setup_failed",
        error_message=(
            f"built-in runner {req.seat.runner!r} requires optional package 'agentkit'; "
            "install agentkit or configure a custom runner"
        ),
    )


class _WindowRunner(ABC):
    @abstractmethod
    def open_window(self, req: OrganizerRequest) -> Callable[[str], OrganizerResult]:
        """Bind a built-in runner to a single extraction window."""


def _builtin_pass_runner(
    *,
    reason: str,
    warnings: list[str] | None = None,
) -> RunnerFn:
    """Return the built-in runner, importing agentkit only on built-in passes."""
    try:
        from agentkit.memory._builtin_runner import _BuiltinPassRunner
    except ModuleNotFoundError as exc:
        if exc.name != "agentkit":
            raise
        return _agentkit_missing
    return _BuiltinPassRunner(reason=reason, warnings=warnings)


def _resolve_seat_runner(
    runner_name: str,
    config: HostConfig,
    runner_override: Mapping[str, RunnerFn] | None,
    *,
    reason: str = "",
    warnings: list[str] | None = None,
) -> RunnerFn:
    if runner_override and runner_name in runner_override:
        return runner_override[runner_name]
    if runner_name in config.custom_runners:
        return load_custom_runner(config.custom_runners[runner_name])
    return _builtin_pass_runner(reason=reason, warnings=warnings)


def _invoke_runner(
    *,
    prompt: str,
    seat: SeatProfile,
    timeout_seconds: float,
    runner: RunnerFn,
    session: str | None = None,
    tmp_prefix: str = "agentkit-memory-run-",
    exc_error_kind: str = "runner_error",
) -> OrganizerResult:
    """Invoke a runner in an isolated empty temp dir and scrub error text."""
    with tempfile.TemporaryDirectory(prefix=tmp_prefix) as tmp:
        req = OrganizerRequest(
            seat=seat,
            stage_dir=Path(tmp),
            prompt=prompt,
            timeout_seconds=timeout_seconds,
            session=session,
        )
        try:
            res = runner(req)
            if res.error_message:
                return replace(
                    res,
                    error_message=_scrub_secret_text(res.error_message, res.secrets),
                )
            return res
        except Exception as exc:  # noqa: BLE001
            return OrganizerResult(
                error_kind=exc_error_kind,
                error_message=_scrub_secret_text(str(exc)),
            )


@contextlib.contextmanager
def _open_runner_session(
    *,
    runner: RunnerFn,
    config: HostConfig,
    session: str | None,
    context: str,
) -> Generator[Callable[[str], OrganizerResult], None, None]:
    """Bind one window to a native session or a self-contained custom call."""
    seat = config.extractor.profile
    timeout = config.extractor.timeout_seconds
    if isinstance(runner, _WindowRunner):
        with tempfile.TemporaryDirectory(prefix="agentkit-memory-ext-") as tmp:
            req = OrganizerRequest(seat, Path(tmp), context, timeout, session)
            yield runner.open_window(req)
        return

    def custom_turn(prompt: str) -> OrganizerResult:
        return _invoke_runner(
            prompt=prompt + context,
            runner=runner,
            seat=seat,
            timeout_seconds=timeout,
            session=session,
            tmp_prefix="agentkit-memory-ext-",
        )

    yield custom_turn
