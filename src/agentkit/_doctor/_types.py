"""Data types for agentkit doctor reports."""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Status = Literal["ok", "warn", "error"]


_WINDOWS_UNSAFE_SHELL_CHARS = frozenset("$`&|<>^%;\"'\r\n")


def quote_cli_arg(value: str, *, is_windows: bool, placeholder: str = "<path>") -> str:
    """Quote one shell argument for copy-pasteable hint commands."""
    if not is_windows:
        return shlex.quote(value)
    if not value:
        return '""'
    if any(ch in _WINDOWS_UNSAFE_SHELL_CHARS for ch in value):
        return placeholder
    return subprocess.list2cmdline([value])


def format_cli_hint(
    subcommand: str,
    args: Sequence[str],
    *,
    home: Path,
    default_home: Path,
    is_windows: bool,
) -> str:
    """Build a copy-pasteable agentkit command including --home when non-default."""
    parts = ["agentkit", subcommand]
    if home != default_home:
        parts.extend(
            [
                "--home",
                quote_cli_arg(str(home), is_windows=is_windows, placeholder="<home>"),
            ]
        )
    parts.extend(
        quote_cli_arg(arg, is_windows=is_windows, placeholder="<path>") for arg in args
    )
    return " ".join(parts)


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """Result of one read-only diagnostic check."""

    section: str
    name: str
    status: Status
    summary: str
    detail: tuple[str, ...] = ()
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "section": self.section,
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
        }
        if self.detail:
            payload["detail"] = list(self.detail)
        if self.hint is not None:
            payload["hint"] = self.hint
        return payload


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """Aggregated read-only diagnostic report for one agentkit home."""

    version: str
    platform: str
    home: str
    project: str | None
    checks: tuple[DoctorCheck, ...]

    @property
    def ok(self) -> bool:
        return self.error_count == 0

    @property
    def error_count(self) -> int:
        return sum(1 for check in self.checks if check.status == "error")

    @property
    def warn_count(self) -> int:
        return sum(1 for check in self.checks if check.status == "warn")

    @property
    def ok_count(self) -> int:
        return sum(1 for check in self.checks if check.status == "ok")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "platform": self.platform,
            "home": self.home,
            "project": self.project,
            "ok": self.ok,
            "counts": {
                "ok": self.ok_count,
                "warn": self.warn_count,
                "error": self.error_count,
            },
            "checks": [check.to_dict() for check in self.checks],
        }
