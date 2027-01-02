"""Data types for agentkit doctor reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Status = Literal["ok", "warn", "error"]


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
