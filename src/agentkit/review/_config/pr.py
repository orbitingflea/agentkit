"""Host-owned [pr_publish] ownership policy and redactor configuration."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from agentkit.review import ConfigError, SeatProfile
from agentkit.review._config.values import (
    _as_bool,
    _as_str_list,
    _as_table,
    _reject_unknown,
)
from agentkit.review._git import parse_repo_slug

_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def parse_owner_login(raw: str) -> str:
    """Validate and lowercase a GitHub owner login."""
    if "\0" in raw or "/" in raw or raw in {".", ".."} or not _OWNER_RE.fullmatch(raw):
        raise ValueError(f"expected GitHub owner login: {raw!r}")
    return raw.lower()


def parse_repo_pattern(raw: str) -> str:
    """Validate and lowercase an 'owner/repo' slug or 'owner/*' wildcard."""
    if raw.endswith("/*"):
        owner = parse_owner_login(raw[:-2])
        return f"{owner}/*"
    return parse_repo_slug(raw)


def _matches_pattern(patterns: frozenset[str], slug: str, owner: str) -> bool:
    return slug in patterns or f"{owner}/*" in patterns


@dataclass(frozen=True, slots=True)
class PrPublishConfig:
    """Host-owned auto-publish policy (owner default, allowlist, denylist, redactor)."""

    auto_publish_owned: bool = True
    owners: frozenset[str] = field(default_factory=frozenset)
    allow_repos: frozenset[str] = field(default_factory=frozenset)
    deny_repos: frozenset[str] = field(default_factory=frozenset)
    redactors: tuple[SeatProfile, ...] = ()

    def needs_viewer_login(self, repo_slug: str) -> bool:
        """Return True iff checking repo_slug requires querying the authenticated GitHub user."""
        slug = parse_repo_slug(repo_slug)
        owner, _, _ = slug.partition("/")
        if _matches_pattern(self.deny_repos, slug, owner):
            return False
        if _matches_pattern(self.allow_repos, slug, owner):
            return False
        return self.auto_publish_owned and not self.owners

    def check_repo(
        self, repo_slug: str, *, viewer_login: str | None = None
    ) -> tuple[bool, str]:
        """Return (eligible, policy_reason) for publishing to repo_slug."""
        slug = parse_repo_slug(repo_slug)
        owner, _, _ = slug.partition("/")
        if _matches_pattern(self.deny_repos, slug, owner):
            return False, "repo_denied"
        if _matches_pattern(self.allow_repos, slug, owner):
            return True, "repo_allowed"
        if self.auto_publish_owned:
            if self.owners:
                if owner in self.owners:
                    return True, "repo_owned"
            elif viewer_login:
                normalized = viewer_login.strip().lower()
                if normalized and owner == normalized:
                    return True, "repo_owned"
        return False, "external_repo"

    def effective_redactors(
        self,
        panel_dedupers: tuple[SeatProfile, ...],
        panel_finders: tuple[tuple[SeatProfile, ...], ...],
    ) -> tuple[SeatProfile, ...]:
        """Return configured redactors, falling back to panel dedupers or first finder chain."""
        if self.redactors:
            return self.redactors
        if panel_dedupers:
            return panel_dedupers
        if panel_finders:
            return panel_finders[0]
        return ()


def _parse_pr_publish(
    raw_tbl: object,
    *,
    where: str,
    pick_one_or_many: Callable[
        [Mapping[str, Any], str, str, str], tuple[SeatProfile, ...]
    ],
) -> PrPublishConfig:
    tbl = _as_table(raw_tbl, where)
    _reject_unknown(
        tbl,
        {
            "auto_publish_owned",
            "owners",
            "allow_repos",
            "deny_repos",
            "redactor",
            "redactors",
        },
        where,
    )
    auto_owned = _as_bool(
        tbl.get("auto_publish_owned", True), f"{where}.auto_publish_owned"
    )
    owners_set: set[str] = set()
    for idx, raw_owner in enumerate(
        _as_str_list(tbl.get("owners", []), f"{where}.owners")
    ):
        try:
            owners_set.add(parse_owner_login(raw_owner))
        except ValueError as exc:
            raise ConfigError(f"{where}.owners[{idx}]: {exc}") from exc

    def _parse_patterns(key: str) -> frozenset[str]:
        parsed: set[str] = set()
        for idx, raw_pat in enumerate(_as_str_list(tbl.get(key, []), f"{where}.{key}")):
            try:
                parsed.add(parse_repo_pattern(raw_pat))
            except ValueError as exc:
                raise ConfigError(f"{where}.{key}[{idx}]: {exc}") from exc
        return frozenset(parsed)

    redactors = pick_one_or_many(tbl, "redactor", "redactors", "pr_publish")
    return PrPublishConfig(
        auto_publish_owned=auto_owned,
        owners=frozenset(owners_set),
        allow_repos=_parse_patterns("allow_repos"),
        deny_repos=_parse_patterns("deny_repos"),
        redactors=redactors,
    )
