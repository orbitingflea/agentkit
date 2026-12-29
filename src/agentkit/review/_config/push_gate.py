"""Host-owned [push_gate] configuration model and TOML parser."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from string import Formatter

from agentkit.review import ConfigError
from agentkit.review._config.project import ClassifierSpec
from agentkit.review._config.values import (
    _as_str,
    _as_str_list,
    _as_table,
    _parse_indexed_set,
    _reject_unknown,
)
from agentkit.review._git import parse_repo_slug

_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _parse_repo_pattern(raw: str) -> str:
    """Validate and lowercase an 'owner/repo' slug or 'owner/*' wildcard."""
    if not raw.endswith("/*"):
        return parse_repo_slug(raw)
    if not _OWNER_RE.fullmatch(raw[:-2]):
        raise ValueError(f"expected GitHub owner login: {raw[:-2]!r}")
    return raw.lower()


@dataclass(frozen=True, slots=True)
class PushGateCheck:
    """One host-configured classifier check run during git-push-gate."""

    classifier: str
    block_choices: frozenset[str]
    rebuttal_template: str | None = None
    skip_repos: frozenset[str] = field(default_factory=frozenset)

    def should_skip(self, repo_slug: str | None) -> bool:
        """Return True iff repo_slug matches any skip_repos entry."""
        if repo_slug is None or not self.skip_repos:
            return False
        slug = parse_repo_slug(repo_slug)
        return not self.skip_repos.isdisjoint({slug, f"{slug.partition('/')[0]}/*"})


@dataclass(frozen=True, slots=True)
class PushGateConfig:
    """Host-owned [push_gate] policy listing classifier checks for branch pushes."""

    checks: tuple[PushGateCheck, ...] = ()


def _parse_push_gate(
    raw_tbl: object,
    *,
    where: str,
    host_classifiers: Mapping[str, ClassifierSpec],
    has_runs_database: bool,
) -> PushGateConfig:
    tbl = _as_table(raw_tbl, where)
    _reject_unknown(tbl, {"checks"}, where)
    raw_checks = tbl.get("checks", [])
    if not isinstance(raw_checks, list):
        raise ConfigError(f"{where}.checks: expected list of tables")
    checks: list[PushGateCheck] = []
    seen_classifiers: set[str] = set()
    for idx, raw_item in enumerate(raw_checks):
        item_where = f"{where}.checks[{idx}]"
        item_tbl = _as_table(raw_item, item_where)
        _reject_unknown(
            item_tbl,
            {"classifier", "block_choices", "rebuttal_template", "skip_repos"},
            item_where,
        )
        classifier = _as_str(item_tbl.get("classifier"), f"{item_where}.classifier")
        if classifier in seen_classifiers:
            raise ConfigError(
                f"{item_where}.classifier: duplicate push_gate check for {classifier!r}"
            )
        spec = host_classifiers.get(classifier)
        if spec is None:
            raise ConfigError(
                f"{item_where}.classifier: unknown host classifier {classifier!r}"
            )
        raw_block = _as_str_list(
            item_tbl.get("block_choices"),
            f"{item_where}.block_choices",
            non_empty=True,
        )
        valid_choices = {c.name for c in spec.choices}
        for choice_name in raw_block:
            if choice_name not in valid_choices:
                raise ConfigError(
                    f"{item_where}.block_choices: unknown choice {choice_name!r} "
                    f"for classifier {classifier!r}"
                )
        raw_template = item_tbl.get("rebuttal_template")
        rebuttal_template = (
            None
            if raw_template is None
            else _as_str(raw_template, f"{item_where}.rebuttal_template")
        )
        if rebuttal_template is not None:
            if not has_runs_database:
                raise ConfigError(
                    f"{item_where}.rebuttal_template: requires runs_database"
                )
            try:
                list(Formatter().parse(rebuttal_template))
            except ValueError as exc:
                raise ConfigError(
                    f"{item_where}.rebuttal_template: invalid template: {exc}"
                ) from exc
        skip_repos = _parse_indexed_set(
            item_tbl, "skip_repos", item_where, _parse_repo_pattern
        )
        seen_classifiers.add(classifier)
        checks.append(
            PushGateCheck(
                classifier=classifier,
                block_choices=frozenset(raw_block),
                rebuttal_template=rebuttal_template,
                skip_repos=skip_repos,
            )
        )
    return PushGateConfig(checks=tuple(checks))
