"""Host-owned [privacy_check] configuration model and TOML parser."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from agentkit._markdown import render
from agentkit.review import ConfigError, ConfigFileDigest, SeatProfile
from agentkit.review._config.project import (
    BUILTIN_PRIVACY_COMMAND,
    ClassifierSpec,
    ClassifyChoice,
    _parse_choices,
)
from agentkit.review._config.values import (
    _as_bool,
    _as_pos_int,
    _as_str,
    _as_str_list,
    _as_table,
    _parse_indexed_set,
    _reject_unknown,
)
from agentkit.review._git import parse_github_owner, parse_repo_slug

PRIVACY_PASS_CHOICE = "clean"
PRIVACY_RECHECK_DIR_NAME = "privacy-recheck"
DEFAULT_PROXY_ALLOWED_HOSTS: tuple[str, ...] = (
    "api.github.com",
    "uploads.github.com",
    "github.com",
)
DEFAULT_GIT_GATED_HOSTS: tuple[str, ...] = ("github.com",)

PrivacyMode = Literal["sandbox", "inline"]
_HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$")

_BUILTIN_PRIVACY_QUESTION = render("review/privacy_rules#question")
_BUILTIN_PRIVACY_TEXT = render("review/privacy_rules#rules")


@dataclass(frozen=True, slots=True)
class PrivacyRegexRule:
    """One host-configured deterministic regex pre-scan rule."""

    name: str
    regex: re.Pattern[str]
    allow_regex: re.Pattern[str] | None = None
    allow_self_repo: bool = False
    secrets_only: bool = False


def _default_privacy_spec() -> ClassifierSpec:
    return ClassifierSpec(
        name=BUILTIN_PRIVACY_COMMAND,
        question=_BUILTIN_PRIVACY_QUESTION,
        choices=(
            ClassifyChoice(
                "leak", "Contains a potential secret, credential, or private leak."
            ),
            ClassifyChoice("clean", "No secrets or private leaks found."),
        ),
        rules_text=_BUILTIN_PRIVACY_TEXT,
    )


@dataclass(frozen=True, slots=True)
class PrivacyCheckConfig:
    """Host-owned [privacy_check] rules, seats, secrets-only exceptions, and recheck seats."""

    spec: ClassifierSpec = field(default_factory=_default_privacy_spec)
    classifiers: tuple[tuple[SeatProfile, ...], ...] = ()
    min_classifiers: int | None = None
    recheck_classifiers: tuple[tuple[SeatProfile, ...], ...] = ()
    min_recheck_classifiers: int | None = None
    secrets_only_repos: frozenset[str] = field(default_factory=frozenset)
    secrets_only_spec: ClassifierSpec | None = None
    prescan_only_repos: frozenset[str] = field(default_factory=frozenset)
    mode: PrivacyMode = "sandbox"
    regex_rules: tuple[PrivacyRegexRule, ...] = ()
    gitleaks: bool = False
    proxy_allowed_hosts: tuple[str, ...] = DEFAULT_PROXY_ALLOWED_HOSTS
    proxy_allowed_pr_head_owners: frozenset[str] = field(default_factory=frozenset)
    git_gated_hosts: tuple[str, ...] = DEFAULT_GIT_GATED_HOSTS
    gate_all_git_remotes: bool = False

    def is_secrets_only(self, repo_slug: str | None) -> bool:
        return repo_slug is not None and repo_slug in self.secrets_only_repos

    def is_prescan_only(self, repo_slug: str | None) -> bool:
        return repo_slug is not None and repo_slug in self.prescan_only_repos

    def spec_for_repo(self, repo_slug: str | None) -> ClassifierSpec:
        if self.is_secrets_only(repo_slug):
            assert self.secrets_only_spec is not None
            return self.secrets_only_spec
        return self.spec

    def gate_spec(self, repo_slug: str | None) -> ClassifierSpec:
        spec = self.spec_for_repo(repo_slug)
        return replace(
            spec,
            tie_priority=frozenset(
                c.name for c in spec.choices if c.name != PRIVACY_PASS_CHOICE
            ),
        )

    def regex_rules_for_repo(
        self, repo_slug: str | None
    ) -> tuple[PrivacyRegexRule, ...]:
        if self.is_secrets_only(repo_slug):
            return tuple(r for r in self.regex_rules if r.secrets_only)
        return self.regex_rules

    def effective_classifiers(
        self,
        panel_classifiers: tuple[tuple[SeatProfile, ...], ...],
        panel_min_classifiers: int | None,
    ) -> tuple[tuple[tuple[SeatProfile, ...], ...], int | None]:
        if self.classifiers:
            return self.classifiers, self.min_classifiers
        min_cls = (
            self.min_classifiers
            if self.min_classifiers is not None
            else panel_min_classifiers
        )
        return panel_classifiers, min_cls


def _compile_regex(raw: str, where: str) -> re.Pattern[str]:
    try:
        return re.compile(raw)
    except re.error as exc:
        raise ConfigError(f"{where}: invalid regex: {exc}") from exc


def _parse_regex_rules(raw: object, where: str) -> tuple[PrivacyRegexRule, ...]:
    if not isinstance(raw, list):
        raise ConfigError(f"{where}: expected list of tables")
    seen: set[str] = set()
    rules: list[PrivacyRegexRule] = []
    for idx, item in enumerate(raw):
        item_where = f"{where}[{idx}]"
        tbl = _as_table(item, item_where)
        _reject_unknown(
            tbl,
            {"name", "pattern", "allow", "allow_self_repo", "secrets_only"},
            item_where,
        )
        name = _as_str(tbl.get("name"), f"{item_where}.name").strip()
        if name in seen:
            raise ConfigError(f"{item_where}.name: duplicate regex rule {name!r}")
        seen.add(name)
        compiled = _compile_regex(
            _as_str(tbl.get("pattern"), f"{item_where}.pattern"),
            f"{item_where}.pattern",
        )
        allow_compiled: re.Pattern[str] | None = None
        if "allow" in tbl:
            allow_compiled = _compile_regex(
                _as_str(tbl["allow"], f"{item_where}.allow"),
                f"{item_where}.allow",
            )
        rules.append(
            PrivacyRegexRule(
                name=name,
                regex=compiled,
                allow_regex=allow_compiled,
                allow_self_repo=_as_bool(
                    tbl.get("allow_self_repo", False),
                    f"{item_where}.allow_self_repo",
                ),
                secrets_only=_as_bool(
                    tbl.get("secrets_only", False),
                    f"{item_where}.secrets_only",
                ),
            )
        )
    return tuple(rules)


def _parse_host_list(raw: object, where: str) -> tuple[str, ...]:
    items = _as_str_list(raw, where)
    out: list[str] = []
    for idx, item in enumerate(items):
        host = item.strip().lower()
        if not _HOST_RE.fullmatch(host):
            raise ConfigError(f"{where}[{idx}]: invalid hostname {item!r}")
        if host not in out:
            out.append(host)
    return tuple(out)


def _min_seats(
    tbl: Mapping[str, Any],
    key: str,
    seats_key: str,
    seat_count: int,
    where_prefix: str,
) -> int | None:
    if key not in tbl:
        return None
    val = _as_pos_int(tbl[key], f"{where_prefix}.{key}")
    if val > seat_count:
        raise ConfigError(
            f"{where_prefix}.{key}: {val} exceeds the {seat_count} seat(s) in {where_prefix}.{seats_key}"
        )
    return val


def _parse_privacy_check(
    raw_tbl: object,
    *,
    pwhere: str,
    panel_classifier_count: int,
    pick_one_or_many: Callable[
        [Mapping[str, Any], str, str, str], tuple[tuple[SeatProfile, ...], ...]
    ],
    load_rules: Callable[
        [tuple[str, ...], str], tuple[str, tuple[ConfigFileDigest, ...]]
    ],
) -> PrivacyCheckConfig:
    pt = _as_table(raw_tbl, pwhere)
    _reject_unknown(
        pt,
        {
            "rules",
            "include_builtin",
            "question",
            "choices",
            "classifier",
            "classifiers",
            "min_classifiers",
            "recheck_classifier",
            "recheck_classifiers",
            "min_recheck_classifiers",
            "secrets_only_repos",
            "secrets_only_rules",
            "secrets_only_question",
            "secrets_only_choices",
            "prescan_only_repos",
            "mode",
            "regex_rules",
            "gitleaks",
            "proxy_allowed_hosts",
            "proxy_allowed_pr_head_owners",
            "git_gated_hosts",
            "gate_all_git_remotes",
        },
        pwhere,
    )
    raw_inc = _as_bool(pt.get("include_builtin", True), f"{pwhere}.include_builtin")
    priv_text, privacy_files = load_rules(
        _as_str_list(pt.get("rules", []), f"{pwhere}.rules"),
        f"{pwhere}.rules",
    )
    rule_chunks = [
        c for c in (_BUILTIN_PRIVACY_TEXT if raw_inc else "", priv_text) if c
    ]
    joined_priv = "\n\n".join(rule_chunks)
    if not raw_inc and not joined_priv:
        raise ConfigError(f"{pwhere}: include_builtin = false requires non-empty rules")
    base_spec = _default_privacy_spec()
    privacy_spec = ClassifierSpec(
        name=BUILTIN_PRIVACY_COMMAND,
        question=(
            _as_str(pt["question"], f"{pwhere}.question")
            if "question" in pt
            else base_spec.question
        ),
        choices=(
            _parse_choices(pt["choices"], f"{pwhere}.choices")
            if "choices" in pt
            else base_spec.choices
        ),
        rules_text=joined_priv,
        rules_files=privacy_files,
    )
    priv_classifiers = pick_one_or_many(
        pt, "classifier", "classifiers", "privacy_check"
    )
    eff_cls_count = (
        len(priv_classifiers) if priv_classifiers else panel_classifier_count
    )
    priv_min_cls = _min_seats(
        pt, "min_classifiers", "classifiers", eff_cls_count, "privacy_check"
    )
    recheck_classifiers = pick_one_or_many(
        pt, "recheck_classifier", "recheck_classifiers", "privacy_check"
    )
    min_recheck_cls = _min_seats(
        pt,
        "min_recheck_classifiers",
        "recheck_classifiers",
        len(recheck_classifiers),
        "privacy_check",
    )
    secrets_repos = _parse_indexed_set(
        pt, "secrets_only_repos", pwhere, parse_repo_slug
    )
    sec_text, sec_files = load_rules(
        _as_str_list(pt.get("secrets_only_rules", []), f"{pwhere}.secrets_only_rules"),
        f"{pwhere}.secrets_only_rules",
    )
    if secrets_repos and not sec_text:
        raise ConfigError(
            f"{pwhere}: secrets_only_repos requires non-empty secrets_only_rules"
        )
    for dep_key in ("secrets_only_question", "secrets_only_choices"):
        if (dep_key in pt) and not sec_text:
            raise ConfigError(
                f"{pwhere}: {dep_key} requires non-empty secrets_only_rules"
            )
        if sec_text and dep_key not in pt:
            raise ConfigError(f"{pwhere}: secrets_only_rules requires {dep_key}")
    secrets_only_spec: ClassifierSpec | None = None
    if sec_text:
        secrets_only_spec = ClassifierSpec(
            name=BUILTIN_PRIVACY_COMMAND,
            question=_as_str(
                pt["secrets_only_question"], f"{pwhere}.secrets_only_question"
            ),
            choices=_parse_choices(
                pt["secrets_only_choices"], f"{pwhere}.secrets_only_choices"
            ),
            rules_text=sec_text,
            rules_files=sec_files,
        )
    prescan_repos = _parse_indexed_set(
        pt, "prescan_only_repos", pwhere, parse_repo_slug
    )
    if extra := sorted(prescan_repos - secrets_repos):
        raise ConfigError(
            f"{pwhere}.prescan_only_repos: also list in secrets_only_repos: {', '.join(extra)}"
        )
    raw_mode = _as_str(pt.get("mode", "sandbox"), f"{pwhere}.mode")
    if raw_mode not in ("sandbox", "inline"):
        raise ConfigError(f"{pwhere}.mode: expected 'sandbox' or 'inline'")
    mode: PrivacyMode = "inline" if raw_mode == "inline" else "sandbox"
    secrets_spec_checks: list[tuple[ClassifierSpec, str]] = (
        [(secrets_only_spec, " in secrets_only_choices")]
        if secrets_only_spec is not None
        else []
    )
    all_spec_checks: list[tuple[ClassifierSpec, str]] = [
        (privacy_spec, ""),
        *secrets_spec_checks,
    ]
    for needed, reason, target_specs in (
        (bool(recheck_classifiers), "recheck_classifier(s)", all_spec_checks),
        (mode == "inline", "mode = 'inline'", all_spec_checks),
        (bool(prescan_repos), "prescan_only_repos", secrets_spec_checks),
    ):
        if needed:
            for spec_item, suffix in target_specs:
                if not any(c.name == PRIVACY_PASS_CHOICE for c in spec_item.choices):
                    raise ConfigError(
                        f"{pwhere}: {reason} requires a {PRIVACY_PASS_CHOICE!r} choice{suffix}"
                    )
    regex_rules = (
        _parse_regex_rules(pt["regex_rules"], f"{pwhere}.regex_rules")
        if "regex_rules" in pt
        else ()
    )
    gitleaks = _as_bool(pt.get("gitleaks", False), f"{pwhere}.gitleaks")
    if prescan_repos and not (gitleaks or any(r.secrets_only for r in regex_rules)):
        raise ConfigError(
            f"{pwhere}: prescan_only_repos requires gitleaks = true "
            "or a regex rule with secrets_only = true"
        )
    proxy_allowed_hosts = (
        _parse_host_list(pt["proxy_allowed_hosts"], f"{pwhere}.proxy_allowed_hosts")
        if "proxy_allowed_hosts" in pt
        else DEFAULT_PROXY_ALLOWED_HOSTS
    )
    proxy_allowed_pr_head_owners = _parse_indexed_set(
        pt, "proxy_allowed_pr_head_owners", pwhere, parse_github_owner
    )
    git_gated_hosts = (
        _parse_host_list(pt["git_gated_hosts"], f"{pwhere}.git_gated_hosts")
        if "git_gated_hosts" in pt
        else DEFAULT_GIT_GATED_HOSTS
    )
    gate_all_git_remotes = _as_bool(
        pt.get("gate_all_git_remotes", False), f"{pwhere}.gate_all_git_remotes"
    )
    return PrivacyCheckConfig(
        spec=privacy_spec,
        classifiers=priv_classifiers,
        min_classifiers=priv_min_cls,
        recheck_classifiers=recheck_classifiers,
        min_recheck_classifiers=min_recheck_cls,
        secrets_only_repos=secrets_repos,
        secrets_only_spec=secrets_only_spec,
        prescan_only_repos=prescan_repos,
        mode=mode,
        regex_rules=regex_rules,
        gitleaks=gitleaks,
        proxy_allowed_hosts=proxy_allowed_hosts,
        proxy_allowed_pr_head_owners=proxy_allowed_pr_head_owners,
        git_gated_hosts=git_gated_hosts,
        gate_all_git_remotes=gate_all_git_remotes,
    )
