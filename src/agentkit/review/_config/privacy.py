"""Host-owned [privacy_check] configuration model and TOML parser."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentkit.review import ConfigError, ConfigFileDigest, SeatProfile
from agentkit.review._config.project import (
    BUILTIN_PRIVACY_COMMAND,
    ClassifierSpec,
    ClassifyChoice,
    _load_fs_rule_files,
    _parse_choices,
)
from agentkit.review._config.values import (
    _as_bool,
    _as_pos_int,
    _as_str,
    _as_str_list,
    _as_table,
    _reject_unknown,
)
from agentkit.review._git import parse_repo_slug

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

_BUILTIN_PRIVACY_QUESTION = (
    "Does this input expose secrets, credentials, personal paths, "
    "or private information?"
)
_BUILTIN_PRIVACY_TEXT = (
    "Flag any exposed secret, credential, private personal information, "
    "local machine path, internal hostname or URL, or confidential internal detail."
)


@dataclass(frozen=True, slots=True)
class PrivacyRegexRule:
    """One host-configured deterministic regex pre-scan rule."""

    name: str
    pattern: str
    regex: re.Pattern[str]
    allow: str | None = None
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
    classifiers: tuple[SeatProfile, ...] = ()
    min_classifiers: int | None = None
    recheck_classifiers: tuple[SeatProfile, ...] = ()
    min_recheck_classifiers: int | None = None
    secrets_only_repos: frozenset[str] = field(default_factory=frozenset)
    secrets_only_spec: ClassifierSpec | None = None
    mode: PrivacyMode = "sandbox"
    regex_rules: tuple[PrivacyRegexRule, ...] = ()
    proxy_allowed_hosts: tuple[str, ...] = DEFAULT_PROXY_ALLOWED_HOSTS
    git_gated_hosts: tuple[str, ...] = DEFAULT_GIT_GATED_HOSTS
    gate_all_git_remotes: bool = False

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def question(self) -> str:
        return self.spec.question

    @property
    def choices(self) -> tuple[ClassifyChoice, ...]:
        return self.spec.choices

    @property
    def rules_text(self) -> str:
        return self.spec.rules_text

    @property
    def rules_files(self) -> tuple[ConfigFileDigest, ...]:
        return self.spec.rules_files

    def is_secrets_only(self, repo_slug: str | None) -> bool:
        return repo_slug is not None and repo_slug in self.secrets_only_repos

    def spec_for_repo(self, repo_slug: str | None) -> ClassifierSpec:
        if self.is_secrets_only(repo_slug):
            assert self.secrets_only_spec is not None
            return self.secrets_only_spec
        return self.spec

    def regex_rules_for_repo(
        self, repo_slug: str | None
    ) -> tuple[PrivacyRegexRule, ...]:
        if self.is_secrets_only(repo_slug):
            return tuple(r for r in self.regex_rules if r.secrets_only)
        return self.regex_rules

    def effective_classifiers(
        self,
        panel_classifiers: tuple[SeatProfile, ...],
        panel_min_classifiers: int | None,
    ) -> tuple[tuple[SeatProfile, ...], int | None]:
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
        pattern = _as_str(tbl.get("pattern"), f"{item_where}.pattern")
        compiled = _compile_regex(pattern, f"{item_where}.pattern")
        allow_raw: str | None = None
        allow_compiled: re.Pattern[str] | None = None
        if "allow" in tbl:
            allow_raw = _as_str(tbl["allow"], f"{item_where}.allow")
            allow_compiled = _compile_regex(allow_raw, f"{item_where}.allow")
        rules.append(
            PrivacyRegexRule(
                name=name,
                pattern=pattern,
                regex=compiled,
                allow=allow_raw,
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
    host_dir: Path,
    panel_classifier_count: int,
    pick_one_or_many: Callable[
        [Mapping[str, Any], str, str, str], tuple[SeatProfile, ...]
    ],
    source_paths: set[Path],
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
            "mode",
            "regex_rules",
            "proxy_allowed_hosts",
            "git_gated_hosts",
            "gate_all_git_remotes",
        },
        pwhere,
    )
    raw_inc = _as_bool(pt.get("include_builtin", True), f"{pwhere}.include_builtin")
    priv_text, privacy_files, priv_paths = _load_fs_rule_files(
        host_dir,
        _as_str_list(pt.get("rules", []), f"{pwhere}.rules"),
        f"{pwhere}.rules",
        allow_abs=True,
    )
    source_paths.update(priv_paths)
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
        rules_files=tuple(privacy_files),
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
    if recheck_classifiers and not any(
        c.name == PRIVACY_PASS_CHOICE for c in privacy_spec.choices
    ):
        raise ConfigError(
            f"{pwhere}: recheck_classifier(s) requires a {PRIVACY_PASS_CHOICE!r} choice"
        )
    min_recheck_cls = _min_seats(
        pt,
        "min_recheck_classifiers",
        "recheck_classifiers",
        len(recheck_classifiers),
        "privacy_check",
    )
    raw_secrets_repos = _as_str_list(
        pt.get("secrets_only_repos", []), f"{pwhere}.secrets_only_repos"
    )
    secrets_repos_set: set[str] = set()
    for idx, raw_slug in enumerate(raw_secrets_repos):
        try:
            secrets_repos_set.add(parse_repo_slug(raw_slug))
        except ValueError as exc:
            raise ConfigError(f"{pwhere}.secrets_only_repos[{idx}]: {exc}") from exc
    sec_text, sec_files, sec_paths = _load_fs_rule_files(
        host_dir,
        _as_str_list(pt.get("secrets_only_rules", []), f"{pwhere}.secrets_only_rules"),
        f"{pwhere}.secrets_only_rules",
        allow_abs=True,
    )
    source_paths.update(sec_paths)
    if secrets_repos_set and not sec_text:
        raise ConfigError(
            f"{pwhere}: secrets_only_repos requires non-empty secrets_only_rules"
        )
    if "secrets_only_question" in pt and not sec_text:
        raise ConfigError(
            f"{pwhere}: secrets_only_question requires non-empty secrets_only_rules"
        )
    if "secrets_only_choices" in pt and not sec_text:
        raise ConfigError(
            f"{pwhere}: secrets_only_choices requires non-empty secrets_only_rules"
        )
    secrets_only_spec: ClassifierSpec | None = None
    if sec_text:
        if "secrets_only_question" not in pt:
            raise ConfigError(
                f"{pwhere}: secrets_only_rules requires secrets_only_question"
            )
        if "secrets_only_choices" not in pt:
            raise ConfigError(
                f"{pwhere}: secrets_only_rules requires secrets_only_choices"
            )
        sec_question = _as_str(
            pt["secrets_only_question"], f"{pwhere}.secrets_only_question"
        )
        sec_choices = _parse_choices(
            pt["secrets_only_choices"], f"{pwhere}.secrets_only_choices"
        )
        secrets_only_spec = ClassifierSpec(
            name=BUILTIN_PRIVACY_COMMAND,
            question=sec_question,
            choices=sec_choices,
            rules_text=sec_text,
            rules_files=tuple(sec_files),
        )
        if recheck_classifiers and not any(
            c.name == PRIVACY_PASS_CHOICE for c in secrets_only_spec.choices
        ):
            raise ConfigError(
                f"{pwhere}: recheck_classifier(s) requires a {PRIVACY_PASS_CHOICE!r} choice in secrets_only_choices"
            )
    raw_mode = _as_str(pt.get("mode", "sandbox"), f"{pwhere}.mode")
    if raw_mode not in ("sandbox", "inline"):
        raise ConfigError(f"{pwhere}.mode: expected 'sandbox' or 'inline'")
    mode: PrivacyMode = "inline" if raw_mode == "inline" else "sandbox"
    if mode == "inline":
        if not any(c.name == PRIVACY_PASS_CHOICE for c in privacy_spec.choices):
            raise ConfigError(
                f"{pwhere}: mode = 'inline' requires a {PRIVACY_PASS_CHOICE!r} choice"
            )
        if secrets_only_spec is not None and not any(
            c.name == PRIVACY_PASS_CHOICE for c in secrets_only_spec.choices
        ):
            raise ConfigError(
                f"{pwhere}: mode = 'inline' requires a {PRIVACY_PASS_CHOICE!r} choice in secrets_only_choices"
            )
    regex_rules = (
        _parse_regex_rules(pt["regex_rules"], f"{pwhere}.regex_rules")
        if "regex_rules" in pt
        else ()
    )
    if regex_rules and not any(
        c.name != PRIVACY_PASS_CHOICE for c in privacy_spec.choices
    ):
        raise ConfigError(
            f"{pwhere}: regex_rules requires at least one non-{PRIVACY_PASS_CHOICE!r} choice"
        )
    if (
        secrets_only_spec is not None
        and any(r.secrets_only for r in regex_rules)
        and not any(c.name != PRIVACY_PASS_CHOICE for c in secrets_only_spec.choices)
    ):
        raise ConfigError(
            f"{pwhere}: secrets_only regex_rules requires at least one non-{PRIVACY_PASS_CHOICE!r} choice in secrets_only_choices"
        )
    proxy_allowed_hosts = (
        _parse_host_list(pt["proxy_allowed_hosts"], f"{pwhere}.proxy_allowed_hosts")
        if "proxy_allowed_hosts" in pt
        else DEFAULT_PROXY_ALLOWED_HOSTS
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
        secrets_only_repos=frozenset(secrets_repos_set),
        secrets_only_spec=secrets_only_spec,
        mode=mode,
        regex_rules=regex_rules,
        proxy_allowed_hosts=proxy_allowed_hosts,
        git_gated_hosts=git_gated_hosts,
        gate_all_git_remotes=gate_all_git_remotes,
    )
