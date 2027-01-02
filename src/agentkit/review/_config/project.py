"""Project configuration models, rule loaders, and agentkit.review.toml loading."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from agentkit._markdown import render
from agentkit.review import (
    DEFAULT_PROJECT_FILE,
    ConfigError,
    ConfigFileDigest,
    RefusalError,
)
from agentkit.review._config.values import (
    _WILDCARD_HINT,
    MAX_CONFIG_BYTES,
    _as_bool,
    _as_optional_label,
    _as_optional_reminder,
    _as_quantile,
    _as_str,
    _as_str_list,
    _as_table,
    _expand_abs_path,
    _has_wildcard,
    _normalize_rel_path,
    _parse_toml,
    _read_host_file,
    _reject_unknown,
    _sha256,
)
from agentkit.review._git import (
    BlobTooLargeError,
    NonRegularBlobError,
    is_ancestor,
    read_blob,
    resolve_commit,
)

BUILTIN_PRIVACY_COMMAND = "privacy-check"
BUILTIN_PRIVACY_RECHECK_COMMAND = "privacy-recheck"
BUILTIN_PRIVACY_COMMANDS = frozenset(
    {BUILTIN_PRIVACY_COMMAND, BUILTIN_PRIVACY_RECHECK_COMMAND}
)
DEFAULT_VERDICTS: tuple[str, ...] = ("not_real", "pre_existing", "nit", "important")
DEFAULT_REVIEW_RULE = render("review/rules#default")


@dataclass(frozen=True, slots=True)
class ClassifyChoice:
    """One allowed classification choice label, description, and optional reminder."""

    name: str
    meaning: str
    reminder: str | None = None


@dataclass(frozen=True, slots=True)
class CodeReviewSpec:
    """Single find-dedupe-vote configuration defined by [code_review]."""

    rules_text: str = ""
    rules_files: tuple[ConfigFileDigest, ...] = ()
    vote_quantile: float | None = None
    verdicts: tuple[str, ...] = DEFAULT_VERDICTS
    blocking: frozenset[str] = frozenset({"important"})
    drop_verdict: str | None = "not_real"
    abstain_verdict: str | None = "unsure"
    review_md: bool = True
    pass_reminder: str | None = None
    fail_reminder: str | None = None


@dataclass(frozen=True, slots=True)
class ClassifierSpec:
    """One classifier configuration ([classifiers.<name>] or host [privacy_check])."""

    name: str
    question: str
    choices: tuple[ClassifyChoice, ...]
    rules_text: str = ""
    rules_files: tuple[ConfigFileDigest, ...] = ()
    tie_priority: frozenset[str] = frozenset()

    @property
    def tie_order(self) -> tuple[str, ...]:
        names = (choice.name for choice in self.choices)
        return tuple(sorted(names, key=lambda name: name not in self.tie_priority))


@dataclass(frozen=True, slots=True)
class ProjectSource:
    """Pinned git repository location for reading agentkit.review.toml."""

    git_dir: Path
    base_commit: str
    project_file: PurePosixPath = field(
        default_factory=lambda: PurePosixPath(DEFAULT_PROJECT_FILE)
    )
    config_ref: str | None = None


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Content-only project configuration (agentkit.review.toml)."""

    code_review: CodeReviewSpec | None = None
    classifiers: Mapping[str, ClassifierSpec] = field(
        default_factory=lambda: MappingProxyType({})
    )
    files_read: tuple[ConfigFileDigest, ...] = ()
    host_paths: frozenset[Path] = field(default_factory=frozenset)
    config_commit: str | None = None


def _decode_rule(raw: bytes, where: str, src_label: object) -> str:
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{where}: {src_label} is not valid UTF-8: {exc}") from exc


def _load_fs_rule_files(
    base_dir: Path,
    entries: tuple[str, ...],
    where: str,
    *,
    allow_abs: bool = False,
) -> tuple[str, list[ConfigFileDigest], set[Path]]:
    if not entries:
        return "", [], set()
    real_base = Path(os.path.realpath(base_dir))
    seen: set[Path] = set()
    paths: set[Path] = set()
    chunks: list[str] = []
    digests: list[ConfigFileDigest] = []
    for i, raw_entry in enumerate(entries):
        entry_where = f"{where}[{i}]"
        if allow_abs and (
            raw_entry == "~"
            or raw_entry.startswith(("/", "~/"))
            or Path(raw_entry).is_absolute()
        ):
            if raw_entry == "~" or raw_entry.endswith(("/", "/.")):
                raise ConfigError(
                    f"{entry_where}: expected file path, not directory: {raw_entry!r}"
                )
            cand = _expand_abs_path(raw_entry, entry_where)
        else:
            rel = _normalize_rel_path(raw_entry, entry_where)
            cand = real_base / rel.as_posix()
            if not Path(os.path.realpath(cand)).is_relative_to(real_base):
                raise ConfigError(
                    f"{entry_where}: file escapes config folder: {raw_entry!r}"
                )
            if not allow_abs:
                try:
                    is_sym = cand.is_symlink()
                except OSError as exc:
                    raise ConfigError(
                        f"{entry_where}: cannot read {cand}: {exc}"
                    ) from exc
                if is_sym:
                    raise ConfigError(
                        f"{entry_where}: not a regular file: {raw_entry!r}"
                    )
        hint = _WILDCARD_HINT if _has_wildcard(raw_entry) else ""
        data, digest, real_h = _read_host_file(cand, entry_where, missing_hint=hint)
        paths.add(cand)
        paths.add(real_h)
        if real_h in seen:
            continue
        text = _decode_rule(data, entry_where, real_h)
        seen.add(real_h)
        digests.append(digest)
        if text:
            chunks.append(text)
    return "\n\n".join(chunks), digests, paths


def _parse_choices(raw_choices: object, where: str) -> tuple[ClassifyChoice, ...]:
    if not isinstance(raw_choices, list) or len(raw_choices) < 2:
        raise ConfigError(f"{where}: expected at least 2 entries")
    choices: list[ClassifyChoice] = []
    seen_names: set[str] = set()
    for i, item in enumerate(raw_choices):
        ch_tbl = _as_table(item, f"{where}[{i}]")
        _reject_unknown(ch_tbl, {"name", "meaning", "reminder"}, f"{where}[{i}]")
        cn = _as_str(ch_tbl.get("name"), f"{where}[{i}].name")
        cm = _as_str(ch_tbl.get("meaning"), f"{where}[{i}].meaning")
        cr = _as_optional_reminder(ch_tbl, "reminder", f"{where}[{i}].reminder")
        if cn in seen_names:
            raise ConfigError(f"{where}: duplicate name {cn!r}")
        seen_names.add(cn)
        choices.append(ClassifyChoice(name=cn, meaning=cm, reminder=cr))
    return tuple(choices)


def _load_git_rule_files(
    repo: Path,
    commit: str,
    base_dir: PurePosixPath,
    entries: tuple[str, ...],
    where: str,
) -> tuple[str, list[ConfigFileDigest]]:
    if not entries:
        return "", []
    seen: set[str] = set()
    chunks: list[str] = []
    digests: list[ConfigFileDigest] = []
    for i, raw_entry in enumerate(entries):
        entry_where = f"{where}[{i}]"
        rel = _normalize_rel_path(raw_entry, entry_where)
        full = (base_dir / rel).as_posix()
        if full in seen:
            continue
        try:
            raw = read_blob(repo, commit, full, MAX_CONFIG_BYTES)
        except BlobTooLargeError as exc:
            raise ConfigError(f"{entry_where}: {exc}") from exc
        if raw is None:
            suffix = f" ({_WILDCARD_HINT})" if _has_wildcard(raw_entry) else ""
            raise ConfigError(
                f"{entry_where}: file not found or not a regular file at {commit}:{full}{suffix}"
            )
        text = _decode_rule(raw, entry_where, f"{commit}:{full}")
        seen.add(full)
        digests.append(ConfigFileDigest(full, _sha256(raw)))
        if text:
            chunks.append(text)
    return "\n\n".join(chunks), digests


def _validate_verdict_scheme(
    verdicts: tuple[str, ...],
    blocking: frozenset[str],
    drop_verdict: str | None,
    abstain_verdict: str | None,
) -> None:
    if len(set(verdicts)) != len(verdicts):
        raise ConfigError("code_review.verdicts: duplicate entry")
    for b in sorted(blocking):
        if b not in verdicts:
            raise ConfigError(f"code_review.blocking: {b!r} not in verdicts")
    if drop_verdict is not None and drop_verdict not in verdicts:
        raise ConfigError(f"code_review.drop_verdict: {drop_verdict!r} not in verdicts")
    if drop_verdict in blocking:
        raise ConfigError(
            f"code_review.drop_verdict: {drop_verdict!r} is also in blocking"
        )
    if abstain_verdict in verdicts:
        raise ConfigError(
            f"code_review.abstain_verdict: {abstain_verdict!r} is also in verdicts; "
            "give another label or false"
        )


def _parse_code_review(
    raw_tbl: object,
    *,
    label: str,
    load_rules: Callable[
        [tuple[str, ...], str], tuple[str, tuple[ConfigFileDigest, ...]]
    ],
    defaults: CodeReviewSpec | None = None,
) -> CodeReviewSpec:
    ct = _as_table(raw_tbl, f"{label}.code_review")
    _reject_unknown(
        ct,
        {
            "rules",
            "vote_quantile",
            "verdicts",
            "blocking",
            "drop_verdict",
            "abstain_verdict",
            "review_md",
            "pass_reminder",
            "fail_reminder",
        },
        "code_review",
    )
    base = defaults or CodeReviewSpec()
    rules_text, rules_files = (
        load_rules(_as_str_list(ct["rules"], "code_review.rules"), "code_review.rules")
        if "rules" in ct
        else (base.rules_text, base.rules_files)
    )
    verdicts = base.verdicts
    if "verdicts" in ct:
        if defaults is None and "drop_verdict" not in ct:
            raise ConfigError(
                "code_review.drop_verdict: required when verdicts is set; "
                "give a label from verdicts or false"
            )
        verdicts = _as_str_list(ct["verdicts"], "code_review.verdicts", non_empty=True)
    if "blocking" in ct:
        blocking = frozenset(_as_str_list(ct["blocking"], "code_review.blocking"))
    else:
        blocking = defaults.blocking if defaults else frozenset({verdicts[-1]})
    drop_val = _as_optional_label(
        ct.get("drop_verdict", base.drop_verdict or False), "code_review.drop_verdict"
    )
    abstain_val = _as_optional_label(
        ct.get("abstain_verdict", base.abstain_verdict or False),
        "code_review.abstain_verdict",
    )
    _validate_verdict_scheme(verdicts, blocking, drop_val, abstain_val)
    return CodeReviewSpec(
        rules_text=rules_text,
        rules_files=rules_files,
        vote_quantile=(
            _as_quantile(ct["vote_quantile"], "code_review.vote_quantile")
            if "vote_quantile" in ct
            else base.vote_quantile
        ),
        verdicts=verdicts,
        blocking=blocking,
        drop_verdict=drop_val,
        abstain_verdict=abstain_val,
        review_md=_as_bool(
            ct.get("review_md", base.review_md), "code_review.review_md"
        ),
        pass_reminder=_as_optional_reminder(
            ct, "pass_reminder", "code_review.pass_reminder", base.pass_reminder
        ),
        fail_reminder=_as_optional_reminder(
            ct, "fail_reminder", "code_review.fail_reminder", base.fail_reminder
        ),
    )


def _parse_classifiers(
    raw_tbl: object,
    *,
    label: str,
    load_rules: Callable[
        [tuple[str, ...], str], tuple[str, tuple[ConfigFileDigest, ...]]
    ],
    defaults: Mapping[str, ClassifierSpec] = MappingProxyType({}),
) -> dict[str, ClassifierSpec]:
    classifiers = dict(defaults)
    for cname, cval in _as_table(raw_tbl, f"{label}.classifiers").items():
        _as_str(cname, f"{label}.classifiers key")
        if cname in BUILTIN_PRIVACY_COMMANDS:
            raise ConfigError(
                f"classifiers.{cname}: reserved name; configure [privacy_check] in host.toml"
            )
        where = f"classifiers.{cname}"
        ct = _as_table(cval, where)
        _reject_unknown(ct, {"rules", "question", "choices"}, where)
        base = defaults.get(cname)
        rules_where = f"{where}.rules"
        rules_text, rules_files = (
            load_rules(_as_str_list(ct.get("rules", []), rules_where), rules_where)
            if base is None or "rules" in ct
            else (base.rules_text, base.rules_files)
        )
        classifiers[cname] = ClassifierSpec(
            name=cname,
            question=_as_str(
                ct.get("question", base.question if base else None), f"{where}.question"
            ),
            choices=(
                _parse_choices(ct.get("choices"), f"{where}.choices")
                if base is None or "choices" in ct
                else base.choices
            ),
            rules_text=rules_text,
            rules_files=rules_files,
        )
    return classifiers


def _parse_project_doc(
    doc: dict[str, Any],
    *,
    label: str,
    load_rules: Callable[
        [tuple[str, ...], str], tuple[str, tuple[ConfigFileDigest, ...]]
    ],
    defaults: ProjectConfig,
    config_digest: ConfigFileDigest,
    host_paths: set[Path],
    config_commit: str | None = None,
) -> ProjectConfig:
    _reject_unknown(doc, {"code_review", "classifiers"}, label)
    code_review = (
        _parse_code_review(
            doc["code_review"],
            label=label,
            load_rules=load_rules,
            defaults=defaults.code_review,
        )
        if "code_review" in doc
        else defaults.code_review
    )
    classifiers = _parse_classifiers(
        doc.get("classifiers", {}),
        label=label,
        load_rules=load_rules,
        defaults=defaults.classifiers,
    )
    return ProjectConfig(
        code_review=code_review,
        classifiers=MappingProxyType(classifiers),
        files_read=(config_digest,),
        host_paths=frozenset(host_paths),
        config_commit=config_commit,
    )


def _load_project_config_impl(
    source: Path | ProjectSource,
    *,
    allow_missing_git: bool,
    defaults: ProjectConfig,
) -> ProjectConfig | None:
    host_paths: set[Path] = set()
    if isinstance(source, Path):
        raw, config_digest, real_file = _read_host_file(source, str(source))
        raw_source = source if source.is_absolute() else Path.cwd() / source
        host_paths.add(raw_source)
        host_paths.add(real_file)
        label = str(real_file)

        def _fs_rules(
            entries: tuple[str, ...], where: str
        ) -> tuple[str, tuple[ConfigFileDigest, ...]]:
            text, found, paths = _load_fs_rule_files(real_file.parent, entries, where)
            host_paths.update(paths)
            return text, tuple(found)

        return _parse_project_doc(
            _parse_toml(raw, label),
            label=label,
            load_rules=_fs_rules,
            defaults=defaults,
            config_digest=config_digest,
            host_paths=host_paths,
        )

    rel = source.project_file
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\0" in str(rel):
        raise ConfigError(f"project file path must be relative with no '..': {rel}")
    cfg_sha = (
        resolve_commit(source.git_dir, source.config_ref)
        if source.config_ref is not None
        else source.base_commit
    )
    if source.config_ref is not None and not is_ancestor(
        source.git_dir, cfg_sha, source.base_commit
    ):
        raise RefusalError(
            f"config commit {cfg_sha} is not an ancestor of base {source.base_commit}"
        )
    try:
        raw_opt = read_blob(
            source.git_dir,
            cfg_sha,
            rel.as_posix(),
            MAX_CONFIG_BYTES,
            reject_non_regular=True,
        )
    except (BlobTooLargeError, NonRegularBlobError) as exc:
        raise ConfigError(str(exc)) from exc
    if raw_opt is None:
        if allow_missing_git:
            return None
        raise ConfigError(f"{cfg_sha}:{rel.as_posix()} not found or not a regular file")
    label = f"{cfg_sha}:{rel.as_posix()}"

    def _git_rules(
        entries: tuple[str, ...], where: str
    ) -> tuple[str, tuple[ConfigFileDigest, ...]]:
        text, found = _load_git_rule_files(
            source.git_dir, cfg_sha, rel.parent, entries, where
        )
        return text, tuple(found)

    return _parse_project_doc(
        _parse_toml(raw_opt, label),
        label=label,
        load_rules=_git_rules,
        defaults=defaults,
        config_digest=ConfigFileDigest(rel.as_posix(), _sha256(raw_opt)),
        host_paths=host_paths,
        config_commit=cfg_sha,
    )


def load_project_config(
    source: Path | ProjectSource, *, defaults: ProjectConfig = ProjectConfig()
) -> ProjectConfig:
    """Load content-only agentkit.review.toml from a host file or pinned git base commit."""
    proj = _load_project_config_impl(source, allow_missing_git=False, defaults=defaults)
    assert proj is not None
    return proj


def load_optional_project_config(
    source: Path | ProjectSource, *, defaults: ProjectConfig = ProjectConfig()
) -> ProjectConfig | None:
    """Load optional agentkit.review.toml, returning None only when absent from a git tree."""
    return _load_project_config_impl(source, allow_missing_git=True, defaults=defaults)
