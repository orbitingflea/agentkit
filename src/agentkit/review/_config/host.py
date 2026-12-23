"""Host configuration models, host.toml loading, and boundary overlap checks."""

from __future__ import annotations

import keyword
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeAlias

from agentkit.agent import default_ledger_path
from agentkit.review import (
    BUILT_IN_RUNNERS,
    ConfigError,
    ConfigFileDigest,
    RefusalError,
    RunnerSpec,
    SeatProfile,
)
from agentkit.review._config.pr import PrPublishConfig, _parse_pr_publish
from agentkit.review._config.privacy import (
    PRIVACY_RECHECK_DIR_NAME,
    PrivacyCheckConfig,
    _min_seats,
    _parse_privacy_check,
)
from agentkit.review._config.project import (
    ClassifierSpec,
    CodeReviewSpec,
    ProjectConfig,
    _load_fs_rule_files,
    _parse_classifiers,
    _parse_code_review,
)
from agentkit.review._config.push_gate import PushGateConfig, _parse_push_gate
from agentkit.review._config.values import (
    _as_nonneg_floats,
    _as_optional_reminder,
    _as_pos_float,
    _as_pos_int,
    _as_quantile,
    _as_str,
    _as_str_chain_list,
    _as_str_list,
    _as_table,
    _expand_abs_path,
    _parse_toml,
    _read_host_file,
    _reject_unknown,
    _reject_vote_rule,
)
from agentkit.review._runner import BuiltinHarnessOptions

DEFAULT_HOST_CONFIG = "~/.config/agentkit-review/host.toml"
DEFAULT_RUNS_DB = "~/.local/state/agentkit-review/runs.sqlite"
_RUNNER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True, slots=True)
class HostLimits:
    """Host resource limits and concurrency settings."""

    time_limit_seconds: float = 1800.0
    memory_limit_mb: int = 1024
    max_parallel: int = 4
    max_bytes: int = 536_870_912
    staging_dir: Path = Path("/tmp")
    scratch_dir: Path = Path("/tmp")


SeatChain: TypeAlias = tuple[SeatProfile, ...]


def flatten_seat_chains(chains: Iterable[SeatChain]) -> tuple[SeatProfile, ...]:
    """Flatten ordered seat fallback chains into every referenced SeatProfile."""
    return tuple(seat for chain in chains for seat in chain)


@dataclass(frozen=True, slots=True)
class PanelConfig:
    """Machine-wide reviewer seat panel declared in host.toml."""

    finders: tuple[SeatChain, ...] = ()
    dedupers: SeatChain = ()
    voters: tuple[SeatChain, ...] = ()
    classifiers: tuple[SeatChain, ...] = ()
    vote_quantile: float = 0.5
    min_finders: int | None = None
    min_voters: int | None = None
    min_classifiers: int | None = None


@dataclass(frozen=True, slots=True)
class HostConfig:
    """Machine-level configuration (host.toml): runners, limits, extra rules, and [privacy_check]."""

    runs_database: Path | None
    calls_database: Path | None
    limits: HostLimits
    retry_waits_seconds: tuple[float, ...]
    runners: Mapping[str, RunnerSpec]
    harnesses: Mapping[str, BuiltinHarnessOptions]
    profiles: Mapping[str, SeatProfile]
    panel: PanelConfig
    extra_rules: str = ""
    extra_rules_files: tuple[ConfigFileDigest, ...] = ()
    pass_reminder: str | None = None
    fail_reminder: str | None = None
    code_review: CodeReviewSpec | None = None
    classifiers: Mapping[str, ClassifierSpec] = field(
        default_factory=lambda: MappingProxyType({})
    )
    privacy_check: PrivacyCheckConfig = field(default_factory=PrivacyCheckConfig)
    pr_publish: PrPublishConfig = field(default_factory=PrPublishConfig)
    push_gate: PushGateConfig = field(default_factory=PushGateConfig)
    files_read: tuple[ConfigFileDigest, ...] = ()
    source_paths: frozenset[Path] = field(default_factory=frozenset)

    def owned_paths(self) -> tuple[tuple[str, Path], ...]:
        """Return every (label, path) owned by host configuration."""
        items: list[tuple[str, Path]] = [
            ("host config file", p) for p in sorted(self.source_paths)
        ]
        items.extend(
            (f"custom runner {rname!r} file", spec.file)
            for rname, spec in sorted(self.runners.items())
        )
        items.extend(
            (f"harness {hname!r} auth_file", auth_file)
            for hname, harness in sorted(self.harnesses.items())
            for auth_file in harness.auth_files
        )
        for label, path in (
            ("runs_database", self.runs_database),
            (
                "privacy_recheck_dir",
                (
                    None
                    if self.runs_database is None
                    else self.runs_database.parent / PRIVACY_RECHECK_DIR_NAME
                ),
            ),
            ("calls_database", self.calls_database),
            ("staging_dir", self.limits.staging_dir),
            ("scratch_dir", self.limits.scratch_dir),
        ):
            if path is not None:
                items.append((label, path))
        return tuple(items)


def _path_or_off(
    tbl: Mapping[str, Any], key: str, default: str | None, where: str
) -> Path | None:
    if key in tbl:
        val = tbl[key]
        if val is False:
            return None
        if isinstance(val, str):
            return _expand_abs_path(val, f"{where}.{key}")
        raise ConfigError(f"{where}.{key}: expected path string or false")
    if default is not None:
        return _expand_abs_path(default, f"{where}.{key}")
    if os.environ.get("HOME") == "":
        raise ConfigError(f"{where}.{key}: HOME is empty; cannot locate default ledger")
    try:
        path = default_ledger_path()
    except RuntimeError as exc:
        raise ConfigError(
            f"{where}.{key}: cannot locate default ledger: {exc}"
        ) from exc
    if not path.is_absolute():
        raise ConfigError(f"{where}.{key}: must be an absolute path: {path}")
    return path


def load_host_config(path: Path) -> HostConfig:
    """Load and validate host.toml from a host file path."""
    raw, digest, real = _read_host_file(path, str(path))
    label = str(real)
    host_dir = real.parent
    source_paths: set[Path] = {real}
    doc = _parse_toml(raw, label)

    _reject_unknown(
        doc,
        {
            "runs_database",
            "calls_database",
            "limits",
            "retries",
            "runners",
            "harnesses",
            "profiles",
            "panel",
            "extra_rules",
            "pass_reminder",
            "fail_reminder",
            "code_review",
            "classifiers",
            "privacy_check",
            "pr_publish",
            "push_gate",
        },
        label,
    )
    runs_db = _path_or_off(doc, "runs_database", DEFAULT_RUNS_DB, label)
    calls_db = _path_or_off(doc, "calls_database", None, label)

    lim_tbl = _as_table(doc.get("limits", {}), f"{label}.limits")
    _reject_unknown(
        lim_tbl,
        {
            "time_limit_seconds",
            "memory_limit_mb",
            "max_parallel",
            "max_bytes",
            "staging_dir",
            "scratch_dir",
        },
        f"{label}.limits",
    )
    limits = HostLimits(
        time_limit_seconds=_as_pos_float(
            lim_tbl.get("time_limit_seconds", 1800.0), "limits.time_limit_seconds"
        ),
        memory_limit_mb=_as_pos_int(
            lim_tbl.get("memory_limit_mb", 1024), "limits.memory_limit_mb"
        ),
        max_parallel=_as_pos_int(lim_tbl.get("max_parallel", 4), "limits.max_parallel"),
        max_bytes=_as_pos_int(
            lim_tbl.get("max_bytes", 536_870_912), "limits.max_bytes"
        ),
        staging_dir=_expand_abs_path(
            _as_str(lim_tbl.get("staging_dir", "/tmp"), "limits.staging_dir"),
            "limits.staging_dir",
        ),
        scratch_dir=_expand_abs_path(
            _as_str(lim_tbl.get("scratch_dir", "/tmp"), "limits.scratch_dir"),
            "limits.scratch_dir",
        ),
    )

    ret_tbl = _as_table(doc.get("retries", {}), f"{label}.retries")
    _reject_unknown(ret_tbl, {"waits_seconds"}, f"{label}.retries")
    waits = _as_nonneg_floats(
        ret_tbl.get("waits_seconds", [30.0, 60.0]), "retries.waits_seconds"
    )

    runners: dict[str, RunnerSpec] = {}
    for name, raw_spec in _as_table(doc.get("runners", {}), f"{label}.runners").items():
        if not _RUNNER_NAME_RE.fullmatch(name) or name in BUILT_IN_RUNNERS:
            raise ConfigError(f"runners.{name}: invalid or shadows built-in runner")
        st = _as_table(raw_spec, f"runners.{name}")
        _reject_unknown(st, {"file", "func"}, f"runners.{name}")
        r_file = _expand_abs_path(
            _as_str(st.get("file"), f"runners.{name}.file"), f"runners.{name}.file"
        )
        if r_file.suffix != ".py":
            raise ConfigError(f"runners.{name}.file: must be a .py file")
        func = _as_str(st.get("func"), f"runners.{name}.func")
        if not func.isidentifier() or keyword.iskeyword(func):
            raise ConfigError(f"runners.{name}.func: must be a Python identifier")
        runners[name] = RunnerSpec(file=r_file, func=func)

    harnesses: dict[str, BuiltinHarnessOptions] = {}
    for name, raw_h in _as_table(
        doc.get("harnesses", {}), f"{label}.harnesses"
    ).items():
        if name not in BUILT_IN_RUNNERS:
            raise ConfigError(
                f"harnesses.{name}: must be one of {sorted(BUILT_IN_RUNNERS)}"
            )
        ht = _as_table(raw_h, f"harnesses.{name}")
        _reject_unknown(
            ht, {"pass_env", "secret_env", "auth_files"}, f"harnesses.{name}"
        )
        pass_env = _as_str_list(ht.get("pass_env", []), f"harnesses.{name}.pass_env")
        secret_env = _as_str_list(
            ht.get("secret_env", []), f"harnesses.{name}.secret_env"
        )
        auth_raw = _as_str_list(
            ht.get("auth_files", []), f"harnesses.{name}.auth_files"
        )
        auth_paths = tuple(
            _expand_abs_path(p, f"harnesses.{name}.auth_files[{i}]")
            for i, p in enumerate(auth_raw)
        )
        harnesses[name] = BuiltinHarnessOptions(pass_env, secret_env, auth_paths)

    known_runners = BUILT_IN_RUNNERS | set(runners)
    profiles: dict[str, SeatProfile] = {}
    for name, raw_p in _as_table(doc.get("profiles", {}), f"{label}.profiles").items():
        pt = _as_table(raw_p, f"profiles.{name}")
        _reject_unknown(pt, {"runner", "model", "effort"}, f"profiles.{name}")
        rname = _as_str(pt.get("runner"), f"profiles.{name}.runner")
        if rname not in known_runners:
            raise ConfigError(f"profiles.{name}.runner: unknown runner {rname!r}")
        profiles[name] = SeatProfile(
            name=name,
            runner=rname,
            model=_as_str(pt.get("model"), f"profiles.{name}.model"),
            effort=_as_str(pt.get("effort", "high"), f"profiles.{name}.effort"),
        )

    panel_tbl = _as_table(doc.get("panel", {}), f"{label}.panel")
    _reject_vote_rule(panel_tbl, "panel")
    _reject_unknown(
        panel_tbl,
        {
            "finders",
            "deduper",
            "dedupers",
            "voters",
            "classifier",
            "classifiers",
            "vote_quantile",
            "min_finders",
            "min_voters",
            "min_classifiers",
        },
        f"{label}.panel",
    )

    def _pick(pname: str, where: str) -> SeatProfile:
        if pname not in profiles:
            raise ConfigError(f"{where}: unknown profile {pname!r}")
        return profiles[pname]

    def _pick_list(
        tbl: Mapping[str, Any], key: str, prefix: str, *, non_empty: bool = False
    ) -> tuple[SeatProfile, ...]:
        raw = tbl[key] if non_empty else tbl.get(key, [])
        names = _as_str_list(raw, f"{prefix}.{key}", non_empty=non_empty)
        return tuple(_pick(n, f"{prefix}.{key}[{i}]") for i, n in enumerate(names))

    def _pick_one_or_many(
        tbl: Mapping[str, Any], singular: str, plural: str, prefix: str
    ) -> tuple[SeatProfile, ...]:
        if singular in tbl and plural in tbl:
            raise ConfigError(
                f"{prefix}: specify either {singular} or {plural}, not both"
            )
        if plural in tbl:
            return _pick_list(tbl, plural, prefix, non_empty=True)
        if singular in tbl:
            where = f"{prefix}.{singular}"
            return (_pick(_as_str(tbl[singular], where), where),)
        return ()

    def _pick_chain_list(
        tbl: Mapping[str, Any], key: str, prefix: str, *, non_empty: bool = False
    ) -> tuple[SeatChain, ...]:
        raw = tbl[key] if non_empty else tbl.get(key, [])
        raw_chains = _as_str_chain_list(raw, f"{prefix}.{key}", non_empty=non_empty)
        result: list[SeatChain] = []
        for i, names in enumerate(raw_chains):
            if len(names) == 1 and isinstance(raw[i], str):
                result.append((_pick(names[0], f"{prefix}.{key}[{i}]"),))
            else:
                result.append(
                    tuple(
                        _pick(n, f"{prefix}.{key}[{i}][{j}]")
                        for j, n in enumerate(names)
                    )
                )
        return tuple(result)

    def _pick_one_or_many_chains(
        tbl: Mapping[str, Any], singular: str, plural: str, prefix: str
    ) -> tuple[SeatChain, ...]:
        if singular in tbl and plural in tbl:
            raise ConfigError(
                f"{prefix}: specify either {singular} or {plural}, not both"
            )
        if plural in tbl:
            return _pick_chain_list(tbl, plural, prefix, non_empty=True)
        if singular in tbl:
            where = f"{prefix}.{singular}"
            return ((_pick(_as_str(tbl[singular], where), where),),)
        return ()

    finders = _pick_chain_list(panel_tbl, "finders", "panel")
    dedupers = _pick_one_or_many(panel_tbl, "deduper", "dedupers", "panel")
    voters = _pick_chain_list(panel_tbl, "voters", "panel")
    classifiers = _pick_one_or_many_chains(
        panel_tbl, "classifier", "classifiers", "panel"
    )
    panel = PanelConfig(
        finders=finders,
        dedupers=dedupers,
        voters=voters,
        classifiers=classifiers,
        vote_quantile=_as_quantile(
            panel_tbl.get("vote_quantile", 0.5), "panel.vote_quantile"
        ),
        min_finders=_min_seats(
            panel_tbl, "min_finders", "finders", len(finders), "panel"
        ),
        min_voters=_min_seats(panel_tbl, "min_voters", "voters", len(voters), "panel"),
        min_classifiers=_min_seats(
            panel_tbl, "min_classifiers", "classifiers", len(classifiers), "panel"
        ),
    )

    extra_rules_text, extra_rules_files, extra_paths = _load_fs_rule_files(
        host_dir,
        _as_str_list(doc.get("extra_rules", []), f"{label}.extra_rules"),
        f"{label}.extra_rules",
        allow_abs=True,
    )
    source_paths.update(extra_paths)

    def _host_rules(
        entries: tuple[str, ...], where: str
    ) -> tuple[str, tuple[ConfigFileDigest, ...]]:
        text, found, paths = _load_fs_rule_files(
            host_dir, entries, where, allow_abs=True
        )
        source_paths.update(paths)
        return text, tuple(found)

    host_code_review = (
        _parse_code_review(doc["code_review"], label=label, load_rules=_host_rules)
        if "code_review" in doc
        else None
    )
    host_classifiers = _parse_classifiers(
        doc.get("classifiers", {}), label=label, load_rules=_host_rules
    )

    privacy_cfg = (
        _parse_privacy_check(
            doc["privacy_check"],
            pwhere=f"{label}.privacy_check",
            host_dir=host_dir,
            panel_classifier_count=len(panel.classifiers),
            pick_one_or_many=_pick_one_or_many_chains,
            source_paths=source_paths,
        )
        if "privacy_check" in doc
        else PrivacyCheckConfig()
    )

    pr_publish_cfg = (
        _parse_pr_publish(
            doc["pr_publish"],
            where=f"{label}.pr_publish",
            pick_one_or_many=_pick_one_or_many,
        )
        if "pr_publish" in doc
        else PrPublishConfig()
    )

    push_gate_cfg = (
        _parse_push_gate(
            doc["push_gate"],
            where=f"{label}.push_gate",
            host_classifiers=host_classifiers,
            has_runs_database=runs_db is not None,
        )
        if "push_gate" in doc
        else PushGateConfig()
    )

    return HostConfig(
        runs_database=runs_db,
        calls_database=calls_db,
        limits=limits,
        retry_waits_seconds=waits,
        runners=MappingProxyType(runners),
        harnesses=MappingProxyType(harnesses),
        profiles=MappingProxyType(profiles),
        panel=panel,
        extra_rules=extra_rules_text,
        extra_rules_files=tuple(extra_rules_files),
        pass_reminder=_as_optional_reminder(
            doc, "pass_reminder", f"{label}.pass_reminder"
        ),
        fail_reminder=_as_optional_reminder(
            doc, "fail_reminder", f"{label}.fail_reminder"
        ),
        code_review=host_code_review,
        classifiers=MappingProxyType(host_classifiers),
        privacy_check=privacy_cfg,
        pr_publish=pr_publish_cfg,
        push_gate=push_gate_cfg,
        files_read=(digest,),
        source_paths=frozenset(source_paths),
    )


def check_boundaries(
    host: HostConfig,
    project: ProjectConfig | None,
    input_roots: Iterable[Path],
    *,
    allowed_snapshot_dir: Path | None = None,
) -> None:
    """Refuse if any host-owned or project-override path lies under any input root."""
    roots = tuple(Path(os.path.realpath(r)) for r in input_roots)
    real_allowed = (
        None
        if allowed_snapshot_dir is None
        else Path(os.path.realpath(allowed_snapshot_dir))
    )
    owned = list(host.owned_paths())
    if project is not None:
        owned.extend(("project config file", p) for p in sorted(project.host_paths))
    for label, path in owned:
        rp = Path(os.path.realpath(path))
        for root in roots:
            if label == "privacy_recheck_dir":
                if real_allowed is not None and (
                    root == real_allowed or root.is_relative_to(real_allowed)
                ):
                    continue
                if rp == root or rp.is_relative_to(root) or root.is_relative_to(rp):
                    raise RefusalError(f"{label} {path} overlaps input root {root}")
            elif rp == root or rp.is_relative_to(root):
                raise RefusalError(f"{label} {path} lies under input root {root}")
