"""Host config.json and module switch diagnostics for agentkit doctor."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

from agentkit._doctor._types import DoctorCheck
from agentkit.modules import MODULES, WINDOWS_MODULES

_MISSING = object()
_KNOWN_CONFIG_KEYS = frozenset(
    {"sources", "modules", "disabledHooks", "modelMaxInputTokens", "transcriptArchive"}
)
_KNOWN_ARCHIVE_KEYS = frozenset(
    {"dir", "index", "packDir", "cacheDir", "cacheMaxBytes"}
)


def _expand_home_path(raw: str, home: Path, *, is_windows: bool) -> Path | None:
    if "\0" in raw or not raw:
        return None
    if raw == "~":
        return home
    if raw.startswith("~/") or (is_windows and raw.startswith("~\\")):
        rest = raw[2:]
        if rest.startswith("/") or (is_windows and rest.startswith("\\")):
            return None
        return home / rest
    path = Path(raw)
    return path if path.is_absolute() else None


def _is_hook_name(value: str) -> bool:
    return (
        bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and not value.endswith(".json")
    )


def _validate_modules(
    raw: object,
) -> tuple[frozenset[str], list[str]]:
    if raw is _MISSING:
        return frozenset(MODULES), []
    if not isinstance(raw, dict):
        return frozenset(MODULES), ['"modules" must be an object of boolean switches']
    errors: list[str] = []
    switches: dict[str, bool] = {}
    for name, value in raw.items():
        if name not in MODULES or not isinstance(value, bool):
            errors.append(f"invalid module switch {name!r}")
        else:
            switches[name] = value
    active = frozenset(name for name in MODULES if switches.get(name, True))
    return active, errors


def _validate_sources(
    raw: object, home: Path, *, is_windows: bool
) -> tuple[int, list[str]]:
    if raw is _MISSING:
        return 0, []
    if not isinstance(raw, list):
        return 0, ['"sources" must be a list of folder paths']
    errors: list[str] = []
    seen: dict[str, str] = {}
    managed_roots = {
        os.path.realpath(home / ".agents"),
        os.path.realpath(home / ".agentkit"),
    }
    managed_children = {
        os.path.realpath(home / ".agents" / "skills"),
        os.path.realpath(home / ".agents" / "AGENTS.md"),
        os.path.realpath(home / ".agentkit" / "hooks"),
    }
    valid_count = 0
    for item in raw:
        if not isinstance(item, str) or not item:
            errors.append('each entry of "sources" must be an absolute path or ~/...')
            continue
        expanded = _expand_home_path(item, home, is_windows=is_windows)
        if expanded is None:
            errors.append(f"source {item!r} must be an absolute path or ~/...")
            continue
        try:
            if not expanded.exists():
                errors.append(f"source folder does not exist: {expanded}")
                continue
            if not expanded.is_dir():
                errors.append(f"source is not a folder: {expanded}")
                continue
            real = os.path.realpath(expanded)
        except OSError as exc:
            errors.append(f"cannot read source {expanded}: {exc}")
            continue
        if (
            real in managed_roots
            or os.path.realpath(expanded / "skills") in managed_children
            or os.path.realpath(expanded / "AGENTS.md") in managed_children
            or os.path.realpath(expanded / "hooks") in managed_children
        ):
            errors.append(
                f"source must not be or point into ~/.agents or ~/.agentkit: {expanded}"
            )
            continue
        if real in seen:
            errors.append(f"duplicate source {expanded} (same folder as {seen[real]})")
            continue
        seen[real] = str(expanded)
        valid_count += 1
    return valid_count, errors


def _validate_disabled_hooks(raw: object) -> tuple[int, list[str]]:
    if raw is _MISSING:
        return 0, []
    if not isinstance(raw, list):
        return 0, ['"disabledHooks" must be a list of hook names']
    errors: list[str] = []
    valid: set[str] = set()
    for item in raw:
        if isinstance(item, str) and _is_hook_name(item):
            valid.add(item)
            continue
        suffix_hint = (
            " (omit .json)" if isinstance(item, str) and item.endswith(".json") else ""
        )
        errors.append(f"invalid disabled hook name {item!r}{suffix_hint}")
    return len(valid), errors


def _validate_token_limits(raw: object) -> list[str]:
    if raw is _MISSING:
        return []
    if not isinstance(raw, dict):
        return ['"modelMaxInputTokens" must be a JSON object']
    errors: list[str] = []
    for pattern, value in raw.items():
        if not isinstance(pattern, str) or not pattern:
            errors.append(
                f"modelMaxInputTokens key {pattern!r} must be a non-empty string"
            )
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < 2**63
        ):
            errors.append(
                f"modelMaxInputTokens[{pattern!r}] must be an integer in [0, 2^63)"
            )
    return errors


def _validate_archive(
    raw: object, home: Path, *, is_windows: bool
) -> tuple[list[str], list[str]]:
    if raw is _MISSING:
        return [], []
    if not isinstance(raw, dict):
        return ['"transcriptArchive" must be a JSON object'], []
    errors: list[str] = []
    warnings: list[str] = []
    for key in sorted(raw):
        if key not in _KNOWN_ARCHIVE_KEYS:
            errors.append(f'transcriptArchive has unknown key "{key}"')
    for field_name in ("dir", "index", "packDir", "cacheDir"):
        if field_name not in raw:
            continue
        val = raw[field_name]
        if not isinstance(val, str) or "\0" in val or not val.strip():
            errors.append(f"transcriptArchive.{field_name} must be a non-empty string")
            continue
        trimmed = val.strip()
        if trimmed == "~":
            resolved = home
        elif trimmed.startswith("~/") or (is_windows and trimmed.startswith("~\\")):
            resolved = home / trimmed[2:]
        else:
            resolved = Path(trimmed)
        if field_name == "cacheDir" and not resolved.is_absolute():
            errors.append("transcriptArchive.cacheDir must be an absolute path")
            continue
        if field_name in {"dir", "index", "packDir"}:
            try:
                exists = resolved.exists()
                wrong_kind = exists and (
                    not resolved.is_file()
                    if field_name == "index"
                    else not resolved.is_dir()
                )
            except OSError as exc:
                warnings.append(
                    f"cannot inspect transcriptArchive.{field_name} ({resolved}): {exc}"
                )
                continue
            if not exists:
                warnings.append(
                    f"transcriptArchive.{field_name} does not exist: {resolved}"
                )
            elif wrong_kind:
                expected_kind = "file" if field_name == "index" else "directory"
                errors.append(
                    f"transcriptArchive.{field_name} must be a {expected_kind}: {resolved}"
                )
    if "cacheMaxBytes" in raw:
        max_bytes = raw["cacheMaxBytes"]
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            errors.append("transcriptArchive.cacheMaxBytes must be a positive integer")
    return errors, warnings


def _module_check(active: frozenset[str], *, is_windows: bool) -> DoctorCheck:
    total = len(MODULES)
    disabled = sorted(set(MODULES) - active)
    if is_windows:
        usable = sorted(active & WINDOWS_MODULES)
        summary = f"{len(usable)}/{len(WINDOWS_MODULES)} Windows-supported enabled ({', '.join(usable) or 'none'})"
    elif not disabled:
        summary = f"all {total} enabled"
    else:
        summary = f"{len(active)}/{total} enabled (disabled: {', '.join(disabled)})"
    return DoctorCheck("config", "modules", "ok", summary)


def check_config(
    home: Path, *, is_windows: bool
) -> tuple[list[DoctorCheck], frozenset[str]]:
    """Validate <home>/.agentkit/config.json and return config checks plus active modules."""
    all_modules = frozenset(MODULES)
    if not home.is_dir():
        return (
            [
                DoctorCheck(
                    "config",
                    "home",
                    "error",
                    f"home directory does not exist: {home}",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )
    config_file = home / ".agentkit" / "config.json"
    try:
        link_stat = os.lstat(config_file)
    except FileNotFoundError:
        return (
            [
                DoctorCheck("config", "config.json", "ok", "absent (using defaults)"),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )
    except OSError as exc:
        return (
            [
                DoctorCheck(
                    "config",
                    "config.json",
                    "error",
                    f"cannot inspect {config_file}: {exc}",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )
    try:
        target_stat = (
            os.stat(config_file) if stat.S_ISLNK(link_stat.st_mode) else link_stat
        )
    except FileNotFoundError:
        return (
            [
                DoctorCheck(
                    "config",
                    "config.json",
                    "error",
                    f"{config_file} is a broken symbolic link",
                    hint="fix or remove the dangling symlink",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )
    except OSError as exc:
        return (
            [
                DoctorCheck(
                    "config",
                    "config.json",
                    "error",
                    f"cannot inspect {config_file}: {exc}",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )
    if not stat.S_ISREG(target_stat.st_mode):
        return (
            [
                DoctorCheck(
                    "config",
                    "config.json",
                    "error",
                    f"{config_file} is not a regular file",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )
    try:
        raw_text = config_file.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return (
            [
                DoctorCheck(
                    "config",
                    "config.json",
                    "error",
                    f"cannot read {config_file}: {exc}",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )

    try:
        parsed: Any = json.loads(raw_text)
    except (ValueError, RecursionError) as exc:
        return (
            [
                DoctorCheck(
                    "config",
                    "config.json",
                    "error",
                    f"invalid JSON in {config_file}: {exc}",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )

    if not isinstance(parsed, dict):
        return (
            [
                DoctorCheck(
                    "config",
                    "config.json",
                    "error",
                    f"{config_file} must contain a JSON object",
                ),
                _module_check(all_modules, is_windows=is_windows),
            ],
            all_modules,
        )

    errors = [
        f'unknown key "{key}"'
        for key in sorted(parsed)
        if key not in _KNOWN_CONFIG_KEYS
    ]
    active, mod_errors = _validate_modules(parsed.get("modules", _MISSING))
    errors.extend(mod_errors)
    source_count, src_errors = _validate_sources(
        parsed.get("sources", _MISSING), home, is_windows=is_windows
    )
    errors.extend(src_errors)
    disabled_hook_count, hook_errors = _validate_disabled_hooks(
        parsed.get("disabledHooks", _MISSING)
    )
    errors.extend(hook_errors)
    errors.extend(_validate_token_limits(parsed.get("modelMaxInputTokens", _MISSING)))
    archive_errors, archive_warnings = _validate_archive(
        parsed.get("transcriptArchive", _MISSING), home, is_windows=is_windows
    )
    errors.extend(archive_errors)

    if errors:
        cfg_check = DoctorCheck(
            "config",
            "config.json",
            "error",
            f"{len(errors)} config problem(s) in {config_file}",
            detail=tuple(errors + archive_warnings),
        )
    elif archive_warnings:
        cfg_check = DoctorCheck(
            "config",
            "config.json",
            "warn",
            f"valid schema with {len(archive_warnings)} path warning(s)",
            detail=tuple(archive_warnings),
        )
    else:
        cfg_check = DoctorCheck(
            "config",
            "config.json",
            "ok",
            f"valid ({source_count} source(s), {disabled_hook_count} disabled hook(s))",
        )
    return [cfg_check, _module_check(active, is_windows=is_windows)], active
