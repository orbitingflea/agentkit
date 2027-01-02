"""Deterministic pre-scan inputs, regex rules, pre-scan verdict, and policy digest helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from agentkit.review import CODE_MOUNT, ClassifyResult, SeatProfile
from agentkit.review._config import (
    BUILTIN_PRIVACY_COMMAND,
    PRIVACY_PASS_CHOICE,
    ClassifierSpec,
    PrivacyMode,
    PrivacyRegexRule,
    SeatChain,
)
from agentkit.review._workflow.flows import _choice_reminder
from agentkit.review._workspace import FrozenWorkspace
from agentkit.review._workspace.tree import walk_tree

_BINARY_PREFIXES = ("GIT binary patch", "Binary files ")
_FILE_START_PREFIXES = ("diff --git ", "diff --cc ", "diff --combined ")
_HUNK_HDR_RE = re.compile(r"^((@{2,}) (.+?) \2)(?: (.*))?$")
_OLD_RANGE_RE = re.compile(r"-(\d+)(?:,(\d+))?")
_NEW_RANGE_RE = re.compile(r"\+(\d+)(?:,(\d+))?")
_GIT_HASH_HDR_RE = re.compile(
    r"^(?:From [0-9a-f]{40}(?:[0-9a-f]{24})? Mon Sep 17 00:00:00 2001"
    r"|commit [0-9a-f]{40}(?:[0-9a-f]{24})?"
    r"|index [0-9a-f,]+[.]{2}[0-9a-f]+(?: [0-7]{6})?)$"
)


def _seat_entry(seat: SeatProfile) -> list[str]:
    return [seat.name, seat.runner, seat.model, seat.effort]


def _seat_slot_entry(slot: SeatChain) -> object:
    if len(slot) == 1:
        return _seat_entry(slot[0])
    return [_seat_entry(seat) for seat in slot]


def privacy_rules_digest(
    spec: ClassifierSpec,
    *,
    secrets_only: bool,
    classifiers: Sequence[SeatChain] = (),
    min_classifiers: int | None = None,
    recheck_classifiers: Sequence[SeatChain] = (),
    min_recheck_classifiers: int | None = None,
    mode: PrivacyMode = "sandbox",
    regex_rules: tuple[PrivacyRegexRule, ...] = (),
    gitleaks: bool = False,
) -> str:
    """Return a deterministic SHA-256 digest of the active privacy-check policy and seats."""
    eff_min = len(classifiers) if min_classifiers is None else min_classifiers
    eff_recheck_min = (
        len(recheck_classifiers)
        if min_recheck_classifiers is None
        else min_recheck_classifiers
    )
    payload: dict[str, object] = {
        "choices": [[c.name, c.meaning] for c in spec.choices],
        "classifiers": [_seat_slot_entry(s) for s in classifiers],
        "min_classifiers": eff_min,
        "min_recheck_classifiers": eff_recheck_min,
        "mode": mode,
        "question": spec.question,
        "recheck_classifiers": [_seat_slot_entry(s) for s in recheck_classifiers],
        "regex_rules": [
            [
                r.name,
                r.regex.pattern,
                r.allow_regex.pattern if r.allow_regex is not None else None,
                r.allow_self_repo,
                r.secrets_only,
            ]
            for r in regex_rules
        ],
        "rules_text": spec.rules_text,
        "secrets_only": secrets_only,
    }
    if max(len(classifiers), len(recheck_classifiers)) > 1:
        order = spec.tie_order
        if order != tuple(c.name for c in spec.choices):
            payload["tie_order"] = order
    if gitleaks:
        payload["gitleaks"] = True
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    h = hashlib.sha256(b"agentkit-review-privacy-rules/5\n")
    h.update(raw)
    return h.hexdigest()


def _parse_hunk_header(line: str) -> tuple[int, list[int], int, str, str] | None:
    match = _HUNK_HDR_RE.match(line)
    if match is None:
        return None
    prefix_len = len(match.group(2)) - 1
    ranges_txt = match.group(3)
    old_rems = [
        int(m.group(2)) if m.group(2) is not None else 1
        for m in _OLD_RANGE_RE.finditer(ranges_txt)
    ]
    new_match = _NEW_RANGE_RE.search(ranges_txt)
    if len(old_rems) != prefix_len or new_match is None:
        return None
    new_rem = int(new_match.group(2)) if new_match.group(2) is not None else 1
    return prefix_len, old_rems, new_rem, match.group(1), match.group(4) or ""


def _diff_path(line: str, prefix: str) -> str:
    return line[4:].partition("\t")[0].strip('"').removeprefix(prefix)


def _parse_diff(
    diff_text: str,
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]], list[str]]:
    """Parse unified/combined diffs with hunk tracking.

    Returns `(added_diff_lines, added_by_path, hunk_by_path, outside_lines)`.
    """
    out: list[str] = []
    added_by_path: dict[str, list[str]] = {}
    hunk_by_path: dict[str, list[str]] = {}
    outside: list[str] = []
    if not diff_text:
        return out, added_by_path, hunk_by_path, outside

    old_path = ""
    cur_path = ""
    cur_hunk_lines: list[str] | None = None
    cur_added_lines: list[str] | None = None
    cur_file_hdr: list[str] = []
    cur_hunk_hdr: str | None = None
    cur_hunk_adds: list[str] = []
    file_emitted = False
    in_hunk = False
    prefix_len = 1
    old_rem = 0
    old_rems: list[int] = []
    new_rem = 0

    def _emit_file_hdr() -> None:
        nonlocal file_emitted
        if not file_emitted and cur_file_hdr:
            out.extend(cur_file_hdr)
            file_emitted = True

    def _flush_hunk() -> None:
        nonlocal cur_hunk_hdr, cur_hunk_adds, in_hunk
        if cur_hunk_adds:
            _emit_file_hdr()
            if cur_hunk_hdr is not None:
                out.append(cur_hunk_hdr)
            out.extend(cur_hunk_adds)
        cur_hunk_hdr = None
        cur_hunk_adds = []
        in_hunk = False

    lines = diff_text.removesuffix("\n").split("\n")
    if "\r" in diff_text:
        lines = [line.removesuffix("\r") for line in lines]

    for line in lines:
        if in_hunk:
            if prefix_len == 1:
                ch = line[0] if line else " "
                if ch == "+":
                    body = line[1:]
                    if cur_hunk_lines is None:
                        cur_hunk_lines = hunk_by_path.setdefault(cur_path, [])
                    cur_hunk_lines.append(body)
                    if cur_added_lines is None:
                        cur_added_lines = added_by_path.setdefault(cur_path, [])
                    cur_added_lines.append(body)
                    cur_hunk_adds.append(line)
                    if new_rem > 0:
                        new_rem -= 1
                    if new_rem == 0 and old_rem == 0:
                        _flush_hunk()
                    continue
                if ch == " " or ch == "-":
                    if cur_hunk_lines is None:
                        cur_hunk_lines = hunk_by_path.setdefault(cur_path, [])
                    cur_hunk_lines.append(line[1:])
                    if ch == " " and new_rem > 0:
                        new_rem -= 1
                    if old_rem > 0:
                        old_rem -= 1
                    if new_rem == 0 and old_rem == 0:
                        _flush_hunk()
                    continue
                if ch == "\\":
                    outside.append(line)
                    continue
                _flush_hunk()
            else:
                if line.startswith("\\"):
                    outside.append(line)
                    continue
                if len(line) >= prefix_len and all(
                    ch in "+- " for ch in line[:prefix_len]
                ):
                    prefix = line[:prefix_len]
                    body = line[prefix_len:]
                    hunk_by_path.setdefault(cur_path, []).append(body)
                    if "-" in prefix:
                        for idx, ch in enumerate(prefix):
                            if ch == "-" and old_rems[idx] > 0:
                                old_rems[idx] -= 1
                    else:
                        if new_rem > 0:
                            new_rem -= 1
                        for idx, ch in enumerate(prefix):
                            if ch == " " and old_rems[idx] > 0:
                                old_rems[idx] -= 1
                        if "+" in prefix:
                            cur_hunk_adds.append(line)
                            added_by_path.setdefault(cur_path, []).append(body)
                    if new_rem == 0 and all(r == 0 for r in old_rems):
                        _flush_hunk()
                    continue
                if line == "":
                    hunk_by_path.setdefault(cur_path, []).append("")
                    if new_rem > 0:
                        new_rem -= 1
                    for idx in range(len(old_rems)):
                        if old_rems[idx] > 0:
                            old_rems[idx] -= 1
                    if new_rem == 0 and all(r == 0 for r in old_rems):
                        _flush_hunk()
                    continue
                _flush_hunk()

        if (parsed_hunk := _parse_hunk_header(line)) is not None:
            _flush_hunk()
            prefix_len, old_rems, new_rem, cur_hunk_hdr, heading = parsed_hunk
            if heading:
                if cur_hunk_lines is None:
                    cur_hunk_lines = hunk_by_path.setdefault(cur_path, [])
                cur_hunk_lines.append(heading)
            if prefix_len == 1:
                old_rem = old_rems[0]
                in_hunk = new_rem > 0 or old_rem > 0
            else:
                in_hunk = new_rem > 0 or any(r > 0 for r in old_rems)
            continue
        if not _GIT_HASH_HDR_RE.match(line):
            outside.append(line)
        if line.startswith(_FILE_START_PREFIXES):
            _flush_hunk()
            cur_file_hdr = [line]
            file_emitted = False
            old_path = ""
            cur_path = ""
            cur_hunk_lines = None
            cur_added_lines = None
        elif line.startswith("--- "):
            parsed = _diff_path(line, "a/")
            old_path = "" if parsed == "/dev/null" else parsed
        elif line.startswith("+++ "):
            (out if file_emitted else cur_file_hdr).append(line)
            parsed = _diff_path(line, "b/")
            cur_path = old_path if parsed == "/dev/null" else parsed
            cur_hunk_lines = None
            cur_added_lines = None
        elif line.startswith(("new file mode ", *_BINARY_PREFIXES)) and cur_file_hdr:
            _flush_hunk()
            _emit_file_hdr()
            out.append(line)
    _flush_hunk()
    return out, added_by_path, hunk_by_path, outside


def extract_added_diff(diff_text: str) -> str:
    """Keep file headers, hunk headers, and added lines for hunks with additions."""
    out, _, _, _ = _parse_diff(diff_text)
    return "\n".join(out)


def _read_text_lf(path: Path) -> str:
    return path.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")


def iter_path_texts(root: Path, prefix: str = "") -> list[tuple[str, str]]:
    """Read UTF-8 text from a file or regular files in a directory in sorted order."""
    if root.is_file():
        label = prefix or root.name
        return [(label, _read_text_lf(root))]
    if not root.is_dir():
        return []
    out: list[tuple[str, str]] = []
    for entry in walk_tree(root):
        if entry.kind == "file":
            rel = entry.rel.as_posix()
            label = f"{prefix}/{rel}" if prefix else rel
            out.append((label, _read_text_lf(entry.path)))
    return out


def _self_repo_tokens(repo_slug: str | None) -> frozenset[str]:
    if not repo_slug:
        return frozenset()
    lowered = repo_slug.lower()
    _, sep, repo_name = lowered.partition("/")
    return (
        frozenset({lowered, repo_name}) if sep and repo_name else frozenset({lowered})
    )


class ScanText(NamedTuple):
    """One text of the checked input, with the scope and path that name it in a pre-scan."""

    scope: str
    path: str
    text: str


def _file_scan_texts(scope: str, rel: str, txt: str) -> list[ScanText]:
    if not rel.lower().endswith((".patch", ".diff")):
        return [ScanText(scope, rel, txt)]
    _, _, hunk_by_path, outside = _parse_diff(txt)
    out: list[ScanText] = []
    if outside:
        out.append(ScanText(scope, rel, "\n".join(outside)))
    out.extend(
        ScanText(scope, path or rel, "\n".join(lines))
        for path, lines in hunk_by_path.items()
    )
    return out


class WorkspaceContent(NamedTuple):
    """Parsed diff or read files of a workspace, shared within one privacy stage."""

    added_diff_lines: list[str]
    added_by_path: dict[str, list[str]]
    code_files: list[tuple[str, str]]
    inspected_attachments: list[tuple[str, list[tuple[str, str]]]]


def read_workspace_content(ws: FrozenWorkspace) -> WorkspaceContent:
    """Parse the git diff or read plain files and inspected attachments once."""
    added_diff_lines: list[str] = []
    added_by_path: dict[str, list[str]] = {}
    code_files: list[tuple[str, str]] = []
    if ws.loader == "git":
        if ws.diff_bytes:
            added_diff_lines, added_by_path, _, _ = _parse_diff(
                ws.diff_bytes.decode("utf-8", "replace")
            )
    else:
        code_files = iter_path_texts(ws.mounts[CODE_MOUNT])
    inspected_attachments = [
        (
            att_name,
            iter_path_texts(ws.mounts[ws.attachments[att_name]], prefix=att_name),
        )
        for att_name in sorted(ws.inspected_attachments)
    ]
    return WorkspaceContent(
        added_diff_lines, added_by_path, code_files, inspected_attachments
    )


def workspace_texts_from_content(
    ws: FrozenWorkspace, content: WorkspaceContent
) -> list[ScanText]:
    """Build pre-scan texts from pre-read workspace content."""
    texts: list[ScanText] = []
    if ws.loader == "git" and ws.commits:
        texts.append(
            ScanText(
                "commit",
                "commits.txt",
                "\n".join(c.partition(" ")[2] for c in ws.commits),
            )
        )
    if ws.changed_paths:
        texts.append(ScanText("path", "paths.txt", "\n".join(ws.changed_paths)))
    if ws.loader == "git":
        texts.extend(
            ScanText("diff", path, "\n".join(lines))
            for path, lines in content.added_by_path.items()
        )
    else:
        for rel, txt in content.code_files:
            texts.extend(_file_scan_texts("file", rel, txt))

    for att_name, att_files in content.inspected_attachments:
        texts.append(ScanText("attachment", "name.txt", att_name))
        for label, txt in att_files:
            texts.extend(_file_scan_texts("attachment", label, txt))
    return texts


def workspace_texts(ws: FrozenWorkspace) -> list[ScanText]:
    """Return the added diff, commit subjects, paths, files, and inspected attachments.

    A patch file is partitioned into its surrounding text and each changed file's hunk lines.
    """
    return workspace_texts_from_content(ws, read_workspace_content(ws))


def scan_texts_regex(
    texts: Sequence[ScanText],
    rules: Sequence[PrivacyRegexRule],
    *,
    repo_slug: str | None = None,
) -> tuple[str, ...]:
    """Return a `scope:rule` hit for each regex rule that matches any scanned text."""
    self_tokens = _self_repo_tokens(repo_slug)
    hits: list[str] = []
    seen: set[str] = set()
    for rule in rules:
        for scope, _, text in texts:
            hit_label = f"{scope}:{rule.name}"
            if hit_label in seen:
                continue
            for match in rule.regex.finditer(text):
                matched = match.group(0)
                if (
                    rule.allow_regex is not None
                    and rule.allow_regex.fullmatch(matched) is not None
                ):
                    continue
                if rule.allow_self_repo and matched.strip().lower() in self_tokens:
                    continue
                seen.add(hit_label)
                hits.append(hit_label)
                break
    return tuple(hits)


def scan_workspace_regex(
    ws: FrozenWorkspace,
    rules: Sequence[PrivacyRegexRule],
    *,
    repo_slug: str | None = None,
) -> tuple[str, ...]:
    """Return a `scope:rule` hit for each regex rule that matches a workspace text."""
    return scan_texts_regex(workspace_texts(ws), rules, repo_slug=repo_slug)


def prescan_result(
    run_id: str,
    spec: ClassifierSpec,
    ws: FrozenWorkspace,
    hits: Mapping[str, Sequence[str]],
) -> ClassifyResult:
    """Build the verdict of the pre-scans that ran, from the `scope:rule` hits of each one."""
    found = {scanner: rules for scanner, rules in hits.items() if rules}
    choice_names = [c.name for c in spec.choices]
    if not found:
        choice = PRIVACY_PASS_CHOICE
        reason = f"No match in pre-scan(s): {', '.join(hits)}"
    else:
        choice = (
            "leak"
            if "leak" in choice_names
            else next(c for c in choice_names if c != PRIVACY_PASS_CHOICE)
        )
        reason = "; ".join(
            f"Matched {scanner} rule(s): {', '.join(rules)}"
            for scanner, rules in found.items()
        )
    return ClassifyResult(
        run_id=run_id,
        command=BUILTIN_PRIVACY_COMMAND,
        input_id=ws.input_id,
        status="ok",
        choice=choice,
        reason=reason,
        ballots=MappingProxyType(dict.fromkeys(found or hits, choice)),
        reminder=_choice_reminder(spec, "ok", choice),
    )
