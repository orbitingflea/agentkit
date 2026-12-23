"""Deterministic regex pre-scan, added-diff extraction, and policy digest helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

from agentkit.review import CODE_MOUNT, ClassifyResult, SeatProfile
from agentkit.review._config import (
    BUILTIN_PRIVACY_COMMAND,
    PRIVACY_PASS_CHOICE,
    ClassifierSpec,
    PrivacyMode,
    PrivacyRegexRule,
    SeatChain,
)
from agentkit.review._workspace import FrozenWorkspace
from agentkit.review._workspace.tree import walk_tree

_BINARY_PREFIXES = ("GIT binary patch", "Binary files ")
_FILE_START_PREFIXES = ("diff --git ", "diff --cc ", "diff --combined ")
_HUNK_HDR_RE = re.compile(r"^(@{2,}) (.+?) \1(?: |$)")
_OLD_RANGE_RE = re.compile(r"-(\d+)(?:,(\d+))?")
_NEW_RANGE_RE = re.compile(r"\+(\d+)(?:,(\d+))?")


def _seat_entry(seat: SeatProfile) -> list[str]:
    return [seat.name, seat.runner, seat.model, seat.effort]


def _seat_slot_entry(slot: SeatProfile | SeatChain) -> object:
    if isinstance(slot, SeatProfile):
        return _seat_entry(slot)
    if len(slot) == 1:
        return _seat_entry(slot[0])
    return [_seat_entry(seat) for seat in slot]


def privacy_rules_digest(
    spec: ClassifierSpec,
    *,
    secrets_only: bool,
    classifiers: Sequence[SeatProfile | SeatChain] = (),
    min_classifiers: int | None = None,
    recheck_classifiers: Sequence[SeatProfile | SeatChain] = (),
    min_recheck_classifiers: int | None = None,
    mode: PrivacyMode = "sandbox",
    regex_rules: tuple[PrivacyRegexRule, ...] = (),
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
            [r.name, r.pattern, r.allow, r.allow_self_repo, r.secrets_only]
            for r in regex_rules
        ],
        "rules_text": spec.rules_text,
        "secrets_only": secrets_only,
    }
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    h = hashlib.sha256(b"agentkit-review-privacy-rules/4\n")
    h.update(raw)
    return h.hexdigest()


def _parse_hunk_header(line: str) -> tuple[int, list[int], int] | None:
    match = _HUNK_HDR_RE.match(line)
    if match is None:
        return None
    prefix_len = len(match.group(1)) - 1
    ranges_txt = match.group(2)
    old_rems = [
        int(m.group(2)) if m.group(2) is not None else 1
        for m in _OLD_RANGE_RE.finditer(ranges_txt)
    ]
    new_match = _NEW_RANGE_RE.search(ranges_txt)
    if len(old_rems) != prefix_len or new_match is None:
        return None
    new_rem = int(new_match.group(2)) if new_match.group(2) is not None else 1
    return prefix_len, old_rems, new_rem


def _iter_added_diff(diff_text: str) -> tuple[list[str], list[str]]:
    """Parse unified/combined diffs with hunk tracking; return (filtered_diff_lines, added_contents)."""
    out: list[str] = []
    added_contents: list[str] = []
    cur_file_hdr: list[str] = []
    cur_hunk_hdr: str | None = None
    cur_hunk_adds: list[str] = []
    file_emitted = False
    in_hunk = False
    prefix_len = 1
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

    lines = diff_text.removesuffix("\n").split("\n") if diff_text else []
    for raw_line in lines:
        line = raw_line.removesuffix("\r")
        if in_hunk:
            if line.startswith("\\"):
                continue
            if (
                len(line) >= prefix_len
                and all(ch in "+- " for ch in line[:prefix_len])
                and not line.startswith(_FILE_START_PREFIXES)
                and not line.startswith("@@")
            ):
                prefix = line[:prefix_len]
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
                        added_contents.append(line[prefix_len:])
                if new_rem == 0 and all(r == 0 for r in old_rems):
                    _flush_hunk()
                continue
            if line == "":
                if new_rem > 0:
                    new_rem -= 1
                for idx in range(len(old_rems)):
                    if old_rems[idx] > 0:
                        old_rems[idx] -= 1
                if new_rem == 0 and all(r == 0 for r in old_rems):
                    _flush_hunk()
                continue
            _flush_hunk()

        if line.startswith(_FILE_START_PREFIXES):
            _flush_hunk()
            cur_file_hdr = [line]
            file_emitted = False
        elif line.startswith("+++ "):
            cur_file_hdr.append(line)
        elif (parsed_hunk := _parse_hunk_header(line)) is not None:
            _flush_hunk()
            cur_hunk_hdr = line
            prefix_len, old_rems, new_rem = parsed_hunk
            in_hunk = new_rem > 0 or any(r > 0 for r in old_rems)
        elif line.startswith(("new file mode ", *_BINARY_PREFIXES)) and cur_file_hdr:
            _flush_hunk()
            _emit_file_hdr()
            out.append(line)
    _flush_hunk()
    return out, added_contents


def extract_added_diff(diff_text: str) -> str:
    """Keep file headers, hunk headers, and added lines for hunks with additions."""
    out, _ = _iter_added_diff(diff_text)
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


def scan_workspace_regex(
    ws: FrozenWorkspace,
    rules: Sequence[PrivacyRegexRule],
    *,
    repo_slug: str | None = None,
) -> tuple[str, ...]:
    """Deterministically scan added diff, commits, paths, files, and inspected attachments."""
    if not rules:
        return ()
    self_tokens = _self_repo_tokens(repo_slug)
    scopes: list[tuple[str, str]] = []
    if ws.loader == "git":
        if ws.commits:
            scopes.append(("commit", "\n".join(ws.commits)))
        if ws.changed_paths:
            scopes.append(("path", "\n".join(ws.changed_paths)))
        if ws.diff_bytes:
            diff_text = ws.diff_bytes.decode("utf-8", "replace")
            _, added_lines = _iter_added_diff(diff_text)
            if added_lines:
                scopes.append(("diff", "\n".join(added_lines)))
    else:
        if ws.changed_paths:
            scopes.append(("path", "\n".join(ws.changed_paths)))
        file_texts = iter_path_texts(ws.mounts[CODE_MOUNT])
        if file_texts:
            scopes.append(("file", "\n".join(txt for _, txt in file_texts)))
            for rel, txt in file_texts:
                if rel.lower().endswith((".patch", ".diff")):
                    _, added_lines = _iter_added_diff(txt)
                    if added_lines:
                        scopes.append(("file", "\n".join(added_lines)))

    for att_name in sorted(ws.inspected_attachments):
        mount = ws.attachments.get(att_name)
        if mount is None:
            continue
        scopes.append(("attachment", att_name))
        att_texts = iter_path_texts(ws.mounts[mount], prefix=att_name)
        if att_texts:
            scopes.append(("attachment", "\n".join(txt for _, txt in att_texts)))

    hits: list[str] = []
    seen: set[str] = set()
    for rule in rules:
        for scope, text in scopes:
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


def regex_block_result(
    run_id: str,
    spec: ClassifierSpec,
    ws: FrozenWorkspace,
    hits: Sequence[str],
) -> ClassifyResult:
    """Build a fail-closed ClassifyResult for deterministic regex pre-scan matches."""
    choice_names = [c.name for c in spec.choices]
    block_choice = (
        "leak"
        if "leak" in choice_names
        else next(c for c in choice_names if c != PRIVACY_PASS_CHOICE)
    )
    reminder = next(
        (c.reminder or None for c in spec.choices if c.name == block_choice), None
    )
    return ClassifyResult(
        run_id=run_id,
        command=BUILTIN_PRIVACY_COMMAND,
        input_id=ws.input_id,
        status="ok",
        choice=block_choice,
        reason=f"Matched configured privacy regex rule(s): {', '.join(hits)}",
        ballots=MappingProxyType({"regex": block_choice}),
        reminder=reminder,
    )
