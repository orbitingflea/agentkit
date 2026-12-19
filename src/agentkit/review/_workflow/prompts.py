"""Prompt builders for find-dedupe-vote, classify, and retry feedback."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import PurePosixPath
from types import MappingProxyType

from agentkit.review import ATTACHMENTS_ROOT, CODE_MOUNT, MAX_PROMPT_BYTES, Finding
from agentkit.review._config import ClassifierSpec, CodeReviewSpec
from agentkit.review._workspace import FrozenWorkspace

_LISTED_COMMITS_CAP = 100
_COMMIT_LINE_MAX_CHARS = 200
_LISTED_PATHS_CAP = 300
_LIST_BYTES_CAP = 16_384
_QUOTED_REPLY_CAP = 4000


def _format_commit(commit: str) -> str:
    if len(commit) > _COMMIT_LINE_MAX_CHARS:
        commit = f"{commit[: _COMMIT_LINE_MAX_CHARS - 3]}..."
    return f"- {commit}"


def _bounded_list(
    items: Sequence[str],
    format_item: Callable[[str], str],
    max_items: int,
    noun: str,
    max_bytes: int = _LIST_BYTES_CAP,
) -> list[str]:
    if not items:
        return ["(none)"]
    out: list[str] = []
    used = 0
    for item in items[:max_items]:
        line = format_item(item)
        size = len(line.encode("utf-8")) + (1 if out else 0)
        if used + size > max_bytes:
            break
        out.append(line)
        used += size
    if len(out) < len(items):
        out.append(f"(Showing first {len(out)} of {len(items)} {noun}.)")
    return out


def _commits_truncated(commits: Sequence[str]) -> bool:
    """Return True if _build_change_block would drop or truncate any commit subject."""
    if len(commits) > _LISTED_COMMITS_CAP:
        return True
    used = 0
    for idx, commit in enumerate(commits):
        if len(commit) > _COMMIT_LINE_MAX_CHARS:
            return True
        size = len(f"- {commit}".encode()) + (1 if idx else 0)
        if used + size > _LIST_BYTES_CAP:
            return True
        used += size
    return False


def _build_change_block(
    ws: FrozenWorkspace,
    *,
    commits_mount: PurePosixPath | None = None,
) -> str:
    code = str(CODE_MOUNT)
    lines: list[str] = ["## The change", ""]
    if ws.loader == "git":
        lines.append(
            f"Your tools are read-only. `{code}` is a git repository. "
            f"`HEAD` holds the base before the change, and the change is staged "
            f"in the index. Run `git -C {code} diff --cached --ignore-submodules=none HEAD` "
            f"to inspect the full diff. Write any file location as `<path>:<line>` "
            f"relative to `{code}`."
        )
        lines.extend(["", "### Commits, oldest first", ""])
        lines.extend(
            _bounded_list(ws.commits, _format_commit, _LISTED_COMMITS_CAP, "commits")
        )
        if commits_mount is not None:
            lines.append(f"Full untruncated commit subjects are at `{commits_mount}`.")
        lines.extend(["", "### Changed files", ""])
    else:
        lines.append(
            f"Your tools are read-only. `{code}` holds a frozen read-only copy "
            f"of the files under review. Write any file location as `<path>:<line>` "
            f"relative to `{code}`."
        )
        lines.extend(["", "### Files", ""])

    lines.extend(
        _bounded_list(
            ws.changed_paths,
            lambda p: f"- {json.dumps(p)}",
            _LISTED_PATHS_CAP,
            "paths",
        )
    )

    if ws.attachments:
        att_root = str(ATTACHMENTS_ROOT)
        sorted_atts = sorted(ws.attachments.items())
        for heading, note, items in (
            (
                "### Inspected attachments",
                (
                    f"Check these paths against Rules alongside `{code}`. "
                    f"Write locations in them as `{att_root}/...:<line>`."
                ),
                [(n, mp) for n, mp in sorted_atts if n in ws.inspected_attachments],
            ),
            (
                "### Reference attachments",
                (
                    "Context only. Do not check these paths against Rules "
                    "unless Rules ask to check them."
                ),
                [(n, mp) for n, mp in sorted_atts if n not in ws.inspected_attachments],
            ),
        ):
            if items:
                lines.extend(["", heading, "", note, ""])
                lines.extend(
                    f"- {json.dumps(name)}: {json.dumps(str(mp))}" for name, mp in items
                )
    return "\n".join(lines)


def _rules_block(rules_text: str) -> str:
    return f"## Rules\n\n{rules_text}"


def _finding_json(item: Finding) -> str:
    return json.dumps(
        {
            "id": item.id,
            "location": item.location,
            "problem": item.problem,
        },
        ensure_ascii=True,
    )


def _find_prompt(ws: FrozenWorkspace, rules_text: str) -> str:
    return "\n\n".join(
        [
            (
                "Review the change below against the instructions under Rules. "
                "Report only problems that break those instructions. "
                "Describe only the problem, and do not suggest a fix."
            ),
            _build_change_block(ws),
            _rules_block(rules_text),
            (
                "## Reply format (JSON only)\n\n"
                "Return a single JSON object with key `issues` (a list, empty when none):\n"
                '{"issues": [{"location": "<path>:<line>", "problem": "..."}]}'
            ),
        ]
    )


def _dedupe_prompt(ws: FrozenWorkspace, items: Sequence[Finding]) -> str:
    lines = ["## Findings", "", *(_finding_json(f) for f in items)]
    return "\n\n".join(
        [
            (
                "Several reviewers checked the change below. Group duplicate findings "
                "so each issue is judged once."
            ),
            _build_change_block(ws),
            "\n".join(lines),
            (
                "## Reply format (JSON only)\n\n"
                "Return a single JSON object with key `duplicates` (empty list if none). "
                "Use each id at most once. Only merge findings reporting the same problem:\n"
                '{"duplicates": [{"keep": "I01", "drop": ["I02"]}]}'
            ),
        ]
    )


_VERDICT_MEANINGS: Mapping[str, str] = MappingProxyType(
    {
        "not_real": "the reported problem does not exist, no legitimate use triggers it, or the rules do not forbid or advise against it. A true claim that code can be simplified is a `nit`, not `not_real`.",
        "pre_existing": "the reported problem is real, and the input includes a base that shows the problem was already present before the change. When those conditions hold, choose `pre_existing` over `nit` and `important`, whatever the severity.",
        "nit": "the reported problem is real and does not qualify as `important`, including a problem that only a rare or extreme legitimate case triggers with harm that can be undone. A true claim that code can be simplified is also a `nit`, even when no use triggers a problem and no rule forbids the current code.",
        "important": "normal use triggers the reported problem, or a rare or extreme legitimate case triggers it with severe harm that cannot be undone, such as corrupted data, leaked private information, or deleted records.",
        "unsure": "you cannot judge the finding, so you cannot choose one of the other verdicts. Choose `unsure` to abstain from the vote.",
    }
)


_DEFAULT_LABELS = CodeReviewSpec()


def _vote_prompt(
    ws: FrozenWorkspace,
    rules_text: str,
    items: Sequence[Finding],
    spec: CodeReviewSpec,
) -> str:
    lines = ["## Findings", "", *(_finding_json(f) for f in items)]
    verdicts, abstain = spec.verdicts, spec.abstain_verdict
    allowed = ", ".join(verdicts)
    # The built-in meanings fit only the default scheme; custom labels take theirs
    # from the project's rules.
    meanings = ""
    if (verdicts, spec.blocking, abstain) == (
        _DEFAULT_LABELS.verdicts,
        _DEFAULT_LABELS.blocking,
        _DEFAULT_LABELS.abstain_verdict,
    ):
        meanings = "".join(f"\n- `{v}`: {m}" for v, m in _VERDICT_MEANINGS.items())
    abstain_line = (
        ""
        if abstain is None
        else f" You may give `{abstain}` when you cannot judge a finding."
        " That ballot is not ranked."
    )
    return "\n\n".join(
        [
            "Judge each deduplicated finding against the instructions under Rules.",
            _build_change_block(ws),
            _rules_block(rules_text),
            "\n".join(lines),
            (
                f"## Reply format (JSON only)\n\n"
                f"Allowed verdicts, ordered mildest to strictest: {allowed}."
                f"{abstain_line}{meanings}\n"
                "Every ballot must include a non-empty `reason` that explains the "
                "verdict.\n"
                "Return one JSON object giving one ballot for every finding id:\n"
                '{"votes": [{"id": "I01", "verdict": "...", "reason": "..."}]}'
            ),
        ]
    )


def _classify_prompt(
    ws: FrozenWorkspace,
    spec: ClassifierSpec,
    *,
    repo_slug: str | None = None,
    commits_mount: PurePosixPath | None = None,
) -> str:
    parts = [spec.question, _build_change_block(ws, commits_mount=commits_mount)]
    if repo_slug is not None:
        _, _, repo_name = repo_slug.partition("/")
        parts.append(
            "### Target repository\n\n"
            f"- Repository: `{repo_slug}`\n"
            f"- Name: `{repo_name}`"
        )
    if spec.rules_text:
        parts.append(_rules_block(spec.rules_text))
    choices_txt = "\n".join(f"- `{c.name}`: {c.meaning}" for c in spec.choices)
    parts.append(
        f"## Allowed choices\n\n{choices_txt}\n\n"
        "## Reply format (JSON only)\n\n"
        'Return one JSON object: {"choice": "<name>", "reason": "..."}'
    )
    return "\n\n".join(parts)


def _with_retry_feedback(
    base_prompt: str,
    last_reply: str | None,
    last_error: str,
    *,
    max_prompt_bytes: int = MAX_PROMPT_BYTES,
) -> str:
    """Append rejection context to a retry without overflowing max_prompt_bytes."""
    if last_reply is None or not last_error:
        return base_prompt
    base_len = len(base_prompt.encode("utf-8"))
    intro = f"\n\n## Previous reply rejected\n\nReason: {last_error[:500]}\n"
    outro = "Please reply again with valid JSON matching the exact schema."
    header = intro + outro
    if base_len + len(header.encode("utf-8")) > max_prompt_bytes:
        return base_prompt
    prefix = f"{intro}Prior reply snippet:\n```\n"
    suffix = f"\n```\n{outro}"
    budget = (
        max_prompt_bytes
        - base_len
        - len(prefix.encode("utf-8"))
        - len(suffix.encode("utf-8"))
    )
    if budget <= 0:
        return base_prompt + header
    encoded = last_reply[:_QUOTED_REPLY_CAP].encode("utf-8")
    snippet = encoded[:budget].decode("utf-8", "ignore")
    return f"{base_prompt}{prefix}{snippet}{suffix}"
