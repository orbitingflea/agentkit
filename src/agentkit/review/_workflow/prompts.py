"""Prompt builders for find-dedupe-vote, classify, and retry feedback."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import PurePosixPath

from agentkit._markdown import render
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
    return render("review/change#bullet", value=commit)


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
        out.append(
            render(
                "review/change#truncated", shown=len(out), total=len(items), noun=noun
            )
        )
    return out


def _commits_truncated(commits: Sequence[str]) -> bool:
    """Return True if _build_change_block would drop or truncate any commit subject."""
    if len(commits) > _LISTED_COMMITS_CAP:
        return True
    used = 0
    for idx, commit in enumerate(commits):
        if len(commit) > _COMMIT_LINE_MAX_CHARS:
            return True
        size = len(render("review/change#bullet", value=commit).encode()) + (
            1 if idx else 0
        )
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
    lines: list[str] = [render("review/change#change"), ""]
    if ws.loader == "git":
        lines.append(render("review/change#git", code=code))
        lines.extend(["", render("review/change#commits"), ""])
        lines.extend(
            _bounded_list(ws.commits, _format_commit, _LISTED_COMMITS_CAP, "commits")
        )
        if commits_mount is not None:
            lines.append(render("review/change#full", path=commits_mount))
        lines.extend(["", render("review/change#changed"), ""])
    else:
        lines.append(render("review/change#directory", code=code))
        lines.extend(["", render("review/change#files"), ""])

    lines.extend(
        _bounded_list(
            ws.changed_paths,
            lambda p: render("review/change#bullet", value=json.dumps(p)),
            _LISTED_PATHS_CAP,
            "paths",
        )
    )

    if ws.attachments:
        att_root = str(ATTACHMENTS_ROOT)
        sorted_atts = sorted(ws.attachments.items())
        for heading, note, items in (
            (
                render("review/change#inspected"),
                (render("review/change#inspect_note", code=code, root=att_root)),
                [(n, mp) for n, mp in sorted_atts if n in ws.inspected_attachments],
            ),
            (
                render("review/change#reference"),
                (render("review/change#reference_note")),
                [(n, mp) for n, mp in sorted_atts if n not in ws.inspected_attachments],
            ),
        ):
            if items:
                lines.extend(["", heading, "", note, ""])
                lines.extend(
                    render(
                        "review/change#attachment",
                        filename=json.dumps(name),
                        path=json.dumps(str(mp)),
                    )
                    for name, mp in items
                )
    return "\n".join(lines)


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
    return render(
        "review/find",
        change=_build_change_block(ws),
        rules=render("review/change#rules", text=rules_text),
    )


def _dedupe_prompt(ws: FrozenWorkspace, items: Sequence[Finding]) -> str:
    return render(
        "review/dedupe",
        change=_build_change_block(ws),
        findings="".join("\n" + _finding_json(f) for f in items),
    )


_DEFAULT_LABELS = CodeReviewSpec()


def _vote_prompt(
    ws: FrozenWorkspace,
    rules_text: str,
    items: Sequence[Finding],
    spec: CodeReviewSpec,
) -> str:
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
        meanings = "\n" + render("review/meanings")
    return render(
        "review/vote",
        change=_build_change_block(ws),
        rules=render("review/change#rules", text=rules_text),
        findings="".join("\n" + _finding_json(f) for f in items),
        allowed=allowed,
        abstain=(
            " " + render("review/change#abstain", verdict=abstain) if abstain else ""
        ),
        meanings=meanings,
    )


def _choices_block(spec: ClassifierSpec) -> str:
    entries = "\n".join(
        render("review/change#choice", name=c.name, meaning=c.meaning)
        for c in spec.choices
    )
    return render("review/change#choices", entries=entries)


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
        parts.append(render("review/change#repository", slug=repo_slug, name=repo_name))
    if spec.rules_text:
        parts.append(render("review/change#rules", text=spec.rules_text))
    parts.append(_choices_block(spec))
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
    reason = last_error[:500]

    def feedback(snippet: str | None = None) -> str:
        quote = ""
        if snippet is not None:
            quote = render("review/retry#quote", snippet=snippet) + "\n"
        return "\n\n" + render("review/retry", reason=reason, quote=quote)

    header = feedback()
    if base_len + len(header.encode("utf-8")) > max_prompt_bytes:
        return base_prompt
    budget = max_prompt_bytes - base_len - len(feedback("").encode("utf-8"))
    if budget <= 0:
        return base_prompt + header
    encoded = last_reply[:_QUOTED_REPLY_CAP].encode("utf-8")
    return base_prompt + feedback(encoded[:budget].decode("utf-8", "ignore"))
