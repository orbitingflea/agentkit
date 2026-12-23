"""Inlined single-turn privacy classification with strong-model sandbox fallback."""

from __future__ import annotations

import contextlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from agentkit._markdown import render
from agentkit.agent import AllowlistTools, SecretScrubber, check_input_limit
from agentkit.review import (
    ATTACHMENTS_ROOT,
    CODE_MOUNT,
    MAX_PROMPT_BYTES,
    ClassifyResult,
    RunnerFn,
    RunnerSpec,
    StepFailure,
)
from agentkit.review._config import (
    BUILTIN_PRIVACY_COMMAND,
    ClassifierSpec,
    HostConfig,
    SeatChain,
    flatten_seat_chains,
)
from agentkit.review._store import PrivacyStage
from agentkit.review._workflow.flows import _run_classify
from agentkit.review._workflow.privacy_regex import (
    extract_added_diff,
    iter_path_texts,
    regex_block_result,
    scan_workspace_regex,
)
from agentkit.review._workflow.prompts import _commits_truncated
from agentkit.review._workflow.seats import SeatRunner
from agentkit.review._workspace import FrozenWorkspace

DEFAULT_INLINE_MAX_BYTES = 180_000
_COMMITS_MOUNT = PurePosixPath("/commits.txt")
_INLINE_TOOLS = AllowlistTools(allow_readonly_builtins=False)


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _inline_static_header(spec: ClassifierSpec) -> str:
    choices_txt = "\n".join(
        render("review/change#choice", name=c.name, meaning=c.meaning)
        for c in spec.choices
    )
    parts = [spec.question]
    if spec.rules_text:
        parts.append(render("review/change#rules", text=spec.rules_text))
    parts.append(render("review/change#choices", entries=choices_txt))
    return "\n\n".join(parts)


def _build_change_sections(ws: FrozenWorkspace) -> list[str]:
    sections: list[str] = []
    if ws.loader == "git":
        commit_body = (
            "\n".join(render("review/change#bullet", value=c) for c in ws.commits)
            if ws.commits
            else "(none)"
        )
        sections.append(render("review/privacy#commits", body=commit_body))
        path_body = (
            "\n".join(
                render("review/change#bullet", value=json.dumps(p))
                for p in ws.changed_paths
            )
            if ws.changed_paths
            else "(none)"
        )
        sections.append(render("review/privacy#paths", body=path_body))
        added_diff = (
            extract_added_diff(ws.diff_bytes.decode("utf-8", "replace"))
            if ws.diff_bytes
            else ""
        )
        diff_body = added_diff if added_diff else "(no added lines)"
        sections.append(render("review/privacy#diff", body=diff_body))
    else:
        path_body = (
            "\n".join(
                render("review/change#bullet", value=json.dumps(p))
                for p in ws.changed_paths
            )
            if ws.changed_paths
            else "(none)"
        )
        sections.append(render("review/privacy#files", body=path_body))
        file_texts = iter_path_texts(ws.mounts[CODE_MOUNT])
        if not file_texts:
            sections.append(render("review/privacy#empty"))
        else:
            for rel, content in file_texts:
                sections.append(
                    render("review/privacy#content", label=rel, content=content)
                )

    for att_name in sorted(ws.inspected_attachments):
        mount = ws.attachments.get(att_name)
        if mount is None:
            continue
        for label, content in iter_path_texts(
            ws.mounts[mount], prefix=f"{ATTACHMENTS_ROOT}/{att_name}"
        ):
            sections.append(
                render("review/privacy#content", label=label, content=content)
            )

    ref_atts = [
        (name, ws.attachments[name])
        for name in sorted(ws.attachments)
        if name not in ws.inspected_attachments
    ]
    if ref_atts:
        ref_lines = [
            render("review/change#reference"),
            "",
            render("review/change#reference_note"),
            "",
            *(
                render(
                    "review/change#attachment",
                    filename=json.dumps(n),
                    path=json.dumps(str(mp)),
                )
                for n, mp in ref_atts
            ),
        ]
        sections.append("\n".join(ref_lines))
    return sections


def build_inline_privacy_prompt(
    ws: FrozenWorkspace,
    spec: ClassifierSpec,
    *,
    repo_slug: str | None = None,
) -> str:
    """Assemble one static-prefix-first single-turn prompt covering the entire change."""
    header = _inline_static_header(spec)
    repo_block = ""
    if repo_slug is not None:
        _, _, repo_name = repo_slug.partition("/")
        repo_block = (
            render("review/change#repository", slug=repo_slug, name=repo_name) + "\n\n"
        )
    footer = render("review/privacy#footer")
    body = "\n\n".join(_build_change_sections(ws)) or "(empty)"
    return render(
        "review/privacy#prompt",
        header=header,
        repository=repo_block,
        body=body,
        footer=footer,
    )


def _fits_inline_window(
    prompt: str,
    profiles: Sequence[SeatChain],
    custom_runners: Mapping[str, RunnerSpec],
    runner_override: Mapping[str, RunnerFn] | None,
    *,
    max_bytes: int = DEFAULT_INLINE_MAX_BYTES,
) -> bool:
    if _utf8_len(prompt) > max_bytes:
        return False
    for seat in flatten_seat_chains(profiles):
        is_builtin = seat.runner not in custom_runners and (
            runner_override is None or seat.runner not in runner_override
        )
        if (
            check_input_limit(
                seat.model,
                None,
                prompt,
                tools=_INLINE_TOOLS,
                include_cli_overhead=is_builtin,
            )
            is not None
        ):
            return False
    return True


def _run_escalated_sandbox(
    run_id: str,
    host: HostConfig,
    spec: ClassifierSpec,
    ws: FrozenWorkspace,
    scrubber: SecretScrubber,
    classifiers: tuple[SeatChain, ...],
    min_classifiers: int | None,
    *,
    repo_slug: str | None,
    runner_override: Mapping[str, RunnerFn] | None,
    prior_seats: SeatRunner | None = None,
    prior_failures: tuple[StepFailure, ...] = (),
) -> tuple[ClassifyResult, SeatRunner, PrivacyStage]:
    recheck_seats = host.privacy_check.recheck_classifiers
    if recheck_seats:
        target_seats = recheck_seats
        target_min = host.privacy_check.min_recheck_classifiers
        stage: PrivacyStage = "recheck"
    else:
        target_seats = classifiers
        target_min = min_classifiers
        stage = "fast"

    with contextlib.ExitStack() as stack:
        run_ws = ws
        commits_mount: PurePosixPath | None = None
        if ws.loader == "git" and _commits_truncated(ws.commits):
            host.limits.scratch_dir.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix="agentkit-review-commits-", dir=host.limits.scratch_dir
                    )
                )
            )
            commits_file = tmp_dir / "commits.txt"
            commits_file.write_text("\n".join(ws.commits) + "\n", encoding="utf-8")
            commits_mount = _COMMITS_MOUNT
            run_ws = replace(
                ws, mounts=MappingProxyType({**ws.mounts, commits_mount: commits_file})
            )
        sandbox_seats = stack.enter_context(
            SeatRunner(
                run_id,
                BUILTIN_PRIVACY_COMMAND,
                host,
                run_ws,
                scrubber,
                runner_override,
                tool_free=False,
                max_prompt_bytes=MAX_PROMPT_BYTES,
            )
        )
        res = _run_classify(
            run_id,
            spec,
            run_ws,
            sandbox_seats,
            target_seats,
            min_classifiers=target_min,
            repo_slug=repo_slug,
            commits_mount=commits_mount,
        )
    if prior_seats is not None:
        sandbox_seats.call_ids = [*prior_seats.call_ids, *sandbox_seats.call_ids]
        sandbox_seats.archive_errors = [
            *prior_seats.archive_errors,
            *sandbox_seats.archive_errors,
        ]
        res = replace(
            res,
            call_ids=tuple(sandbox_seats.call_ids),
            step_failures=(*prior_failures, *res.step_failures),
        )
    return res, sandbox_seats, stage


def run_fast_privacy_stage(
    run_id: str,
    host: HostConfig,
    spec: ClassifierSpec,
    ws: FrozenWorkspace,
    scrubber: SecretScrubber,
    classifiers: tuple[SeatChain, ...],
    min_classifiers: int | None,
    *,
    repo_slug: str | None,
    runner_override: Mapping[str, RunnerFn] | None,
) -> tuple[ClassifyResult, SeatRunner | None, PrivacyStage]:
    """Run deterministic regex pre-scan, then inline single-turn (with sandbox fallback) or sandbox."""
    active_regex = host.privacy_check.regex_rules_for_repo(repo_slug)
    if active_regex and (
        hits := scan_workspace_regex(ws, active_regex, repo_slug=repo_slug)
    ):
        return regex_block_result(run_id, spec, ws, hits), None, "fast"

    if host.privacy_check.mode == "inline":
        prompt = build_inline_privacy_prompt(ws, spec, repo_slug=repo_slug)
        sized_prompt = scrubber.scrub_text(prompt)
        if not _fits_inline_window(
            sized_prompt, classifiers, host.runners, runner_override
        ):
            return _run_escalated_sandbox(
                run_id,
                host,
                spec,
                ws,
                scrubber,
                classifiers,
                min_classifiers,
                repo_slug=repo_slug,
                runner_override=runner_override,
            )
        prompt_cap = max(MAX_PROMPT_BYTES, _utf8_len(prompt) + 32_768)
        with SeatRunner(
            run_id,
            BUILTIN_PRIVACY_COMMAND,
            host,
            ws,
            scrubber,
            runner_override,
            tool_free=True,
            max_prompt_bytes=prompt_cap,
        ) as inline_seats:
            res = _run_classify(
                run_id,
                spec,
                ws,
                inline_seats,
                classifiers,
                min_classifiers=min_classifiers,
                prompt=prompt,
            )
        if res.status != "ok" and any(
            f.error.startswith("input_too_large") for f in res.step_failures
        ):
            return _run_escalated_sandbox(
                run_id,
                host,
                spec,
                ws,
                scrubber,
                classifiers,
                min_classifiers,
                repo_slug=repo_slug,
                runner_override=runner_override,
                prior_seats=inline_seats,
                prior_failures=res.step_failures,
            )
        return res, inline_seats, "fast"

    with SeatRunner(
        run_id,
        BUILTIN_PRIVACY_COMMAND,
        host,
        ws,
        scrubber,
        runner_override,
        tool_free=False,
        max_prompt_bytes=MAX_PROMPT_BYTES,
    ) as seats:
        res = _run_classify(
            run_id,
            spec,
            ws,
            seats,
            classifiers,
            min_classifiers=min_classifiers,
            repo_slug=repo_slug,
        )
    return res, seats, "fast"
