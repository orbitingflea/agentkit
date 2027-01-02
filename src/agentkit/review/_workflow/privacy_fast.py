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
)
from agentkit.review._gitleaks import scan_gitleaks
from agentkit.review._store import PrivacyStage
from agentkit.review._workflow.flows import _run_classify
from agentkit.review._workflow.privacy_regex import (
    WorkspaceContent,
    prescan_result,
    read_workspace_content,
    scan_texts_regex,
    workspace_texts_from_content,
)
from agentkit.review._workflow.prompts import _choices_block, _commits_truncated
from agentkit.review._workflow.seats import SeatRunner
from agentkit.review._workspace import FrozenWorkspace

DEFAULT_INLINE_MAX_BYTES = 180_000
_COMMITS_MOUNT = PurePosixPath("/commits.txt")
_INLINE_TOOLS = AllowlistTools(allow_readonly_builtins=False)


def _inline_static_header(spec: ClassifierSpec) -> str:
    parts = [spec.question]
    if spec.rules_text:
        parts.append(render("review/change#rules", text=spec.rules_text))
    parts.append(_choices_block(spec))
    return "\n\n".join(parts)


def _build_change_sections(
    ws: FrozenWorkspace, content: WorkspaceContent | None = None
) -> list[str]:
    if content is None:
        content = read_workspace_content(ws)
    sections: list[str] = []
    paths = "\n".join(
        render("review/change#bullet", value=json.dumps(p)) for p in ws.changed_paths
    )
    path_body = paths or "(none)"
    if ws.loader == "git":
        commit_body = (
            "\n".join(render("review/change#bullet", value=c) for c in ws.commits)
            if ws.commits
            else "(none)"
        )
        sections.append(render("review/privacy#commits", body=commit_body))
        sections.append(render("review/privacy#paths", body=path_body))
        added_diff = "\n".join(content.added_diff_lines)
        diff_body = added_diff if added_diff else "(no added lines)"
        sections.append(render("review/privacy#diff", body=diff_body))
    else:
        sections.append(render("review/privacy#files", body=path_body))
        if not content.code_files:
            sections.append(render("review/privacy#empty"))
        else:
            for rel, text in content.code_files:
                sections.append(
                    render("review/privacy#content", label=rel, content=text)
                )

    for _, att_files in content.inspected_attachments:
        for label, text in att_files:
            sections.append(
                render(
                    "review/privacy#content",
                    label=f"{ATTACHMENTS_ROOT}/{label}",
                    content=text,
                )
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


def _build_inline_privacy_prompt(
    ws: FrozenWorkspace,
    spec: ClassifierSpec,
    *,
    repo_slug: str | None = None,
    content: WorkspaceContent | None = None,
) -> str:
    header = _inline_static_header(spec)
    repo_block = ""
    if repo_slug is not None:
        _, _, repo_name = repo_slug.partition("/")
        repo_block = (
            render("review/change#repository", slug=repo_slug, name=repo_name) + "\n\n"
        )
    footer = render("review/privacy#footer")
    body = "\n\n".join(_build_change_sections(ws, content)) or "(empty)"
    return render(
        "review/privacy#prompt",
        header=header,
        repository=repo_block,
        body=body,
        footer=footer,
    )


def build_inline_privacy_prompt(
    ws: FrozenWorkspace,
    spec: ClassifierSpec,
    *,
    repo_slug: str | None = None,
) -> str:
    """Assemble one static-prefix-first single-turn prompt covering the entire change."""
    return _build_inline_privacy_prompt(ws, spec, repo_slug=repo_slug)


def _fits_inline_window(
    prompt: str,
    profiles: Sequence[SeatChain],
    custom_runners: Mapping[str, RunnerSpec],
    runner_override: Mapping[str, RunnerFn] | None,
) -> bool:
    if len(prompt.encode()) > DEFAULT_INLINE_MAX_BYTES:
        return False
    for chain in profiles:
        seat = chain[0]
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


def run_sandbox_classify(
    run_id: str,
    command: str,
    host: HostConfig,
    spec: ClassifierSpec,
    ws: FrozenWorkspace,
    scrubber: SecretScrubber,
    classifiers: tuple[SeatChain, ...],
    min_classifiers: int | None,
    *,
    repo_slug: str | None,
    runner_override: Mapping[str, RunnerFn] | None,
) -> tuple[ClassifyResult, SeatRunner]:
    """Classify with sandboxed seats that can read every commit subject of the change."""
    commits_mount: PurePosixPath | None = None
    with contextlib.ExitStack() as stack:
        if ws.loader == "git" and _commits_truncated(ws.commits):
            host.limits.scratch_dir.mkdir(parents=True, exist_ok=True)
            tmp_dir = stack.enter_context(
                tempfile.TemporaryDirectory(
                    prefix="agentkit-review-commits-", dir=host.limits.scratch_dir
                )
            )
            commits_file = Path(tmp_dir) / "commits.txt"
            commits_file.write_text("\n".join(ws.commits) + "\n", encoding="utf-8")
            commits_mount = _COMMITS_MOUNT
            ws = replace(
                ws, mounts=MappingProxyType({**ws.mounts, commits_mount: commits_file})
            )
        seats = stack.enter_context(
            SeatRunner(run_id, command, host, ws, scrubber, runner_override)
        )
        result, _ = _run_classify(
            run_id,
            spec,
            ws,
            seats,
            classifiers,
            min_classifiers=min_classifiers,
            repo_slug=repo_slug,
            commits_mount=commits_mount,
        )
    return result, seats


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
    """Run the regex and gitleaks pre-scans, then, unless the repo is pre-scan-only, the model classifiers."""
    privacy = host.privacy_check
    active_regex = privacy.regex_rules_for_repo(repo_slug)
    hits: dict[str, tuple[str, ...]] = {}
    content: WorkspaceContent | None = None
    if active_regex or privacy.gitleaks:
        content = read_workspace_content(ws)
        texts = workspace_texts_from_content(ws, content)
        if active_regex:
            hits["regex"] = scan_texts_regex(texts, active_regex, repo_slug=repo_slug)
        if privacy.gitleaks:
            hits["gitleaks"] = scan_gitleaks(
                texts,
                scratch_dir=host.limits.scratch_dir,
            )
    if any(hits.values()) or privacy.is_prescan_only(repo_slug):
        return prescan_result(run_id, spec, ws, hits), None, "fast"

    stage: PrivacyStage = "fast"
    inline_seats: SeatRunner | None = None
    inline_failures: tuple[StepFailure, ...] = ()
    if privacy.mode == "inline":
        prompt = _build_inline_privacy_prompt(
            ws, spec, repo_slug=repo_slug, content=content
        )
        if _fits_inline_window(
            scrubber.scrub_text(prompt), classifiers, host.runners, runner_override
        ):
            with SeatRunner(
                run_id,
                BUILTIN_PRIVACY_COMMAND,
                host,
                ws,
                scrubber,
                runner_override,
                tool_free=True,
                max_prompt_bytes=max(MAX_PROMPT_BYTES, len(prompt.encode()) + 32_768),
            ) as inline_seats:
                res, failed_size = _run_classify(
                    run_id,
                    spec,
                    ws,
                    inline_seats,
                    classifiers,
                    min_classifiers=min_classifiers,
                    prompt=prompt,
                )
            if res.status == "ok" or not failed_size:
                return res, inline_seats, stage
            inline_failures = res.step_failures
        if privacy.recheck_classifiers:
            classifiers = privacy.recheck_classifiers
            min_classifiers = privacy.min_recheck_classifiers
            stage = "recheck"

    res, seats = run_sandbox_classify(
        run_id,
        BUILTIN_PRIVACY_COMMAND,
        host,
        spec,
        ws,
        scrubber,
        classifiers,
        min_classifiers,
        repo_slug=repo_slug,
        runner_override=runner_override,
    )
    if inline_seats is not None:
        seats.call_ids = [*inline_seats.call_ids, *seats.call_ids]
        seats.archive_errors = [*inline_seats.archive_errors, *seats.archive_errors]
        res = replace(
            res,
            call_ids=tuple(seats.call_ids),
            step_failures=(*inline_failures, *res.step_failures),
        )
    return res, seats, stage
