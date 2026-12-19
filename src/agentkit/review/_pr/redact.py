"""One-shot privacy redaction for blocked PR findings using the approved verbatim prompt."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping

from agentkit.agent import SecretScrubber

from agentkit.review import (
    AttachmentInput,
    GitTarget,
    RunnerFn,
    SeatProfile,
)
from agentkit.review._config import HostConfig
from agentkit.review._runner import preflight_runners
from agentkit.review._workflow.prompts import _build_change_block
from agentkit.review._workflow.replies import (
    _MAX_LOCATION_CHARS,
    _MAX_PROBLEM_CHARS,
    _extract_json_object,
    _require_text,
)
from agentkit.review._workflow.seats import Ok, SeatRunner
from agentkit.review._workspace import freeze_workspace, resolve_inputs

# User-approved verbatim redaction prompt (do not alter or append extra rule prose).
PRIVACY_REDACTION_PROMPT = (
    "This review finding for the attached repository and diff was blocked by "
    "the privacy policy (reason attached). Rewrite it to remove the private "
    "details while keeping the technical issue."
)


def _parse_redacted_finding(raw: str, default_location: str) -> tuple[str, str]:
    obj = _extract_json_object(raw)
    problem = _require_text(obj, "problem", "problem", _MAX_PROBLEM_CHARS)
    raw_loc = obj.get("location")
    if raw_loc is None:
        location = default_location
    elif isinstance(raw_loc, str) and raw_loc.strip():
        location = raw_loc.strip()
        if len(location) > _MAX_LOCATION_CHARS:
            raise ValueError(f"location exceeds {_MAX_LOCATION_CHARS} characters")
    else:
        raise ValueError("location must be a non-empty string when provided")
    return location, problem


def redact_finding(
    target: GitTarget,
    *,
    location: str,
    problem: str,
    privacy_reason: str,
    host: HostConfig,
    scrubber: SecretScrubber,
    runner_override: Mapping[str, RunnerFn] | None = None,
    seats: tuple[SeatProfile, ...] | None = None,
) -> tuple[tuple[str, str] | None, tuple[str, ...], str]:
    """Run one-shot redaction on a privacy-blocked finding.

    Returns ((new_location, new_problem) | None, call_ids, error_message).
    """
    redactor_seats = (
        seats
        if seats is not None
        else host.pr_publish.effective_redactors(
            host.panel.dedupers, host.panel.finders
        )
    )
    if not redactor_seats:
        return None, (), "no redactor profile configured"

    preflight_runners(redactor_seats, host.runners, runner_override)
    attachments: dict[str, AttachmentInput] = {
        "finding.json": json.dumps(
            {"location": location, "problem": problem},
            indent=2,
            ensure_ascii=True,
        ),
        "privacy_reason.txt": privacy_reason.strip() or "blocked by privacy policy",
    }
    resolved = resolve_inputs(target, attachments)
    run_id = uuid.uuid4().hex
    with (
        freeze_workspace(
            resolved,
            staging_dir=host.limits.staging_dir,
            max_bytes=host.limits.max_bytes,
        ) as ws,
        SeatRunner(
            run_id,
            "pr-redact",
            host,
            ws,
            scrubber,
            runner_override,
        ) as runner,
    ):
        prompt = "\n\n".join(
            [
                PRIVACY_REDACTION_PROMPT,
                _build_change_block(ws),
                (
                    "## Reply format (JSON only)\n\n"
                    "Return a single JSON object:\n"
                    '{"location": "<path>:<line>", "problem": "..."}'
                ),
            ]
        )
        reports = runner.ask_first(
            "redact",
            redactor_seats,
            prompt,
            lambda raw: _parse_redacted_finding(raw, location),
        )
        call_ids = tuple(runner.call_ids)

    for rep in reports:
        if isinstance(rep.outcome, Ok):
            return rep.outcome.value, call_ids, ""
    errors = "; ".join(
        f"{rep.seat.name}: {rep.outcome.error}"
        for rep in reports
        if not isinstance(rep.outcome, Ok)
    )
    return None, call_ids, errors or "redaction failed"
