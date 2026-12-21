"""Resumable stateful helper execution over an admitted Batch."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agentkit.helper import Talk, _agent, _config
from agentkit.helper._batch import Batch
from agentkit.helper._launch import resumed_launch, sample_launch, with_launch
from agentkit.helper._reply import _turn_prompt


def _next_talk(
    b: Batch,
    rec: Any,
    tk: Talk | None,
    *,
    sid: str | None,
    fp: str,
    done_at: float,
    chosen_launch: dict[str, Any],
) -> Talk | None:
    turns = (tk["turns"] if tk else 0) + 1
    old_sid = tk["resume_id"] if tk else None
    raw_ctx = rec.usage.context_tokens
    true_ctx = (
        raw_ctx
        if rec.status == "ok"
        and isinstance(raw_ctx, int)
        and not isinstance(raw_ctx, bool)
        and raw_ctx > 0
        else 0
    )
    used = raw_ctx or rec.usage.cache_read_tokens or 0
    max_ctx = _config.helper_max_context(b.helper, _config.MAX_CONTEXT)
    prev_ctx = tk.get("context_tokens", 0) if (tk and sid == old_sid) else 0
    ctx_tokens = true_ctx if true_ctx > 0 else prev_ctx
    if sid and turns < _config.MAX_TURNS and max(used, ctx_tokens) < max_ctx:
        new_tk: Talk = Talk(
            fingerprint=fp,
            resume_id=sid,
            turns=turns,
            at=done_at,
            launch=chosen_launch,
        )
        if ctx_tokens > 0:
            new_tk["context_tokens"] = ctx_tokens
        return new_tk
    return None


def run_stateful(b: Batch) -> bool:
    tools, pre = b.tools_and_preamble()
    ident = json.dumps([b.helper, b.mcp, str(b.cwd), tools, pre], sort_keys=True)
    fp = hashlib.sha256(ident.encode()).hexdigest()

    tk = b.talk
    rotated = False
    chosen_launch: dict[str, Any] | None = None
    if tk is not None:
        if b.now - tk["at"] > _config.IDLE_S or tk["fingerprint"] != fp:
            tk = None
        else:
            chosen_launch = resumed_launch(b.dist, tk)
            if chosen_launch is None:
                tk = None
        if tk is None:
            rotated = True
    drop_talk = rotated and not b.failed_plugins

    cur = None
    if b.transcript:
        fresh = b.transcript.read_from if "work_tokens" in b.helper else 0
        cur = b.cursor(b.transcript.mark_seen if tk else fresh)

    active = b.collect_active(cur)
    if not active:
        return b.finish_idle(talk=tk, drop_talk=drop_talk)

    if chosen_launch is None:
        chosen_launch = sample_launch(b.dist)
    run_h = with_launch(b.helper, chosen_launch)
    old_sid = tk["resume_id"] if tk else None
    prior_ctx = tk.get("context_tokens", 0) if tk else 0

    try:
        s = _agent.open_session(
            run_h, b.mcp, b.cwd, tools, old_sid, prior_context_tokens=prior_ctx
        )
        turn_prompt = _turn_prompt(active, len(b.plugins) > 1)
        prompt_text = _agent.sanitize_prompt(
            ("" if s.session_id else pre + "\n\n") + turn_prompt
        )
        rec, done_at = b.timed_turn(
            lambda: s.turn(prompt_text).record, launch=chosen_launch
        )
    except Exception as exc:
        b.log.exception("batch turn failed for %s", b.root.helper)
        return b.retain(f"turn error: {exc}", clear_crashes=True, drop_talk=drop_talk)

    if rec.status != "ok":
        err_kind = getattr(rec, "error_kind", None)
        should_drop = (
            drop_talk
            or err_kind == "input_too_large"
            or (tk is not None and not s.session_id)
        )
        return b.retain(
            f"turn status {rec.status!r}",
            clear_crashes=True,
            drop_talk=should_drop,
        )

    new_tk = _next_talk(
        b,
        rec,
        tk,
        sid=s.session_id,
        fp=fp,
        done_at=done_at,
        chosen_launch=chosen_launch,
    )
    return b.finish_turn(
        active,
        rec,
        talk=new_tk,
        ran_at=done_at,
        drop_talk=drop_talk,
    )
