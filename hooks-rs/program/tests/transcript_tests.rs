use agentkit_hooks_runner::shapes::{parse_iso_date_ms, random_hex, Agent};
use agentkit_hooks_runner::transcript::{
    read_delivery, transcript_size, DeliveryEvidence, DeliveryProbe, InboxSlot,
};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const TEXT: &str = "[inbox:0123456789ab]\nrule note\n\nrun `a < b && c > d` then \"stop\"";
const TURN: &str = "turn-1";
const LATER: &str = "2026-12-03T03:00:00.050Z";
const EARLIER: &str = "2026-12-03T02:59:59.999Z";
const CLAIMED_ISO: &str = "2026-12-03T03:00:00.000Z";

const CONFIRMED: DeliveryEvidence = DeliveryEvidence {
    confirmed: true,
    advanced: false,
};
const DROPPED: DeliveryEvidence = DeliveryEvidence {
    confirmed: false,
    advanced: true,
};
const NOTHING: DeliveryEvidence = DeliveryEvidence {
    confirmed: false,
    advanced: false,
};

fn temp_dir(prefix: &str) -> PathBuf {
    let dir = PathBuf::from(format!("/tmp/{prefix}-{}", random_hex(6)));
    fs::create_dir_all(&dir).unwrap();
    fs::canonicalize(&dir).unwrap_or(dir)
}

fn write_file(dir: &Path, text: &str) -> String {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = dir.join(format!("{n}.jsonl"));
    fs::write(&p, text).unwrap();
    p.to_str().unwrap().to_string()
}

fn jsonl(records: &[Value]) -> String {
    let mut out = String::new();
    for r in records {
        out.push_str(&r.to_string());
        out.push('\n');
    }
    out
}

fn probe(slot: InboxSlot) -> DeliveryProbe {
    DeliveryProbe {
        slot,
        expected_text: TEXT.to_string(),
        claimed_at_ms: parse_iso_date_ms(CLAIMED_ISO).unwrap(),
        turn_key: Some(TURN.to_string()),
        transcript_offset: 0,
    }
}

fn evidence(
    dir: &Path,
    agent: Agent,
    records: &[Value],
    p: &DeliveryProbe,
) -> Option<DeliveryEvidence> {
    let path = write_file(dir, &jsonl(records));
    read_delivery(agent, &path, p).unwrap()
}

#[test]
fn claude_transcript_confirmation_and_advancement() {
    let dir = temp_dir("agentkit-tr-claude");
    let att = |v: Value| json!({"type": "attachment", "isSidechain": false, "attachment": v});
    let ctx = |content: Value, hook_event: &str| {
        att(json!({"type": "hook_additional_context", "content": content, "hookEvent": hook_event}))
    };
    let stop_block = |blocking_error: &str, hook_event: &str| {
        att(json!({
            "type": "hook_blocking_error",
            "hookEvent": hook_event,
            "blockingError": {"blockingError": blocking_error, "command": "x"}
        }))
    };
    let request = |ts: &str| json!({"type": "api-request", "querySource": "sdk", "timestamp": ts});
    let assistant = |text: &str| {
        json!({
            "type": "assistant",
            "isSidechain": false,
            "timestamp": LATER,
            "message": {"id": "msg_2", "role": "assistant", "content": [{"type": "text", "text": text}]}
        })
    };

    // Confirming cases
    let confirming = [
        (
            ctx(json!(["from another hook", TEXT]), "PostToolUse"),
            InboxSlot::PostTool,
        ),
        (ctx(json!(TEXT), "PostToolUse"), InboxSlot::PostTool),
        (
            ctx(json!([format!("before\n{TEXT}\nafter")]), "PostToolUse"),
            InboxSlot::PostTool,
        ),
        (
            ctx(json!([TEXT]), "UserPromptSubmit"),
            InboxSlot::PromptSubmit,
        ),
        (stop_block(TEXT, "Stop"), InboxSlot::Stop),
        (
            json!({"type": "user", "isMeta": true, "message": {"role": "user", "content": format!("Stop hook feedback:\n{TEXT}")}}),
            InboxSlot::Stop,
        ),
    ];
    for (rec, slot) in confirming {
        assert_eq!(
            evidence(&dir, Agent::Claude, &[rec], &probe(slot)),
            Some(CONFIRMED)
        );
    }

    // Non-confirming cases (including cross-event mismatches)
    let mut sidechain = ctx(json!([TEXT]), "PostToolUse");
    sidechain["isSidechain"] = Value::Bool(true);
    let non_confirming = [
        (assistant(TEXT), InboxSlot::PostTool),
        (
            json!({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": TEXT}]}}),
            InboxSlot::PostTool,
        ),
        (
            json!({"type": "user", "message": {"role": "user", "content": TEXT}}),
            InboxSlot::PostTool,
        ),
        (
            json!({"type": "api-request-blob", "message": {"role": "system", "content": [{"type": "text", "text": TEXT}]}}),
            InboxSlot::PostTool,
        ),
        (
            att(json!({"type": "hook_success", "hookEvent": "PostToolUse", "stdout": TEXT})),
            InboxSlot::PostTool,
        ),
        (sidechain, InboxSlot::PostTool),
        (
            ctx(json!(["something else"]), "PostToolUse"),
            InboxSlot::PostTool,
        ),
        (ctx(json!([TEXT]), "UserPromptSubmit"), InboxSlot::PostTool),
        (ctx(json!([TEXT]), "PostToolUse"), InboxSlot::PromptSubmit),
        (ctx(json!([TEXT]), "PostToolUse"), InboxSlot::Stop),
        (stop_block(TEXT, "Stop"), InboxSlot::PostTool),
        (
            att(json!({"type": "hook_additional_context", "content": [TEXT]})),
            InboxSlot::PostTool,
        ),
    ];
    for (rec, slot) in non_confirming {
        assert_eq!(
            evidence(&dir, Agent::Claude, &[rec], &probe(slot)),
            Some(NOTHING)
        );
    }

    // api-request timestamp boundary & late assistant records
    assert_eq!(
        evidence(
            &dir,
            Agent::Claude,
            &[request(LATER)],
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Claude,
            &[request(CLAIMED_ISO)],
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Claude,
            &[request(EARLIER)],
            &probe(InboxSlot::PostTool)
        ),
        Some(NOTHING)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Claude,
            &[
                assistant("next tool"),
                json!({"type": "system", "subtype": "stop_hook_summary"})
            ],
            &probe(InboxSlot::PostTool)
        ),
        Some(NOTHING)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Claude,
            &[request(LATER), ctx(json!([TEXT]), "PostToolUse")],
            &probe(InboxSlot::PostTool)
        ),
        Some(DeliveryEvidence {
            confirmed: true,
            advanced: true
        })
    );

    // Surrounding whitespace trimmed on expected_text
    let mut p_ws = probe(InboxSlot::PostTool);
    p_ws.expected_text = format!("  {TEXT}\n");
    assert_eq!(
        evidence(
            &dir,
            Agent::Claude,
            &[ctx(json!([TEXT]), "PostToolUse")],
            &p_ws
        ),
        Some(CONFIRMED)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn codex_transcript_confirmation_gating_and_recorded_rollout() {
    let dir = temp_dir("agentkit-tr-codex");
    let msg = |role: &str, texts: &[&str]| {
        let content: Vec<Value> = texts
            .iter()
            .map(|t| json!({"type": "input_text", "text": t}))
            .collect();
        json!({"type": "response_item", "payload": {"type": "message", "role": role, "content": content}})
    };
    let item = |t: &str| json!({"type": "response_item", "payload": {"type": t}});
    let event = |t: &str, turn_id: &str| json!({"type": "event_msg", "payload": {"type": t, "turn_id": turn_id}});
    let completed = |t: &str, extra: Value, turn_id: &str| {
        let mut obj = extra.as_object().cloned().unwrap_or_default();
        obj.insert("type".to_string(), Value::String(t.to_string()));
        json!({"type": "event_msg", "payload": {"type": "item_completed", "turn_id": turn_id, "item": Value::Object(obj)}})
    };

    let escaped = TEXT
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let hook_prompt =
        format!("<hook_prompt hook_run_id=\"stop:4:/x/hooks.json\">{escaped}</hook_prompt>");

    // Confirming
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &[msg("developer", &[TEXT])],
            &probe(InboxSlot::PostTool)
        ),
        Some(CONFIRMED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &[msg("developer", &[&TEXT[..9], &TEXT[9..]])],
            &probe(InboxSlot::PromptSubmit)
        ),
        Some(CONFIRMED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &[completed(
                "HookPrompt",
                json!({"fragments": [{"text": TEXT, "hookRunId": "stop:4"}]}),
                TURN
            )],
            &probe(InboxSlot::Stop)
        ),
        Some(CONFIRMED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &[msg("user", &[&hook_prompt])],
            &probe(InboxSlot::Stop)
        ),
        Some(CONFIRMED)
    );

    // Non-confirming / cross-event mismatch
    let neutral_cases = [
        (
            json!({"type": "response_item", "payload": {"type": "custom_tool_call_output", "output": TEXT}}),
            InboxSlot::Stop,
        ),
        (
            json!({"type": "response_item", "payload": {"type": "function_call_output", "output": TEXT}}),
            InboxSlot::Stop,
        ),
        (msg("user", &[TEXT]), InboxSlot::Stop),
        (
            completed("CommandExecution", json!({"aggregated_output": TEXT}), TURN),
            InboxSlot::Stop,
        ),
        (msg("developer", &[TEXT]), InboxSlot::Stop),
        (
            completed("HookPrompt", json!({"fragments": [{"text": TEXT}]}), TURN),
            InboxSlot::PostTool,
        ),
        (msg("user", &[&hook_prompt]), InboxSlot::PostTool),
    ];
    for (rec, slot) in neutral_cases {
        assert_eq!(
            evidence(&dir, Agent::Codex, &[rec], &probe(slot)),
            Some(NOTHING)
        );
    }

    // Later step records for Stop
    let stop_drops = [
        json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": TEXT}]}}),
        item("custom_tool_call"),
        item("function_call"),
        item("reasoning"),
        json!({"type": "token_usage_record", "payload": {"turn_id": TURN}}),
        completed("AgentMessage", json!({}), TURN),
        completed("Reasoning", json!({}), TURN),
        event("task_complete", TURN),
        event("turn_aborted", TURN),
        event("task_started", "turn-2"),
        completed("UserMessage", json!({}), "turn-2"),
        completed("UserMessage", json!({}), TURN),
    ];
    for rec in stop_drops {
        assert_eq!(
            evidence(&dir, Agent::Codex, &[rec], &probe(InboxSlot::Stop)),
            Some(DROPPED)
        );
    }

    // Non-advancing records
    for rec in [
        event("token_count", TURN),
        completed("McpToolCall", json!({}), TURN),
        completed(
            "HookPrompt",
            json!({"fragments": [{"text": "other"}]}),
            TURN,
        ),
        event("task_started", TURN),
    ] {
        assert_eq!(
            evidence(&dir, Agent::Codex, &[rec], &probe(InboxSlot::Stop)),
            Some(NOTHING)
        );
    }

    // PromptSubmit does not advance on its own turn's UserMessage
    let prompt_recs = vec![
        msg("user", &["do it"]),
        completed("UserMessage", json!({}), TURN),
    ];
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &prompt_recs,
            &probe(InboxSlot::PromptSubmit)
        ),
        Some(NOTHING)
    );
    let mut with_dev = prompt_recs.clone();
    with_dev.push(msg("developer", &[TEXT]));
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &with_dev,
            &probe(InboxSlot::PromptSubmit)
        ),
        Some(CONFIRMED)
    );
    let mut with_reason = prompt_recs;
    with_reason.push(item("reasoning"));
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &with_reason,
            &probe(InboxSlot::PromptSubmit)
        ),
        Some(DROPPED)
    );

    // PostTool gating until tool output + definitive turn-end bypass
    let same_reply = vec![
        item("function_call"),
        json!({"type": "token_usage_record", "payload": {}}),
    ];
    assert_eq!(
        evidence(&dir, Agent::Codex, &same_reply, &probe(InboxSlot::PostTool)),
        Some(NOTHING)
    );
    let mut confirmed_post = same_reply.clone();
    confirmed_post.push(msg("developer", &[TEXT]));
    confirmed_post.push(item("function_call_output"));
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &confirmed_post,
            &probe(InboxSlot::PostTool)
        ),
        Some(CONFIRMED)
    );
    let mut still_waiting = same_reply.clone();
    still_waiting.push(item("function_call_output"));
    still_waiting.push(event("token_count", TURN));
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &still_waiting,
            &probe(InboxSlot::PostTool)
        ),
        Some(NOTHING)
    );
    let mut dropped_post = same_reply;
    dropped_post.push(item("custom_tool_call_output"));
    dropped_post.push(item("custom_tool_call"));
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &dropped_post,
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &[event("turn_aborted", TURN)],
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &[event("task_complete", TURN)],
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Codex,
            &[event("task_started", "turn-2")],
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn agy_transcript_and_offset_rewrites_and_non_utf8() {
    let dir = temp_dir("agentkit-tr-agy");
    let step = |t: &str, src: &str, content: String| json!({"step_index": 1, "type": t, "source": src, "status": "DONE", "content": content});
    let wrapped = |inner: String| format!("<SYSTEM_MESSAGE>\n{inner}\n</SYSTEM_MESSAGE>");

    let pre_rec = step(
        "SYSTEM_MESSAGE",
        "SYSTEM_SDK",
        wrapped(format!(
            "The following system message was injected by a PreInvocation hook:\n{TEXT}"
        )),
    );
    let stop_rec = step(
        "SYSTEM_MESSAGE",
        "SYSTEM",
        wrapped(format!("Stop hook blocked termination: {TEXT}")),
    );

    assert_eq!(
        evidence(
            &dir,
            Agent::Agy,
            std::slice::from_ref(&pre_rec),
            &probe(InboxSlot::PromptSubmit)
        ),
        Some(CONFIRMED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Agy,
            std::slice::from_ref(&pre_rec),
            &probe(InboxSlot::PostTool)
        ),
        Some(CONFIRMED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Agy,
            std::slice::from_ref(&stop_rec),
            &probe(InboxSlot::Stop)
        ),
        Some(CONFIRMED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Agy,
            &[step("PLANNER_RESPONSE", "MODEL", TEXT.to_string())],
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );
    assert_eq!(
        evidence(
            &dir,
            Agent::Agy,
            &[step("USER_INPUT", "USER_EXPLICIT", TEXT.to_string())],
            &probe(InboxSlot::PostTool)
        ),
        Some(DROPPED)
    );
    assert_eq!(
        evidence(&dir, Agent::Agy, &[pre_rec], &probe(InboxSlot::Stop)),
        Some(NOTHING)
    );
    assert_eq!(
        evidence(&dir, Agent::Agy, &[stop_rec], &probe(InboxSlot::PostTool)),
        Some(NOTHING)
    );

    // Offset, >1 MiB append, rewrite, corrupt/partial lines, missing file / parent / dir
    let ctx = json!({"type": "attachment", "attachment": {"type": "hook_additional_context", "hookEvent": "PostToolUse", "content": [TEXT]}});
    let req = json!({"type": "api-request", "timestamp": LATER});
    let before = jsonl(&[ctx.clone(), req.clone()]);
    let path = write_file(&dir, &before);
    let mut p = probe(InboxSlot::PostTool);
    p.transcript_offset = before.len() as u64;

    assert_eq!(transcript_size(&path), Some(before.len() as u64));
    assert_eq!(
        read_delivery(Agent::Claude, &path, &p).unwrap(),
        Some(NOTHING)
    );
    let mut f = OpenOptions::new().append(true).open(&path).unwrap();
    let big = json!({"type": "user", "message": {"content": "x".repeat(2_000_000)}});
    f.write_all(jsonl(&[big, ctx.clone()]).as_bytes()).unwrap();
    drop(f);
    assert_eq!(
        read_delivery(Agent::Claude, &path, &p).unwrap(),
        Some(CONFIRMED)
    );

    // Rewritten shorter file starts from byte 0
    let mut p_far = probe(InboxSlot::PostTool);
    p_far.transcript_offset = 1_000_000;
    assert_eq!(
        evidence(&dir, Agent::Claude, std::slice::from_ref(&ctx), &p_far),
        Some(CONFIRMED)
    );

    // Invalid lines & partial trailing line without \n
    let ctx_str = ctx.to_string();
    let half = &ctx_str[..ctx_str.len() - 5];
    let mixed = write_file(&dir, &format!("not json\n\n[1]\n{}{half}", jsonl(&[req])));
    assert_eq!(
        read_delivery(Agent::Claude, &mixed, &probe(InboxSlot::PostTool)).unwrap(),
        Some(DROPPED)
    );
    let no_nl = write_file(&dir, &ctx_str);
    assert_eq!(
        read_delivery(Agent::Claude, &no_nl, &probe(InboxSlot::PostTool)).unwrap(),
        Some(NOTHING)
    );

    // Non-UTF-8 raw bytes in preceding line do not abort receipt scan
    let non_utf8_path = dir.join("non-utf8.jsonl");
    let mut raw = b"{\"bad\":\"\xff\xfe\"}\n".to_vec();
    raw.extend_from_slice(jsonl(&[ctx]).as_bytes());
    fs::write(&non_utf8_path, raw).unwrap();
    assert_eq!(
        read_delivery(
            Agent::Claude,
            non_utf8_path.to_str().unwrap(),
            &probe(InboxSlot::PostTool)
        )
        .unwrap(),
        Some(CONFIRMED)
    );

    // Missing transcript with existing parent -> Some(0); missing parent -> None; directory -> None
    let not_yet = dir.join("first-prompt.jsonl");
    let missing_parent = dir.join("missing").join("below.jsonl");
    assert_eq!(transcript_size(not_yet.to_str().unwrap()), Some(0));
    assert_eq!(
        read_delivery(
            Agent::Claude,
            not_yet.to_str().unwrap(),
            &probe(InboxSlot::PostTool)
        )
        .unwrap(),
        None
    );
    assert_eq!(transcript_size(missing_parent.to_str().unwrap()), None);
    assert_eq!(transcript_size(dir.to_str().unwrap()), None);

    let _ = fs::remove_dir_all(&dir);
}
