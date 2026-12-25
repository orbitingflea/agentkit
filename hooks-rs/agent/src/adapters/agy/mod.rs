mod state;
mod transcript;

use self::state::{
    agy_state_record, drop_old_agy_state, load_agy_cursor, put_agy_pending, save_agy_cursor,
    take_agy_pending, AGY_STATE_PROBLEM,
};
use self::transcript::{agy_steps_after, agy_turn_end, from_agy_transcript};
use super::tools::{resolved_path, tool_call};
use super::{EventKind, EventWithoutLaunch, InboxEvent, Parsed, SessionEvent, AGY_NEUTRAL_PRETOOL};
use crate::shapes::{
    or_logged, string_or, Agent, Decision, HookEventName, JsonObject, RunnerPaths,
};
use agentkit_hook_common::t3::{js_is_whitespace, js_trim, try_current_dir_string};
use serde_json::{json, Value};

fn agy_system_message(text: &str) -> Value {
    json!({ "systemMessage": { "systemMessage": text } })
}

fn agy_injection(steps: Vec<Value>, extra: Option<(&str, Value)>) -> String {
    let mut obj = JsonObject::new();
    if !steps.is_empty() {
        obj.insert("injectSteps".to_string(), Value::Array(steps));
    }
    if let Some((k, v)) = extra {
        obj.insert(k.to_string(), v);
    }
    serde_json::to_string(&Value::Object(obj)).unwrap_or_else(|_| "{}".to_string())
}

pub fn is_agy_compact_command(prompt: &str) -> bool {
    let trimmed = js_trim(prompt);
    let Some(rest) = trimmed.strip_prefix("/compact") else {
        return false;
    };
    rest.is_empty() || rest.chars().next().is_some_and(js_is_whitespace)
}

fn is_nullish_or_zero(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => true,
        Some(Value::Number(n)) => n.as_f64() == Some(0.0),
        _ => false,
    }
}

pub(super) fn parse_agy(
    native_event: &str,
    raw: &JsonObject,
    paths: &RunnerPaths,
) -> Result<Parsed, String> {
    let workspace = raw
        .get("workspacePaths")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str);
    let conversation_id = string_or(raw.get("conversationId"), "").to_string();
    let cwd = match raw.get("cwd").and_then(Value::as_str).or(workspace) {
        Some(c) => c.to_string(),
        None => try_current_dir_string().map_err(|e| e.to_string())?,
    };
    let transcript_path = resolved_path(raw.get("transcriptPath"), &cwd)?;

    let make_inbox =
        |slot: Option<HookEventName>, session_start: bool, starts_turn: bool| InboxEvent {
            session_id: conversation_id.clone(),
            cwd: cwd.clone(),
            transcript_path: transcript_path.clone(),
            turn_key: None,
            session_start,
            starts_turn,
            slot: slot.map(|ev| SessionEvent {
                agent: Agent::Agy,
                event: ev,
                session_id: conversation_id.clone(),
            }),
        };
    let make_event = |kind: EventKind| EventWithoutLaunch {
        agent: Agent::Agy,
        session_id: conversation_id.clone(),
        cwd: cwd.clone(),
        transcript_path: transcript_path.clone(),
        kind,
    };

    match native_event {
        "SessionStart" => {
            or_logged(
                paths,
                agy_state_record(native_event, &conversation_id),
                AGY_STATE_PROBLEM,
                || drop_old_agy_state(paths),
                (),
            );
            Ok(Parsed {
                events: vec![make_event(EventKind::SessionStart)],
                agy_cursor: None,
                inbox: Some(make_inbox(None, true, true)),
            })
        }
        "PreInvocation" => {
            let cursor = load_agy_cursor(paths, &conversation_id);
            let prompt = string_or(raw.get("lastUserInput"), "").to_string();
            let steps = from_agy_transcript(
                transcript_path.as_deref(),
                paths,
                agy_state_record(native_event, &conversation_id),
                |from_end| agy_steps_after(from_end, cursor),
            );
            let new_prompt = match &steps {
                None => is_nullish_or_zero(raw.get("invocationNum")),
                Some(s) => s.iter().any(|st| st.step_type == "USER_INPUT"),
            };
            let compacted = steps
                .as_ref()
                .is_some_and(|s| s.iter().any(|st| st.step_type == "CHECKPOINT"));
            let mut events = Vec::new();
            if compacted {
                events.push(make_event(EventKind::PostCompact));
            }
            let compact_command = new_prompt && is_agy_compact_command(&prompt);
            if new_prompt && !compact_command {
                events.push(make_event(EventKind::PromptSubmit { prompt }));
            }
            let agy_cursor = steps
                .as_ref()
                .and_then(|s| s.first().map(|st| st.index))
                .or(cursor)
                .unwrap_or(-1);
            let slot = if compact_command {
                None
            } else if new_prompt {
                Some(HookEventName::PromptSubmit)
            } else {
                Some(HookEventName::PostTool)
            };
            Ok(Parsed {
                events,
                agy_cursor: Some(agy_cursor),
                inbox: Some(make_inbox(slot, false, new_prompt)),
            })
        }
        "PostInvocation" => Ok(Parsed {
            events: Vec::new(),
            agy_cursor: None,
            inbox: Some(make_inbox(None, false, false)),
        }),
        "PreToolUse" | "PostToolUse" => {
            let empty_obj = JsonObject::new();
            let call = raw
                .get("toolCall")
                .and_then(Value::as_object)
                .unwrap_or(&empty_obj);
            if native_event == "PostToolUse" && !string_or(raw.get("error"), "").is_empty() {
                return Ok(Parsed {
                    events: Vec::new(),
                    agy_cursor: None,
                    inbox: Some(make_inbox(None, false, false)),
                });
            }
            let name = string_or(call.get("name"), "");
            let args = call
                .get("args")
                .and_then(Value::as_object)
                .unwrap_or(&empty_obj);
            let tc = tool_call(Agent::Agy, name, args, &cwd, raw, paths)?;
            let kind = if native_event == "PreToolUse" {
                EventKind::PreTool(tc)
            } else {
                EventKind::PostTool(tc)
            };
            Ok(Parsed {
                events: vec![make_event(kind)],
                agy_cursor: None,
                inbox: Some(make_inbox(None, false, false)),
            })
        }
        "Stop" => {
            if raw.get("terminationReason").and_then(Value::as_str) != Some("NO_TOOL_CALL") {
                return Ok(Parsed {
                    events: Vec::new(),
                    agy_cursor: None,
                    inbox: Some(make_inbox(None, false, false)),
                });
            }
            let (message, continued) = from_agy_transcript(
                transcript_path.as_deref(),
                paths,
                agy_state_record(native_event, &conversation_id),
                agy_turn_end,
            )
            .unwrap_or_else(|| (String::new(), !is_nullish_or_zero(raw.get("executionNum"))));
            Ok(Parsed {
                events: vec![make_event(EventKind::Stop {
                    last_assistant_message: message,
                    stop_hook_active: continued,
                })],
                agy_cursor: None,
                inbox: Some(make_inbox(Some(HookEventName::Stop), false, false)),
            })
        }
        _ => Ok(Parsed::nothing()),
    }
}

pub(super) fn render_agy(
    native_event: &str,
    raw: &JsonObject,
    decisions: &[Decision],
    parsed: &Parsed,
    paths: &RunnerPaths,
) -> String {
    let conversation_id = string_or(raw.get("conversationId"), "");
    let contexts: Vec<&str> = decisions
        .iter()
        .filter_map(|d| d.context.as_deref())
        .collect();
    let block_reason = decisions.iter().find_map(|d| d.block_reason.as_deref());
    let record = agy_state_record(native_event, conversation_id);
    let pending = || take_agy_pending(paths, conversation_id, &record);

    match native_event {
        "SessionStart" | "PreInvocation" => {
            let mut steps: Vec<Value> = Vec::new();
            if native_event == "PreInvocation" {
                for ctx in pending() {
                    steps.push(agy_system_message(&ctx));
                }
            }
            for ctx in contexts {
                steps.push(agy_system_message(ctx));
            }
            if let Some(cursor) = parsed.agy_cursor {
                or_logged(
                    paths,
                    record.clone(),
                    AGY_STATE_PROBLEM,
                    || save_agy_cursor(paths, conversation_id, cursor),
                    (),
                );
            }
            match block_reason {
                None => agy_injection(steps, None),
                Some(reason) => {
                    steps.push(json!({ "errorMessage": { "userMessage": reason } }));
                    agy_injection(
                        steps,
                        Some((
                            "terminationBehavior",
                            Value::String("terminate".to_string()),
                        )),
                    )
                }
            }
        }
        "PostInvocation" => {
            let steps = pending()
                .into_iter()
                .map(|c| agy_system_message(&c))
                .collect();
            agy_injection(steps, None)
        }
        "PreToolUse" => match block_reason {
            None => AGY_NEUTRAL_PRETOOL.to_string(),
            Some(reason) => serde_json::to_string(&json!({
                "decision": "deny",
                "reason": reason,
            }))
            .unwrap_or_else(|_| AGY_NEUTRAL_PRETOOL.to_string()),
        },
        "PostToolUse" => {
            let empty_obj = JsonObject::new();
            let call = raw
                .get("toolCall")
                .and_then(Value::as_object)
                .unwrap_or(&empty_obj);
            let step_idx = raw
                .get("stepIdx")
                .and_then(|v| {
                    v.as_i64()
                        .or_else(|| v.as_f64().filter(|f| f.is_finite()).map(|f| f as i64))
                })
                .unwrap_or(0);
            let call_id = string_or(call.get("id"), "");
            for ctx in contexts {
                or_logged(
                    paths,
                    record.clone(),
                    AGY_STATE_PROBLEM,
                    || put_agy_pending(paths, conversation_id, step_idx, call_id, ctx),
                    (),
                );
            }
            "{}".to_string()
        }
        "Stop" => match block_reason {
            None => "{}".to_string(),
            Some(reason) => serde_json::to_string(&json!({
                "decision": "continue",
                "reason": reason,
            }))
            .unwrap_or_else(|_| "{}".to_string()),
        },
        _ => "{}".to_string(),
    }
}
