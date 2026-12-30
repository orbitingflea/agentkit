use super::codex::newest_compaction_is_audio_eviction;
use super::tools::{resolved_path, tool_call};
use super::{EventKind, EventWithoutLaunch, InboxEvent, Parsed, SessionEvent};
use crate::shapes::{
    or_logged, string_or, Agent, Decision, HookEventName, JsonObject, RunnerPaths,
};
use agentkit_hook_common::t3::try_current_dir_string;
use serde_json::{json, Value};

fn block_output(native_event: &str, event: HookEventName, reason: &str) -> Value {
    match event {
        HookEventName::PreTool => json!({
            "hookSpecificOutput": {
                "hookEventName": native_event,
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }),
        HookEventName::PermissionRequest => json!({
            "hookSpecificOutput": {
                "hookEventName": native_event,
                "decision": {
                    "behavior": "deny",
                    "message": reason,
                }
            }
        }),
        _ => json!({
            "decision": "block",
            "reason": reason,
        }),
    }
}

pub(super) fn parse_claude_like(
    agent: Agent,
    native_event: &str,
    raw: &JsonObject,
    paths: &RunnerPaths,
) -> Result<Parsed, String> {
    let session_id = string_or(raw.get("session_id"), "").to_string();
    let cwd = match raw.get("cwd").and_then(Value::as_str) {
        Some(c) => c.to_string(),
        None => try_current_dir_string().map_err(|e| e.to_string())?,
    };
    let transcript_path = resolved_path(raw.get("transcript_path"), &cwd)?;
    let turn_key = raw
        .get(if agent == Agent::Claude {
            "prompt_id"
        } else {
            "turn_id"
        })
        .and_then(Value::as_str)
        .map(ToString::to_string);

    let make_inbox =
        |slot: Option<HookEventName>, session_start: bool, starts_turn: bool| InboxEvent {
            session_id: session_id.clone(),
            cwd: cwd.clone(),
            transcript_path: transcript_path.clone(),
            turn_key: turn_key.clone(),
            session_start,
            starts_turn,
            slot: slot.map(|ev| SessionEvent {
                agent,
                event: ev,
                session_id: session_id.clone(),
            }),
        };
    let make_event = |kind: EventKind| EventWithoutLaunch {
        agent,
        session_id: session_id.clone(),
        cwd: cwd.clone(),
        transcript_path: transcript_path.clone(),
        kind,
    };

    match native_event {
        "SessionStart" => {
            let source = string_or(raw.get("source"), "");
            if source == "compact" {
                let audio_eviction = agent == Agent::Codex
                    && or_logged(
                        paths,
                        JsonObject::from_iter([
                            ("agent".to_string(), json!("codex")),
                            ("native_event".to_string(), json!(native_event)),
                            ("session_id".to_string(), json!(session_id)),
                        ]),
                        "the Codex rollout could not be read",
                        || newest_compaction_is_audio_eviction(transcript_path.as_deref()),
                        false,
                    );
                return Ok(Parsed {
                    events: if audio_eviction {
                        Vec::new()
                    } else {
                        vec![make_event(EventKind::PostCompact)]
                    },
                    agy_cursor: None,
                    inbox: Some(make_inbox(None, false, false)),
                });
            }
            let known = matches!(source, "startup" | "clear" | "resume");
            Ok(Parsed {
                events: if known {
                    vec![make_event(EventKind::SessionStart)]
                } else {
                    Vec::new()
                },
                agy_cursor: None,
                inbox: Some(make_inbox(None, true, true)),
            })
        }
        "UserPromptSubmit" => {
            let prompt = string_or(raw.get("prompt"), "").to_string();
            Ok(Parsed {
                events: vec![make_event(EventKind::PromptSubmit { prompt })],
                agy_cursor: None,
                inbox: Some(make_inbox(Some(HookEventName::PromptSubmit), false, true)),
            })
        }
        "PreToolUse" | "PermissionRequest" | "PostToolUse" => {
            let name = string_or(raw.get("tool_name"), "");
            let empty_args = JsonObject::new();
            let args = raw
                .get("tool_input")
                .and_then(Value::as_object)
                .unwrap_or(&empty_args);
            let tc = tool_call(agent, name, args, &cwd, raw, paths)?;
            let kind = match native_event {
                "PreToolUse" => EventKind::PreTool(tc),
                "PermissionRequest" => EventKind::PermissionRequest(tc),
                _ => EventKind::PostTool(tc),
            };
            let slot = if native_event == "PostToolUse" {
                Some(HookEventName::PostTool)
            } else {
                None
            };
            Ok(Parsed {
                events: vec![make_event(kind)],
                agy_cursor: None,
                inbox: Some(make_inbox(slot, false, false)),
            })
        }
        "Stop" => {
            let last_assistant_message =
                string_or(raw.get("last_assistant_message"), "").to_string();
            let stop_hook_active = raw.get("stop_hook_active") == Some(&Value::Bool(true));
            Ok(Parsed {
                events: vec![make_event(EventKind::Stop {
                    last_assistant_message,
                    stop_hook_active,
                })],
                agy_cursor: None,
                inbox: Some(make_inbox(Some(HookEventName::Stop), false, false)),
            })
        }
        _ => Ok(Parsed::nothing()),
    }
}

pub(super) fn render_claude_like(native_event: &str, decisions: &[Decision]) -> String {
    let Some(decision) = decisions.first() else {
        return String::new();
    };
    if let Some(reason) = &decision.block_reason {
        return serde_json::to_string(&block_output(native_event, decision.event, reason))
            .unwrap_or_default();
    }
    if let Some(context) = &decision.context {
        return serde_json::to_string(&json!({
            "hookSpecificOutput": {
                "hookEventName": native_event,
                "additionalContext": context,
            }
        }))
        .unwrap_or_default();
    }
    String::new()
}
