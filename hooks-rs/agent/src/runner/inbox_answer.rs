use super::handoff::{fit_whole, inline_context_limit};
use crate::adapters::{InboxEvent, SessionEvent};
use crate::inbox::{
    inbox_root, inbox_target_has_work, sync_inbox, InboxCallTarget, InboxClaim, InboxDelivery,
    InboxFacts, InboxItem, InboxTargetInput,
};
use crate::launch::{is_native_subagent, t3_session, InboxRoute, LaunchContext, T3Identity};
use crate::shapes::{
    log_error, or_logged, state_folder_exists, utf16_len, Agent, AgentLaunch, Decision,
    HookEventName, HookReply, JsonObject, RunnerPaths,
};
use crate::transcript::InboxSlot;
use agentkit_hook_common::t3::js_trim;
use serde_json::Value;

const INBOX_RESERVED_CHARS: isize = 512;

fn inbox_context(item: &InboxItem) -> String {
    match item {
        InboxItem::Inline { text } => text.clone(),
        InboxItem::File { path, bytes } => {
            format!("[Message saved to {path} ({bytes} bytes); read that file.]")
        }
    }
}

fn format_inbox_batch(items: &[InboxItem], batch_id: &str) -> String {
    let body: Vec<String> = items.iter().map(inbox_context).collect();
    format!("[inbox:{batch_id}]\n{}", body.join("\n\n"))
}

pub(super) struct InboxAnswer {
    pub(super) event: SessionEvent,
    pub(super) decision: Decision,
    pub(super) delivery: InboxDelivery,
    pub(super) record: JsonObject,
}

#[allow(clippy::too_many_arguments)]
pub fn answer_inbox_needs_launch_detection(
    agent: Agent,
    inbox: &InboxEvent,
    raw: &JsonObject,
    slot: Option<InboxSlot>,
    t3_base_dir: Option<&str>,
    t3_thread_id: Option<&str>,
    automated: bool,
    paths: &RunnerPaths,
    record: &JsonObject,
) -> bool {
    if is_native_subagent(agent, raw, &inbox.session_id) {
        return false;
    }
    let facts = InboxFacts {
        agent,
        session_start: inbox.session_start,
        starts_turn: inbox.starts_turn,
        turn_key: inbox.turn_key.clone(),
        transcript_path: inbox.transcript_path.clone(),
    };
    let raw_target = InboxCallTarget::RawSessionId(inbox.session_id.clone());
    let raw_work = or_logged(
        paths,
        record.clone(),
        "inbox",
        || inbox_target_has_work(&raw_target, &facts, slot, Some(&paths.home)),
        false,
    );
    if raw_work {
        return true;
    }
    if automated {
        return false;
    }
    match (t3_base_dir, t3_thread_id) {
        (Some(base), Some(tid)) => {
            let cand = InboxCallTarget::Standard(InboxTargetInput::T3 {
                thread_id: tid.to_string(),
                base_dir: Some(base.to_string()),
            });
            or_logged(
                paths,
                record.clone(),
                "inbox",
                || inbox_target_has_work(&cand, &facts, slot, Some(&paths.home)),
                false,
            )
        }
        _ => false,
    }
}

pub(super) fn answer_inbox(
    agent: Agent,
    inbox: &InboxEvent,
    results: &[(SessionEvent, Vec<Option<HookReply>>)],
    raw: &JsonObject,
    launch_ctx: &mut LaunchContext<'_>,
    paths: &RunnerPaths,
) -> Option<InboxAnswer> {
    if js_trim(&inbox.session_id).is_empty() {
        return None;
    }
    let blocked = results.iter().any(|(_, replies)| {
        replies
            .iter()
            .any(|r| matches!(r, Some(HookReply::Block { .. })))
    });
    let slot = if blocked { None } else { inbox.slot.as_ref() };
    let slot_kind = slot.map(|s| match s.event {
        HookEventName::Stop => InboxSlot::Stop,
        HookEventName::PromptSubmit => InboxSlot::PromptSubmit,
        _ => InboxSlot::PostTool,
    });

    let mut record = JsonObject::new();
    record.insert(
        "agent".to_string(),
        Value::String(agent.as_str().to_string()),
    );
    if let Some(s) = slot {
        record.insert(
            "event".to_string(),
            Value::String(s.event.as_str().to_string()),
        );
    }
    record.insert(
        "session_id".to_string(),
        Value::String(inbox.session_id.clone()),
    );

    // I4: Bounded idle-path I/O & fail-safe inbox pre-check before get_launch() even with T3CODE_BASE_DIR.
    let inbox_dir_exists = or_logged(
        paths,
        record.clone(),
        "inbox",
        || state_folder_exists(paths, &inbox_root(paths)),
        false,
    );
    if !inbox_dir_exists {
        return None;
    }

    let raw_base_dir = std::env::var("T3CODE_BASE_DIR")
        .ok()
        .map(|v| js_trim(&v).to_string())
        .filter(|v| !v.is_empty());
    let maybe_t3 = raw_base_dir.is_some() || launch_ctx.is_detected();
    if let Some(base_dir) = raw_base_dir
        .as_deref()
        .filter(|_| !launch_ctx.is_detected())
    {
        let identity = t3_session(
            agent,
            raw,
            &inbox.session_id,
            std::env::var("T3CODE_SESSION").ok().as_deref(),
            base_dir,
        );
        let thread_id = match &identity {
            T3Identity::Session(s) if !s.scheduled_fresh => Some(s.thread_id.as_str()),
            _ => None,
        };
        let automated = std::env::var("AGENTKIT_AUTOMATED").as_deref() == Ok("1");
        if !answer_inbox_needs_launch_detection(
            agent,
            inbox,
            raw,
            slot_kind,
            Some(base_dir),
            thread_id,
            automated,
            paths,
            &record,
        ) {
            return None;
        }
    }

    let contexts: Vec<String> = slot
        .and_then(|s| results.iter().find(|(ev, _)| ev.event == s.event))
        .map(|(_, replies)| {
            replies
                .iter()
                .filter_map(|r| match r {
                    Some(HookReply::AddContext { context }) => Some(context.clone()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let used: usize = contexts.iter().map(|c| utf16_len(c)).sum();
    let inline_budget_chars =
        (inline_context_limit(agent) as isize - used as isize - INBOX_RESERVED_CHARS).max(0);

    let facts = InboxFacts {
        agent,
        session_start: inbox.session_start,
        starts_turn: inbox.starts_turn,
        turn_key: inbox.turn_key.clone(),
        transcript_path: inbox.transcript_path.clone(),
    };

    let make_claim = || -> Option<InboxClaim<'_>> {
        let s = slot?;
        let sk = slot_kind?;
        let ctx_ref = &contexts;
        Some(InboxClaim {
            slot: sk,
            inline_budget_chars,
            render: Box::new(move |items: &[InboxItem], batch_id: &str| {
                let mut parts = ctx_ref.clone();
                parts.push(format_inbox_batch(items, batch_id));
                fit_whole(s, &parts.join("\n\n"), paths)
            }),
        })
    };

    let try_sync =
        |target: &InboxCallTarget, permitted: &mut dyn FnMut() -> bool| -> Option<InboxDelivery> {
            let claim = make_claim();
            or_logged(
                paths,
                record.clone(),
                "inbox",
                || {
                    sync_inbox(
                        target,
                        &facts,
                        claim,
                        Some(&paths.home),
                        permitted,
                        |cause| {
                            let mut rec = record.clone();
                            rec.insert(
                                "problem".to_string(),
                                Value::String(format!("inbox: {cause}")),
                            );
                            log_error(paths, rec);
                        },
                    )
                },
                None,
            )
        };

    let raw_target = InboxCallTarget::RawSessionId(inbox.session_id.clone());

    let delivery = if maybe_t3 {
        match launch_ctx.inbox_route(&inbox.session_id).clone() {
            InboxRoute::None => return None,
            InboxRoute::T3 {
                base_dir,
                thread_id,
                token,
            } => {
                let t3_delivery = if token.is_some() {
                    let t3_target = InboxCallTarget::Standard(InboxTargetInput::T3 {
                        thread_id,
                        base_dir: Some(base_dir),
                    });
                    try_sync(&t3_target, &mut || true)
                } else {
                    None
                };
                if t3_delivery.is_some() {
                    t3_delivery
                } else {
                    try_sync(&raw_target, &mut || true)
                }
            }
            InboxRoute::Session => try_sync(&raw_target, &mut || true),
        }
    } else {
        try_sync(&raw_target, &mut || {
            launch_ctx.launch(&inbox.session_id).launch != AgentLaunch::Subagent
        })
    };

    let (Some(delivery), Some(slot_ev)) = (delivery, slot) else {
        return None;
    };
    let decision = if slot_ev.event == HookEventName::Stop {
        Decision {
            event: slot_ev.event,
            block_reason: Some(delivery.text.clone()),
            context: None,
        }
    } else {
        Decision {
            event: slot_ev.event,
            block_reason: None,
            context: Some(delivery.text.clone()),
        }
    };
    Some(InboxAnswer {
        event: slot_ev.clone(),
        decision,
        delivery,
        record,
    })
}
