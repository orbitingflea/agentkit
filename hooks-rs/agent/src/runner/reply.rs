use super::exec::{
    is_gone, make_empty_folder, run_child_with_timeout, ChildOutcome, MAX_HOOK_OUTPUT_BYTES,
};
use super::handoff::fit_context;
use super::parts::{own_executable, part_names};
use super::rules::{hook_label, resolve_program};
use crate::adapters::{EventWithoutLaunch, SessionEvent};
use crate::launch::{InboxRoute, LaunchContext};
use crate::shapes::{
    log_error, log_record, parse_json_lenient_surrogates, slice_utf16_safe, slice_utf16_tail,
    Decision, HookEventName, HookReply, LoadedRule, RunnerPaths,
};
use agentkit_hook_common::t3::js_trim;
use serde_json::Value;
use std::fs;

const DEFAULT_TIMEOUT_SECONDS: f64 = 10.0;

fn can_block(event: HookEventName) -> bool {
    matches!(
        event,
        HookEventName::PromptSubmit
            | HookEventName::PreTool
            | HookEventName::PermissionRequest
            | HookEventName::Stop
    )
}

fn can_context(event: HookEventName) -> bool {
    matches!(
        event,
        HookEventName::SessionStart
            | HookEventName::PromptSubmit
            | HookEventName::PostTool
            | HookEventName::PostCompact
    )
}

/// The reply of one hook program, or why it failed.
type HookResult = Result<Option<HookReply>, String>;

fn reply_on_stdout(stdout: &str) -> HookResult {
    let trimmed = js_trim(stdout);
    if trimmed.is_empty() {
        return Ok(None);
    }
    let output = parse_json_lenient_surrogates(stdout)
        .map_err(|_| format!("stdout is not JSON: {}", slice_utf16_safe(trimmed, 200)))?;
    if output.is_null() {
        return Ok(None);
    }
    if let Some(obj) = output.as_object() {
        let keys = obj.len();
        if keys == 2
            && obj.get("decision").and_then(Value::as_str) == Some("block")
            && obj
                .get("reason")
                .and_then(Value::as_str)
                .is_some_and(|r| !js_trim(r).is_empty())
        {
            let reason = js_trim(obj["reason"].as_str().unwrap_or("")).to_string();
            return Ok(Some(HookReply::Block { reason }));
        }
        if keys == 1
            && obj
                .get("context")
                .and_then(Value::as_str)
                .is_some_and(|c| !js_trim(c).is_empty())
        {
            let context = obj["context"].as_str().unwrap_or("").to_string();
            return Ok(Some(HookReply::AddContext { context }));
        }
    }
    Err(format!(
        "stdout is not a hook reply: {}",
        slice_utf16_safe(trimmed, 200)
    ))
}

fn interpret_hook_exit(event: HookEventName, code: i32, exit: &ChildOutcome) -> HookResult {
    let stderr = js_trim(&exit.stderr);
    let reply = match code {
        0 if exit.stdout_total > MAX_HOOK_OUTPUT_BYTES => {
            return Err(format!("stdout over {MAX_HOOK_OUTPUT_BYTES} bytes"));
        }
        0 => reply_on_stdout(&exit.stdout)?,
        2 if stderr.is_empty() => return Err("exit code 2 with nothing on stderr".to_string()),
        2 => Some(HookReply::Block {
            reason: stderr.to_string(),
        }),
        _ => {
            let tail = slice_utf16_tail(stderr, 500);
            return Err(format!("exit code {code}: {tail}"));
        }
    };
    match &reply {
        Some(HookReply::Block { .. }) if !can_block(event) => {
            Err(format!("{} cannot block", event.as_str()))
        }
        Some(HookReply::AddContext { .. }) if !can_context(event) => {
            Err(format!("{} cannot add context", event.as_str()))
        }
        _ => Ok(reply),
    }
}

fn run_hook(loaded: &LoadedRule, event_name: HookEventName, cwd: &str, stdin: &str) -> HookResult {
    let program = loaded
        .rule
        .command
        .first()
        .map(String::as_str)
        .unwrap_or("");
    let mut args: Vec<&str> = loaded
        .rule
        .command
        .get(1..)
        .unwrap_or(&[])
        .iter()
        .map(String::as_str)
        .collect();
    let timeout_seconds = loaded
        .rule
        .timeout_seconds
        .unwrap_or(DEFAULT_TIMEOUT_SECONDS);
    let empty_folder = if is_gone(cwd) {
        match make_empty_folder() {
            Ok(dir) => Some(dir),
            Err(err) => return Err(format!("could not start: {err}")),
        }
    } else {
        None
    };

    let run_dir = empty_folder.as_deref().unwrap_or(cwd);
    let mut resolved = resolve_program(program, &loaded.dir);
    if part_names().contains(&resolved.as_str()) {
        args.insert(0, program);
        resolved = own_executable();
    }
    let outcome = run_child_with_timeout(&resolved, &args, Some(run_dir), stdin, timeout_seconds);

    if let Some(dir) = &empty_folder {
        let _ = fs::remove_dir(dir);
    }
    if let Some(err) = outcome.spawn_error {
        return Err(format!("could not start: {err}"));
    }
    if outcome.timed_out {
        return Err(format!("timed out after {timeout_seconds} s"));
    }
    let Some(code) = outcome.code else {
        let signal = outcome.signal.unwrap_or_default();
        return Err(format!("ended by signal {signal}"));
    };
    interpret_hook_exit(event_name, code, &outcome)
}

pub(super) fn decide(
    event: &EventWithoutLaunch,
    launch_ctx: &mut LaunchContext,
    matching: &[&LoadedRule],
    paths: &RunnerPaths,
) -> (Vec<Option<HookReply>>, bool) {
    let inbox_target = match launch_ctx.inbox_route(&event.session_id) {
        InboxRoute::T3 { token, .. } => token.clone(),
        InboxRoute::None | InboxRoute::Session => None,
    };
    let automated = launch_ctx.automated(&event.session_id);
    let launch = launch_ctx.launch(&event.session_id);
    let payload = event.to_hook_event_json(launch, automated, inbox_target.as_deref());
    let Ok(stdin) = serde_json::to_string(&payload) else {
        return (Vec::new(), true);
    };
    let event_name = event.event_name();
    let cwd = event.cwd.as_str();

    let stdin_ref = stdin.as_str();
    let outcomes: Vec<HookResult> = if matching.len() <= 1 {
        matching
            .iter()
            .map(|rule| run_hook(rule, event_name, cwd, stdin_ref))
            .collect()
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = matching
                .iter()
                .map(|&rule| scope.spawn(move || run_hook(rule, event_name, cwd, stdin_ref)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("hook runner thread panicked".to_string()))
                })
                .collect()
        })
    };

    for (rule, outcome) in matching.iter().zip(outcomes.iter()) {
        let Err(failure) = outcome else {
            continue;
        };
        let label = hook_label(rule);
        let record = [("hook", label.as_str())]
            .into_iter()
            .chain(rule.project.as_deref().map(|project| ("project", project)))
            .chain([
                ("event", event_name.as_str()),
                ("agent", event.agent.as_str()),
                ("session_id", &event.session_id),
                ("problem", failure),
            ]);
        log_error(paths, log_record(record));
    }

    let failed = outcomes.iter().any(Result::is_err);
    let replies = outcomes.into_iter().map(|o| o.ok().flatten());
    (replies.collect(), failed)
}

pub(super) fn merge_replies(
    event: &SessionEvent,
    replies: &[Option<HookReply>],
    paths: &RunnerPaths,
) -> Decision {
    let reasons: Vec<&str> = replies
        .iter()
        .filter_map(|r| match r {
            Some(HookReply::Block { reason }) => Some(reason.as_str()),
            _ => None,
        })
        .collect();
    if !reasons.is_empty() {
        return Decision {
            event: event.event,
            block_reason: Some(reasons.join("\n\n")),
            context: None,
        };
    }
    let contexts: Vec<&str> = replies
        .iter()
        .filter_map(|r| match r {
            Some(HookReply::AddContext { context }) => Some(context.as_str()),
            _ => None,
        })
        .collect();
    let context = if contexts.is_empty() {
        None
    } else {
        Some(fit_context(event, &contexts.join("\n\n"), paths))
    };
    Decision {
        event: event.event,
        block_reason: None,
        context,
    }
}
