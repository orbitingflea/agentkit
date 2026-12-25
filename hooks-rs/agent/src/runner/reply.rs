use super::exec::{
    is_gone, make_empty_folder, remove_empty_folder, run_child_with_timeout, MAX_HOOK_OUTPUT_BYTES,
};
use super::handoff::fit_context;
use super::parts::{own_executable, part_names};
use super::rules::{hook_label, resolve_program};
use crate::adapters::{EventWithoutLaunch, SessionEvent};
use crate::launch::{InboxRoute, LaunchContext};
use crate::shapes::{
    log_error, parse_json_lenient_surrogates, slice_utf16_safe, slice_utf16_tail, Decision,
    HookEventName, HookReply, JsonObject, LoadedRule, RunnerPaths,
};
use agentkit_hook_common::t3::js_trim;
use serde_json::Value;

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

struct HookExit {
    code: Option<i32>,
    stdout: String,
    stdout_over_cap: bool,
    stderr: String,
    problem: Option<String>,
}

struct HookOutcome {
    reply: Option<HookReply>,
    failure: Option<String>,
}

fn failed(msg: String) -> HookOutcome {
    HookOutcome {
        reply: None,
        failure: Some(msg),
    }
}

fn reply_on_stdout(stdout: &str) -> HookOutcome {
    let trimmed = js_trim(stdout);
    if trimmed.is_empty() {
        return HookOutcome {
            reply: None,
            failure: None,
        };
    }
    let output = match parse_json_lenient_surrogates(stdout) {
        Ok(val) => val,
        Err(_) => {
            return failed(format!(
                "stdout is not JSON: {}",
                slice_utf16_safe(trimmed, 200)
            ));
        }
    };
    if output.is_null() {
        return HookOutcome {
            reply: None,
            failure: None,
        };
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
            return HookOutcome {
                reply: Some(HookReply::Block { reason }),
                failure: None,
            };
        }
        if keys == 1
            && obj
                .get("context")
                .and_then(Value::as_str)
                .is_some_and(|c| !js_trim(c).is_empty())
        {
            let context = obj["context"].as_str().unwrap_or("").to_string();
            return HookOutcome {
                reply: Some(HookReply::AddContext { context }),
                failure: None,
            };
        }
    }
    failed(format!(
        "stdout is not a hook reply: {}",
        slice_utf16_safe(trimmed, 200)
    ))
}

fn interpret_hook_exit(event: HookEventName, exit: HookExit) -> HookOutcome {
    if let Some(problem) = exit.problem {
        return failed(problem);
    }
    if exit.code != Some(0) && exit.code != Some(2) {
        let code_str = exit
            .code
            .map(|c| c.to_string())
            .unwrap_or_else(|| "null".to_string());
        let tail = slice_utf16_tail(js_trim(&exit.stderr), 500);
        return failed(format!("exit code {code_str}: {tail}"));
    }
    if exit.code == Some(0) && exit.stdout_over_cap {
        return failed(format!("stdout over {MAX_HOOK_OUTPUT_BYTES} bytes"));
    }
    let reason = js_trim(&exit.stderr);
    if exit.code == Some(2) && reason.is_empty() {
        return failed("exit code 2 with nothing on stderr".to_string());
    }
    let outcome = if exit.code == Some(2) {
        HookOutcome {
            reply: Some(HookReply::Block {
                reason: reason.to_string(),
            }),
            failure: None,
        }
    } else {
        reply_on_stdout(&exit.stdout)
    };
    match &outcome.reply {
        Some(HookReply::Block { .. }) if !can_block(event) => {
            failed(format!("{} cannot block", event.as_str()))
        }
        Some(HookReply::AddContext { .. }) if !can_context(event) => {
            failed(format!("{} cannot add context", event.as_str()))
        }
        _ => outcome,
    }
}

fn run_hook(loaded: &LoadedRule, event_name: HookEventName, cwd: &str, stdin: &str) -> HookOutcome {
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
            Err(err) => return failed(format!("could not start: {err}")),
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
        remove_empty_folder(dir);
    }

    let problem = if let Some(err) = outcome.spawn_error {
        Some(format!("could not start: {err}"))
    } else if outcome.timed_out {
        Some(format!("timed out after {timeout_seconds} s"))
    } else if outcome.code.is_none() {
        let sig = outcome.signal.unwrap_or_else(|| "null".to_string());
        Some(format!("ended by signal {sig}"))
    } else {
        None
    };

    let exit = HookExit {
        code: outcome.code,
        stdout: outcome.stdout,
        stdout_over_cap: outcome.stdout_total > MAX_HOOK_OUTPUT_BYTES,
        stderr: outcome.stderr,
        problem,
    };
    interpret_hook_exit(event_name, exit)
}

pub(super) fn decide(
    event: &EventWithoutLaunch,
    launch_ctx: &mut LaunchContext,
    automated: bool,
    matching: &[&LoadedRule],
    paths: &RunnerPaths,
) -> (Vec<Option<HookReply>>, bool) {
    let inbox_target = match launch_ctx.inbox_route(&event.session_id) {
        InboxRoute::T3 { token, .. } => token.clone(),
        InboxRoute::None | InboxRoute::Session => None,
    };
    let launch = launch_ctx.launch(&event.session_id);
    let payload = event.to_hook_event_json(launch, automated, inbox_target.as_deref());
    let Ok(stdin) = serde_json::to_string(&payload) else {
        return (Vec::new(), true);
    };
    let event_name = event.event_name();
    let cwd = event.cwd.as_str();

    let stdin_ref = stdin.as_str();
    let outcomes: Vec<HookOutcome> = if matching.len() <= 1 {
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
                        .unwrap_or_else(|_| failed("hook runner thread panicked".to_string()))
                })
                .collect()
        })
    };

    for (rule, outcome) in matching.iter().zip(outcomes.iter()) {
        let Some(failure) = &outcome.failure else {
            continue;
        };
        let mut record = JsonObject::new();
        record.insert("hook".to_string(), Value::String(hook_label(rule)));
        if let Some(proj) = &rule.project {
            record.insert("project".to_string(), Value::String(proj.clone()));
        }
        record.insert(
            "event".to_string(),
            Value::String(event_name.as_str().to_string()),
        );
        record.insert(
            "agent".to_string(),
            Value::String(event.agent.as_str().to_string()),
        );
        record.insert(
            "session_id".to_string(),
            Value::String(event.session_id.clone()),
        );
        record.insert("problem".to_string(), Value::String(failure.clone()));
        log_error(paths, record);
    }

    let failed = outcomes.iter().any(|o| o.failure.is_some());
    (outcomes.into_iter().map(|o| o.reply).collect(), failed)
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
