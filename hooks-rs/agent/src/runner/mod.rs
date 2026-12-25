mod exec;
mod handoff;
mod inbox_answer;
mod parts;
mod reply;
mod rules;
mod t3_command;

pub use exec::{run_child_with_timeout, ChildOutcome};
pub use handoff::{fit_context, fit_whole, inline_context_limit};
pub use inbox_answer::answer_inbox_needs_launch_detection;
pub(crate) use parts::part_names;
pub use parts::{run_part, Part};
pub(crate) use rules::configured_rules;
pub use rules::{
    load_hook_rules, load_user_rules, parse_rule, resolve_program, rule_file, HookRules,
    UserRuleSet,
};
pub use t3_command::check_t3_command;

use crate::adapters::{neutral_output, parse_native_event, render_decisions, SessionEvent};
use crate::inbox::{sweep_old_inbox, InboxDelivery};
use crate::launch::{is_native_subagent, LaunchContext};
use crate::shapes::{
    log_error, log_record, or_logged, parse_json_unbounded_allow_overflow_null, runner_paths,
    Agent, Decision, HookEventName, HookReply, JsonObject, RunnerPaths,
};
use inbox_answer::{answer_inbox, InboxAnswer};
use reply::{decide, merge_replies};
use rules::select_rules;

pub struct HookRun {
    pub stdout: String,
    settlement: Option<(InboxDelivery, RunnerPaths, JsonObject)>,
}

impl HookRun {
    pub fn new(stdout: String) -> Self {
        Self {
            stdout,
            settlement: None,
        }
    }

    pub fn settle(&mut self, written: bool) {
        if let Some((delivery, paths, record)) = self.settlement.take() {
            or_logged(&paths, record, "inbox", || delivery.settle(written), ());
        }
    }
}

pub fn run_hooks_transaction(
    agent: Agent,
    native_event: &str,
    stdin_text: &str,
    home_folder: Option<&str>,
) -> HookRun {
    let paths = runner_paths(home_folder);
    let mut active_inbox: Option<InboxAnswer> = None;
    let result: Result<HookRun, String> = (|| {
        let parsed_json =
            parse_json_unbounded_allow_overflow_null(stdin_text).map_err(|e| e.to_string())?;
        let Some(raw) = parsed_json.as_object() else {
            return Err("the hook input is not a JSON object".to_string());
        };
        let parsed = parse_native_event(agent, native_event, raw, &paths)?;
        let automated = std::env::var("AGENTKIT_AUTOMATED").as_deref() == Ok("1");

        let mut launch_ctx = LaunchContext::new(agent, raw, &paths);

        let is_session_start = parsed
            .events
            .iter()
            .any(|e| e.event_name() == HookEventName::SessionStart);
        if is_session_start && !automated {
            if let Some(first) = parsed.events.first() {
                if !is_native_subagent(agent, raw, &first.session_id) {
                    or_logged(
                        &paths,
                        log_record([("agent", agent.as_str()), ("event", "SessionStart")]),
                        "inbox",
                        || {
                            sweep_old_inbox(Some(&paths.home), || {
                                launch_ctx.allows_session_start_sweep(&first.session_id)
                            })
                        },
                        (),
                    );
                }
            }
        }

        let mut results: Vec<(SessionEvent, Vec<Option<HookReply>>)> = Vec::new();
        if let Some(first) = parsed.events.first() {
            let HookRules { user, project } = load_hook_rules(&first.cwd, &paths);
            if native_event == "SessionStart" {
                let configs = user.config_problems.iter().map(|p| (&p.path, &p.text));
                let conflicts = user.conflicts.iter().map(|c| (&c.path, &c.text));
                let problems = configs
                    .chain(conflicts)
                    .map(|(path, text)| format!("{path}: {text}"))
                    .chain(user.problems.iter().chain(&project.problems).cloned());
                for problem in problems {
                    let record = [("agent", agent.as_str()), ("problem", &problem)];
                    log_error(&paths, log_record(record));
                }
            }
            let mut rules = user.rules;
            rules.extend(project.rules);

            for event in &parsed.events {
                let matching = select_rules(&rules, event, automated);
                if matching.is_empty() {
                    continue;
                }
                let (replies, _) = decide(event, &mut launch_ctx, automated, &matching, &paths);
                results.push((event.session_event(), replies));
            }
        }

        if let Some(ref inbox_event) = parsed.inbox {
            active_inbox = answer_inbox(agent, inbox_event, &results, raw, &mut launch_ctx, &paths);
        }

        let mut decisions: Vec<Decision> = results
            .iter()
            .map(|(ev, replies)| {
                if let Some(ref carrier) = active_inbox {
                    if ev.event == carrier.event.event {
                        return carrier.decision.clone();
                    }
                }
                merge_replies(ev, replies, &paths)
            })
            .collect();
        if let Some(ref carrier) = active_inbox {
            if !results
                .iter()
                .any(|(ev, _)| ev.event == carrier.event.event)
            {
                decisions.push(carrier.decision.clone());
            }
        }

        let stdout = render_decisions(agent, native_event, raw, &decisions, &parsed, &paths);
        match active_inbox.take() {
            Some(carrier) => Ok(HookRun {
                stdout,
                settlement: Some((carrier.delivery, paths.clone(), carrier.record)),
            }),
            None => Ok(HookRun::new(stdout)),
        }
    })();

    match result {
        Ok(run) => run,
        Err(cause) => {
            if let Some(carrier) = active_inbox.take() {
                or_logged(
                    &paths,
                    carrier.record,
                    "inbox",
                    || carrier.delivery.settle(false),
                    (),
                );
            }
            let record = [
                ("agent", agent.as_str()),
                ("native_event", native_event),
                ("problem", &format!("runner error: {cause}")),
            ];
            log_error(&paths, log_record(record));
            HookRun::new(neutral_output(agent, native_event).to_string())
        }
    }
}

pub fn run_hooks(
    agent: Agent,
    native_event: &str,
    stdin_text: &str,
    home_folder: Option<&str>,
) -> String {
    let mut run = run_hooks_transaction(agent, native_event, stdin_text, home_folder);
    run.settle(true);
    run.stdout
}
