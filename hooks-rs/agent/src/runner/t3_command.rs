use super::{decide, load_hook_rules, merge_replies, select_rules, HookRules};
use crate::adapters::{EventKind, EventWithoutLaunch};
use crate::launch::{Launch, LaunchContext};
use crate::shapes::{runner_paths, slice_utf16_safe, Agent, AgentLaunch, JsonObject, ToolCall};
use agentkit_hook_common::t3::{canonicalize_base_dir, js_trim};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    v: u8,
    tool: String,
    environment_id: String,
    thread_id: String,
    session_id: String,
    run_id: Value,
    provider_instance_id: String,
    provider: Value,
    runtime_mode: String,
    interaction_mode: String,
    subagent: bool,
    scheduled_fresh: Option<bool>,
    command: String,
    cwd: String,
}

fn present(text: &str) -> bool {
    !text.trim().is_empty() && !text.contains('\0')
}

impl Request {
    fn into_event(self) -> Option<(EventWithoutLaunch, Launch)> {
        let cwd = std::env::current_dir().ok()?;
        if self.v != 1
            || !matches!(self.tool.as_str(), "bash" | "t3_background_job_start")
            || !present(&self.environment_id)
            || !present(&self.thread_id)
            || !present(&self.session_id)
            || !(self.run_id.is_null() || self.run_id.as_str().is_some_and(present))
            || !present(&self.provider_instance_id)
            || self.runtime_mode != "full-access"
            || self.interaction_mode != "default"
            || !present(&self.command)
            || !Path::new(&self.cwd).is_absolute()
            || std::fs::canonicalize(&self.cwd).ok()? != cwd
        {
            return None;
        }
        // Drivers without a native profile use the same shell checks as Codex.
        let agent = match &self.provider {
            Value::String(name) if name == "claudeAgent" => Agent::Claude,
            Value::String(name) if name == "antigravity" => Agent::Agy,
            Value::String(_) | Value::Null => Agent::Codex,
            _ => return None,
        };
        let event = EventWithoutLaunch {
            agent,
            session_id: self.session_id,
            cwd: cwd.to_str()?.to_owned(),
            transcript_path: None,
            kind: EventKind::PreTool(ToolCall::Shell {
                command: self.command,
                persists_cwd: Some(false),
            }),
        };
        let t3_run_id = (self.scheduled_fresh == Some(true))
            .then(|| self.run_id.as_str().map(str::to_owned))
            .flatten();
        // T3 supplies the verified caller directly. The parent here is the server.
        let launch = Launch {
            launch: if self.subagent {
                AgentLaunch::T3Delegate
            } else {
                AgentLaunch::T3Thread
            },
            t3_thread_id: Some(self.thread_id),
            scheduled_fresh: self.scheduled_fresh,
            t3_run_id,
            t3_base_dir: std::env::var("T3CODE_BASE_DIR")
                .ok()
                .as_deref()
                .map(js_trim)
                .filter(|base| !base.is_empty())
                .map(canonicalize_base_dir),
        };
        Some((event, launch))
    }
}

pub fn check_t3_command(input: impl std::io::Read, home: Option<&str>) -> Option<Value> {
    // Serde also accepts positional arrays for structs. T3 sends a named object.
    let input = std::io::read_to_string(input).ok()?;
    if !input.trim_start().starts_with('{') {
        return None;
    }
    let request: Request = serde_json::from_str(&input).ok()?;
    let (event, launch) = request.into_event()?;
    let paths = runner_paths(home);
    let HookRules { user, project } = load_hook_rules(&event.cwd, &paths);
    if !user.config_problems.is_empty()
        || !user.conflicts.is_empty()
        || !user.problems.is_empty()
        || !project.problems.is_empty()
    {
        return None;
    }
    let automated = std::env::var("AGENTKIT_AUTOMATED").as_deref() == Ok("1");
    let mut rules = user.rules;
    rules.extend(project.rules);
    let matching = select_rules(&rules, &event, automated);
    if matching.is_empty() {
        return None;
    }
    let raw = JsonObject::new();
    let mut launch_ctx = LaunchContext::with_launch(event.agent, &raw, &paths, launch);
    let (replies, failed) = decide(&event, &mut launch_ctx, automated, &matching, &paths);
    if failed {
        return None;
    }
    let decision = merge_replies(&event.session_event(), &replies, &paths);
    Some(match decision.block_reason {
        // T3 displays at most 500 UTF-16 units and rejects oversized responses.
        Some(reason) => json!({"decision": "deny", "reason": slice_utf16_safe(&reason, 500)}),
        None => json!({"decision": "allow"}),
    })
}
