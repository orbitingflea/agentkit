mod agy;
mod claude_like;
mod tools;

pub use agy::is_agy_compact_command;
pub use tools::try_codex_patch_files;

use crate::launch::Launch;
use crate::shapes::{Agent, Decision, HookEventName, JsonObject, RunnerPaths, ToolCall, ToolClass};
use serde_json::Value;

const AGY_NEUTRAL_PRETOOL: &str = "{\"decision\":\"allow\"}";

#[derive(Debug, Clone, PartialEq)]
pub struct SessionEvent {
    pub agent: Agent,
    pub event: HookEventName,
    pub session_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EventWithoutLaunch {
    pub agent: Agent,
    pub session_id: String,
    pub cwd: String,
    pub transcript_path: Option<String>,
    pub kind: EventKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EventKind {
    SessionStart,
    PromptSubmit {
        prompt: String,
    },
    PreTool(ToolCall),
    PermissionRequest(ToolCall),
    PostTool(ToolCall),
    Stop {
        last_assistant_message: String,
        stop_hook_active: bool,
    },
    PostCompact,
}

impl EventWithoutLaunch {
    pub fn event_name(&self) -> HookEventName {
        match &self.kind {
            EventKind::SessionStart => HookEventName::SessionStart,
            EventKind::PromptSubmit { .. } => HookEventName::PromptSubmit,
            EventKind::PreTool(_) => HookEventName::PreTool,
            EventKind::PermissionRequest(_) => HookEventName::PermissionRequest,
            EventKind::PostTool(_) => HookEventName::PostTool,
            EventKind::Stop { .. } => HookEventName::Stop,
            EventKind::PostCompact => HookEventName::PostCompact,
        }
    }

    pub fn tool_class(&self) -> Option<ToolClass> {
        match &self.kind {
            EventKind::PreTool(tc) | EventKind::PermissionRequest(tc) | EventKind::PostTool(tc) => {
                Some(tc.tool_class())
            }
            _ => None,
        }
    }

    pub fn session_event(&self) -> SessionEvent {
        SessionEvent {
            agent: self.agent,
            event: self.event_name(),
            session_id: self.session_id.clone(),
        }
    }

    pub fn to_hook_event_json(
        &self,
        launch: &Launch,
        automated: bool,
        inbox_target: Option<&str>,
    ) -> Value {
        let mut obj = JsonObject::new();
        obj.insert(
            "agent".to_string(),
            Value::String(self.agent.as_str().to_string()),
        );
        obj.insert(
            "session_id".to_string(),
            Value::String(self.session_id.clone()),
        );
        obj.insert("cwd".to_string(), Value::String(self.cwd.clone()));
        if let Some(tp) = &self.transcript_path {
            obj.insert("transcript_path".to_string(), Value::String(tp.clone()));
        }
        match &self.kind {
            EventKind::SessionStart => {
                obj.insert(
                    "event".to_string(),
                    Value::String("SessionStart".to_string()),
                );
            }
            EventKind::PromptSubmit { prompt } => {
                obj.insert(
                    "event".to_string(),
                    Value::String("PromptSubmit".to_string()),
                );
                obj.insert("prompt".to_string(), Value::String(prompt.clone()));
            }
            EventKind::PreTool(tc) => {
                insert_tool_call(&mut obj, tc);
                obj.insert("event".to_string(), Value::String("PreTool".to_string()));
            }
            EventKind::PermissionRequest(tc) => {
                insert_tool_call(&mut obj, tc);
                obj.insert(
                    "event".to_string(),
                    Value::String("PermissionRequest".to_string()),
                );
            }
            EventKind::PostTool(tc) => {
                insert_tool_call(&mut obj, tc);
                obj.insert("event".to_string(), Value::String("PostTool".to_string()));
            }
            EventKind::Stop {
                last_assistant_message,
                stop_hook_active,
            } => {
                obj.insert("event".to_string(), Value::String("Stop".to_string()));
                obj.insert(
                    "last_assistant_message".to_string(),
                    Value::String(last_assistant_message.clone()),
                );
                obj.insert(
                    "stop_hook_active".to_string(),
                    Value::Bool(*stop_hook_active),
                );
            }
            EventKind::PostCompact => {
                obj.insert(
                    "event".to_string(),
                    Value::String("PostCompact".to_string()),
                );
            }
        }
        obj.insert(
            "launch".to_string(),
            Value::String(launch.launch.as_str().to_string()),
        );
        if let Some(tid) = &launch.t3_thread_id {
            obj.insert("t3_thread_id".to_string(), Value::String(tid.clone()));
        }
        if launch.scheduled_fresh == Some(true) {
            obj.insert("scheduled_fresh".to_string(), Value::Bool(true));
            if let Some(base_dir) = &launch.t3_base_dir {
                obj.insert("t3_base_dir".to_string(), Value::String(base_dir.clone()));
            }
            if let Some(run_id) = &launch.t3_run_id {
                obj.insert("t3_run_id".to_string(), Value::String(run_id.clone()));
            }
        }
        if let Some(target) = inbox_target {
            obj.insert(
                "inbox_target".to_string(),
                Value::String(target.to_string()),
            );
        }
        obj.insert("automated".to_string(), Value::Bool(automated));
        Value::Object(obj)
    }
}

fn insert_tool_call(obj: &mut JsonObject, tc: &ToolCall) {
    match tc {
        ToolCall::Shell {
            command,
            persists_cwd,
        } => {
            obj.insert("tool_class".to_string(), Value::String("shell".to_string()));
            obj.insert("command".to_string(), Value::String(command.clone()));
            if let Some(persists) = persists_cwd {
                obj.insert("persists_cwd".to_string(), Value::Bool(*persists));
            }
        }
        ToolCall::Edit { files } => {
            obj.insert("tool_class".to_string(), Value::String("edit".to_string()));
            let arr = files
                .iter()
                .map(|f| {
                    let mut m = JsonObject::new();
                    m.insert("file_path".to_string(), Value::String(f.file_path.clone()));
                    Value::Object(m)
                })
                .collect();
            obj.insert("files".to_string(), Value::Array(arr));
        }
        ToolCall::Read { file_path } => {
            obj.insert("tool_class".to_string(), Value::String("read".to_string()));
            obj.insert("file_path".to_string(), Value::String(file_path.clone()));
        }
        ToolCall::Mcp {
            server,
            tool,
            tool_input,
        } => {
            obj.insert("tool_class".to_string(), Value::String("mcp".to_string()));
            obj.insert("server".to_string(), Value::String(server.clone()));
            obj.insert("tool".to_string(), Value::String(tool.clone()));
            obj.insert("tool_input".to_string(), Value::Object(tool_input.clone()));
        }
        ToolCall::Unknown { tool_name } => {
            obj.insert(
                "tool_class".to_string(),
                Value::String("unknown".to_string()),
            );
            obj.insert("tool_name".to_string(), Value::String(tool_name.clone()));
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct InboxEvent {
    pub session_id: String,
    pub cwd: String,
    pub transcript_path: Option<String>,
    pub turn_key: Option<String>,
    pub session_start: bool,
    pub starts_turn: bool,
    pub slot: Option<SessionEvent>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub events: Vec<EventWithoutLaunch>,
    pub agy_cursor: Option<i64>,
    pub inbox: Option<InboxEvent>,
}

impl Parsed {
    fn nothing() -> Self {
        Self {
            events: Vec::new(),
            agy_cursor: None,
            inbox: None,
        }
    }
}

pub fn parse_native_event(
    agent: Agent,
    native_event: &str,
    raw: &JsonObject,
    paths: &RunnerPaths,
) -> Result<Parsed, String> {
    match agent {
        Agent::Claude | Agent::Codex => {
            claude_like::parse_claude_like(agent, native_event, raw, paths)
        }
        Agent::Agy => agy::parse_agy(native_event, raw, paths),
    }
}

pub fn render_decisions(
    agent: Agent,
    native_event: &str,
    raw: &JsonObject,
    decisions: &[Decision],
    parsed: &Parsed,
    paths: &RunnerPaths,
) -> String {
    match agent {
        Agent::Claude | Agent::Codex => claude_like::render_claude_like(native_event, decisions),
        Agent::Agy => agy::render_agy(native_event, raw, decisions, parsed, paths),
    }
}

pub fn neutral_output(agent: Agent, native_event: &str) -> &'static str {
    match agent {
        Agent::Agy => {
            if native_event == "PreToolUse" {
                AGY_NEUTRAL_PRETOOL
            } else {
                "{}"
            }
        }
        Agent::Claude | Agent::Codex => "",
    }
}
