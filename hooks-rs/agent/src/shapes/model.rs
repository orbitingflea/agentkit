use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub type JsonObject = Map<String, Value>;

pub(crate) const MAX_HOOK_TIMEOUT_SECONDS: f64 = 590.0;
pub const MAX_SESSION_ID_BYTES: usize = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Agent {
    Claude,
    Codex,
    Agy,
}

impl Agent {
    pub const ALL: [Agent; 3] = [Agent::Claude, Agent::Codex, Agent::Agy];

    pub fn as_str(self) -> &'static str {
        match self {
            Agent::Claude => "claude",
            Agent::Codex => "codex",
            Agent::Agy => "agy",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|agent| agent.as_str() == s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentLaunch {
    InteractiveCli,
    HeadlessCli,
    Acp,
    Subagent,
    T3Thread,
    T3Delegate,
}

impl AgentLaunch {
    pub fn as_str(self) -> &'static str {
        match self {
            AgentLaunch::InteractiveCli => "interactive-cli",
            AgentLaunch::HeadlessCli => "headless-cli",
            AgentLaunch::Acp => "acp",
            AgentLaunch::Subagent => "subagent",
            AgentLaunch::T3Thread => "t3-thread",
            AgentLaunch::T3Delegate => "t3-delegate",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolClass {
    Shell,
    Edit,
    Read,
    Mcp,
    Unknown,
}

impl ToolClass {
    pub const ALL: [ToolClass; 5] = [
        ToolClass::Shell,
        ToolClass::Edit,
        ToolClass::Read,
        ToolClass::Mcp,
        ToolClass::Unknown,
    ];

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "shell" => Some(ToolClass::Shell),
            "edit" => Some(ToolClass::Edit),
            "read" => Some(ToolClass::Read),
            "mcp" => Some(ToolClass::Mcp),
            "unknown" => Some(ToolClass::Unknown),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEdit {
    pub file_path: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "tool_class", rename_all = "lowercase")]
pub enum ToolCall {
    Shell {
        command: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        persists_cwd: Option<bool>,
    },
    Edit {
        files: Vec<FileEdit>,
    },
    Read {
        file_path: String,
    },
    Mcp {
        server: String,
        tool: String,
        tool_input: JsonObject,
    },
    Unknown {
        tool_name: String,
    },
}

impl ToolCall {
    pub fn tool_class(&self) -> ToolClass {
        match self {
            ToolCall::Shell { .. } => ToolClass::Shell,
            ToolCall::Edit { .. } => ToolClass::Edit,
            ToolCall::Read { .. } => ToolClass::Read,
            ToolCall::Mcp { .. } => ToolClass::Mcp,
            ToolCall::Unknown { .. } => ToolClass::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HookEventName {
    SessionStart,
    PromptSubmit,
    PreTool,
    PermissionRequest,
    PostTool,
    Stop,
    PostCompact,
}

impl HookEventName {
    pub const ALL: [HookEventName; 7] = [
        HookEventName::SessionStart,
        HookEventName::PromptSubmit,
        HookEventName::PreTool,
        HookEventName::PermissionRequest,
        HookEventName::PostTool,
        HookEventName::Stop,
        HookEventName::PostCompact,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            HookEventName::SessionStart => "SessionStart",
            HookEventName::PromptSubmit => "PromptSubmit",
            HookEventName::PreTool => "PreTool",
            HookEventName::PermissionRequest => "PermissionRequest",
            HookEventName::PostTool => "PostTool",
            HookEventName::Stop => "Stop",
            HookEventName::PostCompact => "PostCompact",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|event| event.as_str() == s)
    }
}

fn serialize_whole_number<S>(value: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(v) if v.fract() == 0.0 => serializer.serialize_u64(*v as u64),
        _ => value.serialize(serializer),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct HookRule {
    pub(crate) events: Vec<HookEventName>,
    pub(crate) command: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_classes: Option<Vec<ToolClass>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) agents: Option<Vec<Agent>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) automated: Option<bool>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_whole_number"
    )]
    pub(crate) timeout_seconds: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HookReply {
    Block { reason: String },
    AddContext { context: String },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct LoadedRule {
    pub(crate) name: String,
    pub(crate) dir: String,
    pub(crate) project: Option<String>,
    pub(crate) rule: HookRule,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct RuleConflict {
    pub(crate) path: String,
    pub(crate) text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct RuleSet {
    pub(crate) rules: Vec<LoadedRule>,
    pub(crate) problems: Vec<String>,
    pub(crate) conflicts: Vec<RuleConflict>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Decision {
    pub(crate) event: HookEventName,
    pub(crate) block_reason: Option<String>,
    pub(crate) context: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerPaths {
    pub home: String,
    pub hooks_dir: String,
    pub state_dir: String,
    pub handoff_dir: String,
}
