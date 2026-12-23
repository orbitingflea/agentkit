use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub type JsonObject = Map<String, Value>;

pub const MAX_HOOK_TIMEOUT_SECONDS: f64 = 590.0;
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
        match s {
            "claude" => Some(Agent::Claude),
            "codex" => Some(Agent::Codex),
            "agy" => Some(Agent::Agy),
            _ => None,
        }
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
        match s {
            "SessionStart" => Some(HookEventName::SessionStart),
            "PromptSubmit" => Some(HookEventName::PromptSubmit),
            "PreTool" => Some(HookEventName::PreTool),
            "PermissionRequest" => Some(HookEventName::PermissionRequest),
            "PostTool" => Some(HookEventName::PostTool),
            "Stop" => Some(HookEventName::Stop),
            "PostCompact" => Some(HookEventName::PostCompact),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HookRule {
    pub events: Vec<HookEventName>,
    pub command: Vec<String>,
    pub tool_classes: Option<Vec<ToolClass>>,
    pub agents: Option<Vec<Agent>>,
    pub automated: Option<bool>,
    pub timeout_seconds: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookReply {
    Block { reason: String },
    AddContext { context: String },
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedRule {
    pub name: String,
    pub dir: String,
    pub project: Option<String>,
    pub rule: HookRule,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleConflict {
    pub path: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuleSet {
    pub rules: Vec<LoadedRule>,
    pub problems: Vec<String>,
    pub conflicts: Vec<RuleConflict>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub event: HookEventName,
    pub block_reason: Option<String>,
    pub context: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerPaths {
    pub home: String,
    pub hooks_dir: String,
    pub state_dir: String,
    pub handoff_dir: String,
}
