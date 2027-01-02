mod argv;
mod process;

use crate::shapes::{
    encode_t3_inbox_target, log_record, or_logged, path_basename, path_join3, string_or, Agent,
    AgentLaunch, JsonObject, RunnerPaths,
};
use agentkit_hook_common::files::open_regular;
use agentkit_hook_common::is_missing_file;
use agentkit_hook_common::t3::{canonicalize_base_dir, js_trim, sha256_hex};
use argv::{is_acp, is_headless};
use process::{agent_process, read_process};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::OpenOptions;

pub use argv::{is_t3_launcher_proxy, is_t3_managed_argv, is_t3_server_process, program_name};
pub use process::{
    agent_process_from, has_direct_t3_server_ancestor, parse_linux_cmdline, parse_linux_stat_ppid,
    parse_macos_procargs2, parse_ps_output, ProcessEntry,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub launch: AgentLaunch,
    pub t3_thread_id: Option<String>,
    pub t3_base_dir: Option<String>,
    pub scheduled_fresh: Option<bool>,
    pub scheduled_turn: bool,
    pub t3_run_id: Option<String>,
}

impl Launch {
    pub fn t3_main(&self) -> Option<(&str, &str)> {
        if matches!(self.launch, AgentLaunch::T3Thread | AgentLaunch::T3Delegate) {
            if let (Some(tid), Some(base_dir)) =
                (self.t3_thread_id.as_deref(), self.t3_base_dir.as_deref())
            {
                return Some((base_dir, tid));
            }
        }
        None
    }

    pub fn is_fast_voice_agent(&self) -> bool {
        self.t3_thread_id
            .as_deref()
            .is_some_and(|id| id.starts_with(VOICE_FAST_THREAD_PREFIX))
    }
}

pub(crate) fn launched_by_program() -> bool {
    std::env::var("AGENTKIT_AUTOMATED").as_deref() == Ok("1")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboxRoute {
    None,
    Session,
    T3 {
        base_dir: String,
        thread_id: String,
        token: Option<String>,
    },
}

pub struct LaunchContext<'a> {
    agent: Agent,
    raw: &'a JsonObject,
    paths: &'a RunnerPaths,
    launch: Option<Launch>,
    inbox_route: Option<InboxRoute>,
}

impl<'a> LaunchContext<'a> {
    pub fn new(agent: Agent, raw: &'a JsonObject, paths: &'a RunnerPaths) -> Self {
        Self {
            agent,
            raw,
            paths,
            launch: None,
            inbox_route: None,
        }
    }

    pub fn with_launch(
        agent: Agent,
        raw: &'a JsonObject,
        paths: &'a RunnerPaths,
        launch: Launch,
    ) -> Self {
        Self {
            agent,
            raw,
            paths,
            launch: Some(launch),
            inbox_route: None,
        }
    }

    pub fn is_detected(&self) -> bool {
        self.launch.is_some()
    }

    pub fn launch(&mut self, session_id: &str) -> &Launch {
        self.launch
            .get_or_insert_with(|| detect_launch(self.agent, self.raw, session_id))
    }

    /// Whether the session works unseen: a program launched it, or it is T3's fast voice agent.
    pub fn automated(&mut self, session_id: &str) -> bool {
        launched_by_program() || self.launch(session_id).is_fast_voice_agent()
    }

    pub fn allows_session_start_sweep(&mut self, session_id: &str) -> bool {
        let launch = self.launch(session_id);
        match launch.launch {
            AgentLaunch::Subagent => false,
            AgentLaunch::T3Thread | AgentLaunch::T3Delegate => {
                launch.scheduled_fresh == Some(false) && !launch.is_fast_voice_agent()
            }
            _ => true,
        }
    }

    pub fn inbox_route(&mut self, session_id: &str) -> &InboxRoute {
        if self.inbox_route.is_none() {
            let route = self.resolve_inbox_route(session_id);
            self.inbox_route = Some(route);
        }
        self.inbox_route.as_ref().unwrap()
    }

    fn resolve_inbox_route(&mut self, session_id: &str) -> InboxRoute {
        let launch = self.launch(session_id).clone();
        if launch.launch == AgentLaunch::Subagent {
            return InboxRoute::None;
        }
        let Some((base_dir, thread_id)) = launch.t3_main() else {
            return InboxRoute::Session;
        };
        if launch.scheduled_fresh != Some(false) {
            return InboxRoute::Session;
        }
        let session = Some(session_id).filter(|id| !id.is_empty());
        let rec = log_record(
            [("agent", self.agent.as_str())]
                .into_iter()
                .chain(session.map(|id| ("session_id", id))),
        );
        let token = or_logged(
            self.paths,
            rec,
            "inbox target",
            || encode_t3_inbox_target(base_dir, thread_id).map(Some),
            None,
        );
        InboxRoute::T3 {
            base_dir: base_dir.to_string(),
            thread_id: thread_id.to_string(),
            token,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LaunchFacts<'a> {
    pub agent: Agent,
    pub raw: &'a JsonObject,
    pub session_id: &'a str,
    pub env: &'a HashMap<String, String>,
    pub agent_argv: Option<Vec<String>>,
    pub parent_argv: Option<Vec<String>>,
    pub t3_server_verified: bool,
    pub canonical_base_dir: Option<String>,
}

const DELEGATED_THREAD_PREFIX: &str = "thread:delegated-task:";
const VOICE_FAST_THREAD_PREFIX: &str = "voice-fast:";

fn non_empty_value(v: Option<&Value>) -> bool {
    v.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

/// Parses `^rollout-\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d-([^_]+)(?:_[^_]+)?\.jsonl(?:\.zst)?$`.
fn codex_rollout_session_id(filename: &str) -> Option<&str> {
    let body = filename
        .strip_suffix(".jsonl.zst")
        .or_else(|| filename.strip_suffix(".jsonl"))?;
    let rest = body.strip_prefix("rollout-")?;
    let bytes = rest.as_bytes();
    // YYYY-MM-DDTHH-MM-SS- (20 bytes)
    if bytes.len() <= 20 {
        return None;
    }
    let is_digits = |range: std::ops::Range<usize>| bytes[range].iter().all(u8::is_ascii_digit);
    if !is_digits(0..4)
        || bytes[4] != b'-'
        || !is_digits(5..7)
        || bytes[7] != b'-'
        || !is_digits(8..10)
        || bytes[10] != b'T'
        || !is_digits(11..13)
        || bytes[13] != b'-'
        || !is_digits(14..16)
        || bytes[16] != b'-'
        || !is_digits(17..19)
        || bytes[19] != b'-'
    {
        return None;
    }
    let tail = &rest[20..];
    if tail.is_empty() {
        return None;
    }
    match tail.find('_') {
        None => Some(tail),
        Some(0) => None,
        Some(idx) => {
            let suffix = &tail[idx + 1..];
            if suffix.is_empty() || suffix.contains('_') {
                None
            } else {
                Some(&tail[..idx])
            }
        }
    }
}

pub(crate) fn is_native_subagent(agent: Agent, raw: &JsonObject, session_id: &str) -> bool {
    match agent {
        Agent::Agy => non_empty_value(raw.get("parentConversationId")),
        Agent::Claude => non_empty_value(raw.get("agent_id")),
        Agent::Codex => {
            if non_empty_value(raw.get("agent_id")) || non_empty_value(raw.get("agent_type")) {
                return true;
            }
            let tp = string_or(raw.get("transcript_path"), "");
            let base = path_basename(tp);
            codex_rollout_session_id(base).is_some_and(|id| id != session_id)
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct T3Session {
    v: u8,
    session_id: String,
    pub thread_id: String,
    pub scheduled_fresh: bool,
    #[serde(default)]
    pub scheduled_turn: bool,
    #[serde(default)]
    pub run_id: Option<Value>,
}

pub(crate) enum T3Identity {
    Absent,
    Invalid,
    Session(T3Session),
}

fn read_public_t3_session(
    agent: Agent,
    session_id: &str,
    base_dir: &str,
) -> std::io::Result<String> {
    let file = path_join3(
        base_dir,
        "public/sessions",
        &format!(
            "{}-{}.json",
            agent.as_str(),
            sha256_hex(session_id.as_bytes())
        ),
    );
    let (file, _) = open_regular(&file, OpenOptions::new().read(true))?;
    std::io::read_to_string(file)
}

fn parse_t3_session(value: Value, session_id: &str) -> Option<T3Session> {
    if !value.is_object() {
        return None;
    }
    let session: T3Session = serde_json::from_value(value).ok()?;
    (session.v == 1
        && !js_trim(session_id).is_empty()
        && session.session_id == session_id
        && !session.thread_id.is_empty()
        && js_trim(&session.thread_id) == session.thread_id
        && !session.thread_id.contains('\0'))
    .then_some(session)
}

pub(crate) fn t3_session(
    agent: Agent,
    raw: &JsonObject,
    session_id: &str,
    encoded: Option<&str>,
    base_dir: &str,
) -> T3Identity {
    let value = match (raw.get("t3Session"), encoded) {
        (Some(payload), _) => Some(payload.clone()),
        (None, Some(text)) => serde_json::from_str(text).ok(),
        (None, None) => match read_public_t3_session(agent, session_id, base_dir) {
            Ok(text) => serde_json::from_str(&text).ok(),
            Err(err) if is_missing_file(&err) => return T3Identity::Absent,
            Err(_) => None,
        },
    };
    value
        .and_then(|value| parse_t3_session(value, session_id))
        .map_or(T3Identity::Invalid, T3Identity::Session)
}

fn t3_identity(
    facts: &LaunchFacts<'_>,
    base_dir: &str,
) -> Option<(String, Option<bool>, bool, Option<String>)> {
    let encoded = facts.env.get("T3CODE_SESSION").map(String::as_str);
    match t3_session(facts.agent, facts.raw, facts.session_id, encoded, base_dir) {
        T3Identity::Session(session) => {
            let run_id = session
                .scheduled_fresh
                .then_some(session.run_id)
                .flatten()
                .and_then(|value| value.as_str().map(str::to_owned))
                .filter(|id| !id.is_empty() && js_trim(id) == id && !id.contains('\0'));
            Some((
                session.thread_id,
                Some(session.scheduled_fresh),
                session.scheduled_turn,
                run_id,
            ))
        }
        T3Identity::Invalid => None,
        T3Identity::Absent if facts.agent == Agent::Codex => None,
        T3Identity::Absent => {
            let thread = js_trim(facts.env.get("T3CODE_THREAD_ID")?);
            (!thread.is_empty()).then(|| (thread.to_owned(), None, false, None))
        }
    }
}

pub fn classify_launch(facts: &LaunchFacts<'_>) -> Launch {
    let subagent = is_native_subagent(facts.agent, facts.raw, facts.session_id);
    let automated = facts.env.get("AGENTKIT_AUTOMATED").map(String::as_str) == Some("1");
    let is_t3_child = !automated
        && facts.t3_server_verified
        && facts
            .agent_argv
            .as_deref()
            .is_some_and(|argv| is_t3_managed_argv(facts.agent, argv));

    if let Some(base_dir) = facts.canonical_base_dir.clone().filter(|_| is_t3_child) {
        if let Some((tid, scheduled_fresh, scheduled_turn, t3_run_id)) =
            t3_identity(facts, &base_dir)
        {
            let launch = if subagent {
                AgentLaunch::Subagent
            } else if tid.starts_with(DELEGATED_THREAD_PREFIX) {
                AgentLaunch::T3Delegate
            } else {
                AgentLaunch::T3Thread
            };
            return Launch {
                launch,
                t3_thread_id: Some(tid),
                t3_base_dir: Some(base_dir),
                scheduled_fresh,
                scheduled_turn,
                t3_run_id,
            };
        }
    }

    let launch = if subagent {
        AgentLaunch::Subagent
    } else if let Some(argv) = facts.agent_argv.as_deref() {
        let parent = facts.parent_argv.as_deref().unwrap_or(&[]);
        if is_acp(facts.agent, argv, parent) {
            AgentLaunch::Acp
        } else if is_headless(facts.agent, argv) {
            AgentLaunch::HeadlessCli
        } else {
            AgentLaunch::InteractiveCli
        }
    } else {
        AgentLaunch::InteractiveCli
    };
    Launch {
        launch,
        t3_thread_id: None,
        t3_base_dir: None,
        scheduled_fresh: None,
        scheduled_turn: false,
        t3_run_id: None,
    }
}

fn detect_launch(agent: Agent, raw: &JsonObject, session_id: &str) -> Launch {
    let found = agent_process(agent);
    let env: HashMap<String, String> = std::env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    let raw_base_dir = env
        .get("T3CODE_BASE_DIR")
        .map(|s| js_trim(s))
        .filter(|s| !s.is_empty());
    let canonical_base_dir = raw_base_dir.map(canonicalize_base_dir);
    let t3_server_verified = found.as_ref().is_some_and(|(agent_proc, _)| {
        raw_base_dir.is_some()
            && is_t3_managed_argv(agent, &agent_proc.argv)
            && has_direct_t3_server_ancestor(agent_proc.ppid, agent, &agent_proc.argv, read_process)
    });
    let (agent_argv, parent_argv) = match found {
        Some((a, p)) => (Some(a.argv), p.map(|e| e.argv)),
        None => (None, None),
    };
    let facts = LaunchFacts {
        agent,
        raw,
        session_id,
        env: &env,
        agent_argv,
        parent_argv,
        t3_server_verified,
        canonical_base_dir,
    };
    classify_launch(&facts)
}
