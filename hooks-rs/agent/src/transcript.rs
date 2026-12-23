use crate::shapes::{
    is_no_entry, parse_iso_date_ms, parse_json_lenient_surrogates, path_dirname, Agent, JsonObject,
};
use agentkit_hook_common::is_missing_file;
use agentkit_hook_common::t3::js_trim;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::ffi::CString;
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

const CHUNK_BYTES: usize = 1024 * 1024;
const AGY_PRE_INVOCATION_MARK: &str = "injected by a PreInvocation hook:";
const AGY_STOP_MARK: &str = "Stop hook blocked termination";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InboxSlot {
    PromptSubmit,
    PostTool,
    Stop,
}

impl InboxSlot {
    pub fn as_str(self) -> &'static str {
        match self {
            InboxSlot::PromptSubmit => "PromptSubmit",
            InboxSlot::PostTool => "PostTool",
            InboxSlot::Stop => "Stop",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "PromptSubmit" => Some(InboxSlot::PromptSubmit),
            "PostTool" => Some(InboxSlot::PostTool),
            "Stop" => Some(InboxSlot::Stop),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryProbe {
    pub slot: InboxSlot,
    pub expected_text: String,
    pub claimed_at_ms: i64,
    pub turn_key: Option<String>,
    pub transcript_offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeliveryEvidence {
    pub confirmed: bool,
    pub advanced: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mark {
    Confirmed,
    Advanced,
    ModelStep,
    ToolOutput,
}

fn value_strings(value: Option<&Value>) -> Vec<&str> {
    match value {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

fn xml_escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn claude_hook_event(slot: InboxSlot) -> &'static str {
    match slot {
        InboxSlot::PostTool => "PostToolUse",
        InboxSlot::PromptSubmit => "UserPromptSubmit",
        InboxSlot::Stop => "Stop",
    }
}

fn classify_claude(record: &JsonObject, probe: &DeliveryProbe, needle: &str) -> Option<Mark> {
    if record.get("isSidechain") == Some(&Value::Bool(true)) {
        return None;
    }
    let rtype = record.get("type").and_then(Value::as_str);
    if rtype == Some("attachment") {
        if let Some(attachment) = record.get("attachment").and_then(Value::as_object) {
            let expected_event = claude_hook_event(probe.slot);
            let att_type = attachment.get("type").and_then(Value::as_str);
            let hook_event = attachment.get("hookEvent").and_then(Value::as_str);
            if probe.slot != InboxSlot::Stop
                && att_type == Some("hook_additional_context")
                && hook_event == Some(expected_event)
                && value_strings(attachment.get("content"))
                    .iter()
                    .any(|s| s.contains(needle))
            {
                return Some(Mark::Confirmed);
            }
            if probe.slot == InboxSlot::Stop
                && att_type == Some("hook_blocking_error")
                && hook_event == Some(expected_event)
                && attachment
                    .get("blockingError")
                    .and_then(Value::as_object)
                    .and_then(|e| e.get("blockingError"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.contains(needle))
            {
                return Some(Mark::Confirmed);
            }
            return None;
        }
    }
    if probe.slot == InboxSlot::Stop && rtype == Some("user") {
        if let Some(message) = record.get("message").and_then(Value::as_object) {
            if let Some(content) = message.get("content").and_then(Value::as_str) {
                if content.starts_with("Stop hook feedback:") && content.contains(needle) {
                    return Some(Mark::Confirmed);
                }
            }
        }
        return None;
    }
    if rtype == Some("api-request") {
        if let Some(ts) = record.get("timestamp").and_then(Value::as_str) {
            if parse_iso_date_ms(ts).is_some_and(|ms| ms >= probe.claimed_at_ms) {
                return Some(Mark::Advanced);
            }
        }
    }
    None
}

fn classify_codex(record: &JsonObject, probe: &DeliveryProbe, needle: &str) -> Option<Mark> {
    let rtype = record.get("type").and_then(Value::as_str);
    if rtype == Some("token_usage_record") {
        return Some(Mark::ModelStep);
    }
    let payload = record.get("payload").and_then(Value::as_object)?;
    let record_turn = payload.get("turn_id").and_then(Value::as_str);
    let other_turn = record_turn.is_some()
        && probe.turn_key.is_some()
        && record_turn != probe.turn_key.as_deref();
    let ptype = payload.get("type").and_then(Value::as_str);

    if rtype == Some("response_item") {
        if matches!(
            ptype,
            Some("custom_tool_call_output" | "function_call_output")
        ) {
            return Some(Mark::ToolOutput);
        }
        if matches!(
            ptype,
            Some("custom_tool_call" | "function_call" | "reasoning")
        ) {
            return Some(Mark::ModelStep);
        }
        if ptype != Some("message") {
            return None;
        }
        let texts: Vec<&str> = payload
            .get("content")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let obj = item.as_object()?;
                        if obj.get("type").and_then(Value::as_str) == Some("input_text") {
                            obj.get("text").and_then(Value::as_str)
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let role = payload.get("role").and_then(Value::as_str);
        if role == Some("developer") {
            if probe.slot != InboxSlot::Stop
                && (texts.iter().any(|t| t.contains(needle)) || texts.concat().contains(needle))
            {
                return Some(Mark::Confirmed);
            }
            return None;
        }
        if role == Some("user") {
            if probe.slot != InboxSlot::Stop {
                return None;
            }
            let escaped = xml_escaped(needle);
            if texts
                .iter()
                .any(|t| t.starts_with("<hook_prompt ") && t.contains(&escaped))
            {
                return Some(Mark::Confirmed);
            }
            return None;
        }
        if role == Some("assistant") {
            return Some(Mark::ModelStep);
        }
        return None;
    }

    if rtype != Some("event_msg") {
        return None;
    }
    if matches!(ptype, Some("task_complete" | "turn_aborted")) {
        return Some(Mark::Advanced);
    }
    if ptype == Some("task_started") {
        return other_turn.then_some(Mark::Advanced);
    }
    if ptype != Some("item_completed") {
        return None;
    }
    let item = payload.get("item").and_then(Value::as_object)?;
    let itype = item.get("type").and_then(Value::as_str);
    if itype == Some("HookPrompt") {
        if probe.slot != InboxSlot::Stop {
            return None;
        }
        let confirmed = item
            .get("fragments")
            .and_then(Value::as_array)
            .is_some_and(|frags| {
                frags.iter().any(|f| {
                    f.as_object()
                        .and_then(|o| o.get("text"))
                        .and_then(Value::as_str)
                        .is_some_and(|t| t.contains(needle))
                })
            });
        return confirmed.then_some(Mark::Confirmed);
    }
    if matches!(itype, Some("AgentMessage" | "Reasoning")) {
        return Some(Mark::ModelStep);
    }
    if itype == Some("UserMessage") && (probe.slot != InboxSlot::PromptSubmit || other_turn) {
        return Some(Mark::Advanced);
    }
    None
}

fn classify_agy(record: &JsonObject, probe: &DeliveryProbe, needle: &str) -> Option<Mark> {
    let rtype = record.get("type").and_then(Value::as_str);
    if matches!(rtype, Some("PLANNER_RESPONSE" | "USER_INPUT")) {
        return Some(Mark::Advanced);
    }
    if rtype != Some("SYSTEM_MESSAGE") {
        return None;
    }
    let content = record.get("content").and_then(Value::as_str)?;
    if !content.contains(needle) {
        return None;
    }
    let source = record.get("source").and_then(Value::as_str);
    let from_expected_hook = if probe.slot == InboxSlot::Stop {
        source == Some("SYSTEM") && content.contains(AGY_STOP_MARK)
    } else {
        source == Some("SYSTEM_SDK") && content.contains(AGY_PRE_INVOCATION_MARK)
    };
    from_expected_hook.then_some(Mark::Confirmed)
}

fn classify(
    agent: Agent,
    record: &JsonObject,
    probe: &DeliveryProbe,
    needle: &str,
) -> Option<Mark> {
    match agent {
        Agent::Claude => classify_claude(record, probe, needle),
        Agent::Codex => classify_codex(record, probe, needle),
        Agent::Agy => classify_agy(record, probe, needle),
    }
}

fn open_transcript(path: &str) -> Result<Option<(OwnedFd, u64)>, String> {
    let c_path = CString::new(path.as_bytes()).map_err(|e| e.to_string())?;
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if is_missing_file(&err) {
            return Ok(None);
        }
        return Err(err.to_string());
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstat(owned.as_raw_fd(), st.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error().to_string());
    }
    let st = unsafe { st.assume_init() };
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Ok(None);
    }
    Ok(Some((owned, st.st_size.max(0) as u64)))
}

/// The starting byte offset of a transcript file, or `None` when stdout-only confirmation applies.
/// When the file does not exist yet but its parent folder exists, confirmation starts at byte 0.
pub fn transcript_size(path: &str) -> Option<u64> {
    let c_path = CString::new(path.as_bytes()).ok()?;
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if is_no_entry(&err) {
            let parent = path_dirname(path);
            if fs::metadata(parent).is_ok_and(|m| m.is_dir()) {
                return Some(0);
            }
        }
        return None;
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstat(owned.as_raw_fd(), st.as_mut_ptr()) } != 0 {
        return None;
    }
    let st = unsafe { st.assume_init() };
    if (st.st_mode & libc::S_IFMT) == libc::S_IFREG {
        Some(st.st_size.max(0) as u64)
    } else {
        None
    }
}

struct LinesBetween {
    fd: OwnedFd,
    position: u64,
    end: u64,
    chunk: Vec<u8>,
    rest: Vec<u8>,
    buffered: std::collections::VecDeque<String>,
    done: bool,
}

impl LinesBetween {
    fn new(fd: OwnedFd, start: u64, end: u64) -> Self {
        let chunk_len = ((end.saturating_sub(start)) as usize).clamp(1, CHUNK_BYTES);
        Self {
            fd,
            position: start,
            end,
            chunk: vec![0u8; chunk_len],
            rest: Vec::new(),
            buffered: std::collections::VecDeque::new(),
            done: start >= end,
        }
    }

    fn read_chunk(&mut self) -> io::Result<()> {
        if self.position >= self.end {
            self.done = true;
            return Ok(());
        }
        let want = ((self.end - self.position) as usize).min(self.chunk.len());
        let read_n = loop {
            let n = unsafe {
                libc::pread(
                    self.fd.as_raw_fd(),
                    self.chunk.as_mut_ptr().cast::<libc::c_void>(),
                    want,
                    self.position as libc::off_t,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err);
            }
            break n as usize;
        };
        if read_n == 0 {
            self.done = true;
            return Ok(());
        }
        self.position += read_n as u64;
        let mut data = std::mem::take(&mut self.rest);
        data.extend_from_slice(&self.chunk[..read_n]);
        let mut from = 0usize;
        for (idx, &b) in data.iter().enumerate() {
            if b == b'\n' {
                if idx > from {
                    self.buffered
                        .push_back(String::from_utf8_lossy(&data[from..idx]).into_owned());
                }
                from = idx + 1;
            }
        }
        // A trailing line without a newline is still being written.
        self.rest = data[from..].to_vec();
        Ok(())
    }
}

impl Iterator for LinesBetween {
    type Item = io::Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(line) = self.buffered.pop_front() {
                return Some(Ok(line));
            }
            if self.done {
                return None;
            }
            if let Err(err) = self.read_chunk() {
                self.done = true;
                return Some(Err(err));
            }
        }
    }
}

/// What the transcript shows of an answer since it was claimed, or `None` when no transcript file exists yet.
pub fn read_delivery(
    agent: Agent,
    path: &str,
    probe: &DeliveryProbe,
) -> Result<Option<DeliveryEvidence>, String> {
    let Some((fd, size)) = open_transcript(path)? else {
        return Ok(None);
    };
    let needle = js_trim(&probe.expected_text);
    if needle.is_empty() {
        return Ok(Some(DeliveryEvidence {
            confirmed: false,
            advanced: false,
        }));
    }
    let start = if size < probe.transcript_offset {
        0
    } else {
        probe.transcript_offset
    };
    let mut certain = !(agent == Agent::Codex && probe.slot == InboxSlot::PostTool);
    let mut advanced = false;

    for line_res in LinesBetween::new(fd, start, size) {
        let line = line_res.map_err(|e| e.to_string())?;
        let Ok(Value::Object(record)) = parse_json_lenient_surrogates(&line) else {
            continue;
        };
        match classify(agent, &record, probe, needle) {
            Some(Mark::Confirmed) => {
                return Ok(Some(DeliveryEvidence {
                    confirmed: true,
                    advanced,
                }));
            }
            Some(Mark::ToolOutput) => {
                certain = true;
            }
            Some(Mark::Advanced) => {
                advanced = true;
            }
            Some(Mark::ModelStep) if certain => {
                advanced = true;
            }
            Some(Mark::ModelStep) | None => {}
        }
    }
    Ok(Some(DeliveryEvidence {
        confirmed: false,
        advanced,
    }))
}
