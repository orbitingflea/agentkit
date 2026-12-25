use crate::shapes::{
    is_no_entry, parse_iso_date_ms, parse_json_lenient_surrogates, path_dirname, Agent, JsonObject,
};
use agentkit_hook_common::is_missing_file;
use agentkit_hook_common::t3::js_trim;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::os::unix::fs::OpenOptionsExt;

const CHUNK_BYTES: usize = 64 * 1024;
const AGY_PRE_INVOCATION_MARK: &str = "injected by a PreInvocation hook:";
const AGY_STOP_MARK: &str = "Stop hook blocked termination";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InboxSlot {
    PromptSubmit,
    PostTool,
    Stop,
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

/// Opens a transcript and gives its size, or `None` when no regular file is there. `O_NONBLOCK` keeps a FIFO from blocking.
pub(crate) fn open_transcript(path: &str) -> io::Result<Option<(File, u64)>> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
    {
        Ok(file) => file,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let meta = file.metadata()?;
    Ok(meta.is_file().then_some((file, meta.len())))
}

/// The starting byte offset of a transcript file, or `None` when stdout-only confirmation applies.
/// When the file does not exist yet but its parent folder exists, confirmation starts at byte 0.
pub fn transcript_size(path: &str) -> Option<u64> {
    let is_new = fs::metadata(path).is_err_and(|err| is_no_entry(&err))
        && fs::metadata(path_dirname(path)).is_ok_and(|parent| parent.is_dir());
    if is_new {
        return Some(0);
    }
    open_transcript(path).ok()?.map(|(_, size)| size)
}

/// The complete lines of `file` from byte `start` up to byte `end`, without empty lines.
/// A last line without a newline is still being written, so it is left out.
fn lines_between(
    mut file: File,
    start: u64,
    end: u64,
) -> io::Result<impl Iterator<Item = io::Result<String>>> {
    file.seek(SeekFrom::Start(start))?;
    let mut reader = BufReader::with_capacity(CHUNK_BYTES, file.take(end - start));
    Ok(std::iter::from_fn(move || loop {
        let mut line = Vec::new();
        if let Err(err) = reader.read_until(b'\n', &mut line) {
            return Some(Err(err));
        }
        if line.pop()? != b'\n' {
            return None;
        }
        if !line.is_empty() {
            return Some(Ok(String::from_utf8_lossy(&line).into_owned()));
        }
    }))
}

/// What the transcript shows of an answer since it was claimed, or `None` when no transcript file exists yet.
pub fn read_delivery(
    agent: Agent,
    path: &str,
    probe: &DeliveryProbe,
) -> Result<Option<DeliveryEvidence>, String> {
    let Some((file, size)) = open_transcript(path).map_err(|e| e.to_string())? else {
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

    for line in lines_between(file, start, size).map_err(|e| e.to_string())? {
        let line = line.map_err(|e| e.to_string())?;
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
