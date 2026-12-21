mod config;
mod path_util;
mod policy;

use std::path::Path;

use agentkit_hook_common::home::current_home;
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::modules::load_disabled_modules;
use serde_json::Value;

pub use config::{load_protected_roots, HostConfigError};
pub use path_util::{abspath_lexical, expanduser, safe_realpath};
pub use policy::{blocked_write_reason, format_block_reply, is_protected_shell_write, shlex_quote};

/// Process one decoded `agentkit` hook JSON payload from stdin.
/// Returns `Some(json_line_with_newline)` when a write must be blocked, else `None`.
/// Fails open (`None`) on any malformed JSON, unsupported event/tool class, or invalid config.
pub fn handle_stdin(raw: &str, host_config: Option<&Path>) -> Option<String> {
    if raw.trim().is_empty() {
        return None;
    }
    let home = current_home()?;
    let disabled = load_disabled_modules(&home)?;
    if disabled.contains("memory") {
        return None;
    }
    let payload: Value = parse_json_unbounded(raw).ok()?;
    let map = payload.as_object()?;
    if map.get("event").and_then(Value::as_str) != Some("PreTool") {
        return None;
    }
    let tool_class = map.get("tool_class").and_then(Value::as_str)?;
    if tool_class != "edit" && tool_class != "shell" {
        return None;
    }

    let roots = load_protected_roots(host_config).ok()?;
    if roots.is_empty() {
        return None;
    }

    let mut raw_paths: Vec<&str> = Vec::new();
    let mut cmd: Option<&str> = None;
    if tool_class == "shell" {
        cmd = map.get("command").and_then(Value::as_str);
    } else if let Some(files) = map.get("files").and_then(Value::as_array) {
        for item in files {
            if let Some(fp) = item
                .as_object()
                .and_then(|obj| obj.get("file_path"))
                .and_then(Value::as_str)
            {
                raw_paths.push(fp);
            }
        }
    }

    let cwd = map.get("cwd").and_then(Value::as_str);
    let session = map.get("session_id").and_then(Value::as_str);
    let reason = blocked_write_reason(&raw_paths, cmd, cwd, session, &roots)?;
    Some(format_block_reply(&reason))
}
