use crate::shapes::{
    is_directory, is_file, normalize_js_json_object, or_logged,
    parse_json_unbounded_allow_overflow_null, path_dirname, path_join, path_join3, string_opt,
    string_or, try_resolve_from, Agent, FileEdit, JsonObject, RunnerPaths, ToolCall,
};
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::t3::js_trim;
use serde_json::Value;
use std::collections::HashSet;
use std::fs;

const CLAUDE_LIKE_MCP_PREFIX: &str = "mcp__";
const AGY_MCP_PREFIX: &str = "mcp_";
const AGY_MCP_CALL: &str = "call_mcp_tool";
const T3_PROXY_TOOL: &str = "tool_call";
const T3_SEARCH_TOOL: &str = "tool_search";

const UPDATE_FILE: &str = "*** Update File: ";
const MOVE_TO: &str = "*** Move to: ";
const PATCH_HEADERS: [&str; 4] = ["*** Add File: ", "*** Delete File: ", UPDATE_FILE, MOVE_TO];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeToolKind {
    Shell,
    Read,
    Edit,
    Patch,
}

fn native_tool_class(agent: Agent, name: &str) -> Option<NativeToolKind> {
    match agent {
        Agent::Claude => match name {
            "Bash" => Some(NativeToolKind::Shell),
            "Read" => Some(NativeToolKind::Read),
            "Write" | "Edit" | "MultiEdit" | "NotebookEdit" => Some(NativeToolKind::Edit),
            _ => None,
        },
        Agent::Codex => match name {
            "Bash" => Some(NativeToolKind::Shell),
            "apply_patch" => Some(NativeToolKind::Patch),
            _ => None,
        },
        Agent::Agy => match name {
            "run_command" => Some(NativeToolKind::Shell),
            "read_file" | "view_file" => Some(NativeToolKind::Read),
            "write_file"
            | "write_to_file"
            | "edit_file"
            | "replace_file_content"
            | "multi_replace_file_content" => Some(NativeToolKind::Edit),
            _ => None,
        },
    }
}

fn command_keys(agent: Agent) -> &'static [&'static str] {
    match agent {
        Agent::Claude | Agent::Codex => &["command"],
        Agent::Agy => &["CommandLine", "command"],
    }
}

fn path_keys(agent: Agent) -> &'static [&'static str] {
    match agent {
        Agent::Claude => &["file_path", "notebook_path", "path"],
        Agent::Codex => &[],
        Agent::Agy => &[
            "Path",
            "AbsolutePath",
            "TargetFile",
            "FilePath",
            "File",
            "NotebookPath",
        ],
    }
}

fn first_present<'a>(args: &'a JsonObject, keys: &[&str]) -> Option<&'a Value> {
    for &key in keys {
        if let Some(v) = args.get(key) {
            if !v.is_null() {
                return Some(v);
            }
        }
    }
    None
}

pub(super) fn resolved_path(value: Option<&Value>, cwd: &str) -> Result<Option<String>, String> {
    let Some(s) = value.and_then(Value::as_str) else {
        return Ok(None);
    };
    if js_trim(s).is_empty() {
        Ok(None)
    } else {
        try_resolve_from(cwd, s)
            .map(Some)
            .map_err(|e| e.to_string())
    }
}

fn named_path(agent: Agent, args: &JsonObject, cwd: &str) -> Result<Option<String>, String> {
    for &key in path_keys(agent) {
        if let Some(p) = resolved_path(args.get(key), cwd)? {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

/// Codex 0.167 trims a header line with Rust's `char::is_whitespace` (includes U+0085, excludes U+FEFF).
pub fn try_codex_patch_files(patch: &str, cwd: &str) -> Result<Vec<FileEdit>, String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut files: Vec<FileEdit> = Vec::new();
    let mut in_update = false;
    for line in patch.split('\n') {
        let text = if in_update {
            line.trim_end()
        } else {
            line.trim()
        };
        let Some(&header) = PATCH_HEADERS.iter().find(|&&m| text.starts_with(m)) else {
            continue;
        };
        if header == MOVE_TO && !in_update {
            continue;
        }
        if header != MOVE_TO {
            in_update = header == UPDATE_FILE;
        }
        let path = try_resolve_from(cwd, &text[header.len()..]).map_err(|e| e.to_string())?;
        if seen.insert(path.clone()) {
            files.push(FileEdit { file_path: path });
        }
    }
    Ok(files)
}

fn unknown_tool(name: &str) -> ToolCall {
    ToolCall::Unknown {
        tool_name: name.to_string(),
    }
}

fn claude_like_mcp_call(name: &str, args: &JsonObject) -> ToolCall {
    let rest = &name[CLAUDE_LIKE_MCP_PREFIX.len()..];
    let parts: Vec<&str> = rest.split("__").collect();
    if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
        ToolCall::Mcp {
            server: parts[0].to_string(),
            tool: parts[1].to_string(),
            tool_input: normalize_js_json_object(args),
        }
    } else {
        unknown_tool(name)
    }
}

fn agy_mcp_arguments(value: Option<&Value>) -> Option<JsonObject> {
    match value {
        None => Some(JsonObject::new()),
        Some(Value::Object(obj)) => Some(obj.clone()),
        Some(Value::String(s)) => match parse_json_unbounded_allow_overflow_null(s) {
            Ok(Value::Object(obj)) => Some(obj),
            _ => None,
        },
        _ => None,
    }
}

fn agy_mcp_call(args: &JsonObject) -> ToolCall {
    let server = first_present(args, &["ServerName", "server_name", "server"])
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let tool = first_present(args, &["ToolName", "tool_name", "tool", "name"])
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let tool_input = agy_mcp_arguments(first_present(
        args,
        &["Arguments", "ToolArguments", "arguments", "args", "input"],
    ));
    match (server, tool, tool_input) {
        (Some(server), Some(tool), Some(tool_input)) => ToolCall::Mcp {
            server: server.to_string(),
            tool: tool.to_string(),
            tool_input: normalize_js_json_object(&tool_input),
        },
        _ => unknown_tool(AGY_MCP_CALL),
    }
}

fn agy_mcp_dir(raw: &JsonObject, paths: &RunnerPaths) -> Option<String> {
    let mut candidates = Vec::new();
    if let Some(artifact_dir) = string_opt(raw.get("artifactDirectoryPath")) {
        candidates.push(path_join(&path_dirname(&path_dirname(artifact_dir)), "mcp"));
    }
    candidates.push(path_join3(&paths.home, ".gemini", "antigravity-cli/mcp"));
    candidates.into_iter().find(|dir| is_directory(dir))
}

fn defines_tool_summary(tool_file: &str) -> bool {
    let Ok(bytes) = fs::read(tool_file) else {
        return false;
    };
    let text = String::from_utf8_lossy(&bytes);
    let Ok(Value::Object(schema)) = parse_json_unbounded(&text) else {
        return false;
    };
    schema
        .get("parameters")
        .and_then(Value::as_object)
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
        .is_some_and(|props| props.contains_key("toolSummary"))
}

fn read_agy_mcp_servers(dir: &str, paths: &RunnerPaths) -> Option<Vec<String>> {
    let mut record = JsonObject::new();
    record.insert("agent".to_string(), Value::String("agy".to_string()));
    or_logged(
        paths,
        record,
        "the agy MCP folder could not be read",
        || {
            let entries = fs::read_dir(dir).map_err(|e| e.to_string())?;
            let mut servers = Vec::new();
            for entry in entries {
                let entry = entry.map_err(|e| e.to_string())?;
                servers.push(entry.file_name().to_string_lossy().into_owned());
            }
            Ok(Some(servers))
        },
        None,
    )
}

fn agy_eager_mcp_call(
    name: &str,
    args: &JsonObject,
    mcp_dir: Option<&str>,
    paths: &RunnerPaths,
) -> ToolCall {
    let rest = &name[AGY_MCP_PREFIX.len()..];
    let mut without_summary = args.clone();
    without_summary.shift_remove("toolSummary");

    let mut matches: Vec<(String, String)> = Vec::new();
    if let Some(dir) = mcp_dir {
        if let Some(servers) = read_agy_mcp_servers(dir, paths) {
            for server in servers {
                if let Some(after) = rest.strip_prefix(&server) {
                    if let Some(tool) = after.strip_prefix('_') {
                        if !tool.is_empty() {
                            let tf = path_join3(dir, &server, &format!("{tool}.json"));
                            if is_file(&tf) {
                                matches.push((server, tool.to_string()));
                            }
                        }
                    }
                }
            }
        }
    }
    if matches.len() > 1 {
        return unknown_tool(name);
    }
    if let Some((server, tool)) = matches.into_iter().next() {
        let tf = path_join3(mcp_dir.unwrap_or(""), &server, &format!("{tool}.json"));
        let raw_input = if defines_tool_summary(&tf) {
            args
        } else {
            &without_summary
        };
        return ToolCall::Mcp {
            server,
            tool,
            tool_input: normalize_js_json_object(raw_input),
        };
    }
    if let Some(split) = rest.find('_') {
        if split > 0 && split < rest.len() - 1 {
            return ToolCall::Mcp {
                server: rest[..split].to_string(),
                tool: rest[split + 1..].to_string(),
                tool_input: normalize_js_json_object(&without_summary),
            };
        }
    }
    unknown_tool(name)
}

fn is_t3_code_server(server: &str) -> bool {
    server.eq_ignore_ascii_case("t3-code") || server.eq_ignore_ascii_case("t3_code")
}

fn unwrap_t3_tool_call_proxy(call: ToolCall) -> ToolCall {
    let ToolCall::Mcp {
        server,
        tool,
        tool_input,
    } = call
    else {
        return call;
    };
    if !is_t3_code_server(&server) || tool != T3_PROXY_TOOL {
        return ToolCall::Mcp {
            server,
            tool,
            tool_input,
        };
    }
    let Some(target) = tool_input
        .get("name")
        .and_then(Value::as_str)
        .map(js_trim)
        .filter(|name| !name.is_empty() && *name != T3_PROXY_TOOL && *name != T3_SEARCH_TOOL)
    else {
        return ToolCall::Mcp {
            server,
            tool,
            tool_input,
        };
    };
    let inner_input = match tool_input.get("arguments") {
        None => JsonObject::new(),
        Some(Value::Object(obj)) => obj.clone(),
        Some(_) => {
            return ToolCall::Mcp {
                server,
                tool,
                tool_input,
            };
        }
    };
    ToolCall::Mcp {
        server,
        tool: target.to_string(),
        tool_input: inner_input,
    }
}

pub(super) fn tool_call(
    agent: Agent,
    name: &str,
    args: &JsonObject,
    cwd: &str,
    raw: &JsonObject,
    paths: &RunnerPaths,
) -> Result<ToolCall, String> {
    let kind = native_tool_class(agent, name);
    let monitor_command = agent == Agent::Claude
        && name == "Monitor"
        && args.get("command").and_then(Value::as_str).is_some();
    if kind == Some(NativeToolKind::Shell) || monitor_command {
        return Ok(ToolCall::Shell {
            command: string_or(first_present(args, command_keys(agent)), "").to_string(),
            persists_cwd: None,
        });
    }
    if kind == Some(NativeToolKind::Read) {
        return Ok(match named_path(agent, args, cwd)? {
            None => unknown_tool(name),
            Some(file_path) => ToolCall::Read { file_path },
        });
    }
    if kind == Some(NativeToolKind::Edit) {
        let files = match named_path(agent, args, cwd)? {
            None => Vec::new(),
            Some(file_path) => vec![FileEdit { file_path }],
        };
        return Ok(ToolCall::Edit { files });
    }
    if kind == Some(NativeToolKind::Patch) {
        return Ok(ToolCall::Edit {
            files: try_codex_patch_files(string_or(args.get("command"), ""), cwd)?,
        });
    }
    let mcp = if agent != Agent::Agy {
        if name.starts_with(CLAUDE_LIKE_MCP_PREFIX) {
            claude_like_mcp_call(name, args)
        } else {
            unknown_tool(name)
        }
    } else if name == AGY_MCP_CALL {
        agy_mcp_call(args)
    } else if name.starts_with(AGY_MCP_PREFIX) {
        let dir = agy_mcp_dir(raw, paths);
        agy_eager_mcp_call(name, args, dir.as_deref(), paths)
    } else {
        unknown_tool(name)
    };
    Ok(unwrap_t3_tool_call_proxy(mcp))
}
