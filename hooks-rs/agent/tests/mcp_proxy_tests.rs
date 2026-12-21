mod common;

use agentkit_hooks_runner::runner::run_hooks;
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hooks_runner::shapes::Agent;
use common::{recorded_payloads, temp_dir, write_rule};
use serde_json::{json, Value};
use std::fs;

#[test]
fn t3_code_tool_call_proxy_unwrapping() {
    let root = temp_dir("agentkit-t3-proxy");
    let home = root.join("home");
    let cwd = root.join("work");
    let cap = root.join("cap.jsonl");
    fs::create_dir_all(&cwd).unwrap();
    let home_str = home.to_str().unwrap();
    let cwd_str = cwd.to_str().unwrap();

    write_rule(
        &home.join(".agentkit/hooks"),
        "10-cap",
        &json!({
            "events": ["PreTool", "PermissionRequest", "PostTool"],
            "toolClasses": ["mcp"],
            "command": ["/bin/sh", "-c", format!("cat >> '{}'; printf '\\n' >> '{}'", cap.display(), cap.display())]
        }),
    );

    let mcp_dir = home.join(".gemini/antigravity-cli/mcp");
    fs::create_dir_all(mcp_dir.join("t3_code")).unwrap();
    fs::write(
        mcp_dir.join("t3_code/tool_call.json"),
        json!({"parameters": {"properties": {"name": {}, "arguments": {}}}}).to_string(),
    )
    .unwrap();

    let mut agy_pre = recorded_payloads()["agy"]["preToolUseShell"].clone();
    agy_pre["cwd"] = Value::String(cwd_str.to_string());
    let mut agy_post = recorded_payloads()["agy"]["postToolUseEdit"].clone();
    agy_post["cwd"] = Value::String(cwd_str.to_string());
    let mut claude_pre = recorded_payloads()["claude"]["preToolUseShell"].clone();
    claude_pre["cwd"] = Value::String(cwd_str.to_string());
    let mut codex_pre = recorded_payloads()["codex"]["preToolUseShell"].clone();
    codex_pre["cwd"] = Value::String(cwd_str.to_string());

    // 1. Agy call_mcp_tool object Arguments -> unwrapped (with whitespace-padded name trimmed).
    agy_pre["toolCall"] = json!({
        "name": "call_mcp_tool",
        "args": {
            "ServerName": "t3-code",
            "ToolName": "tool_call",
            "Arguments": {
                "name": " \u{FEFF}pull_request_create\t",
                "arguments": { "title": "Fix", "environmentId": "vps-1" }
            }
        }
    });
    assert_eq!(
        run_hooks(
            Agent::Agy,
            "PreToolUse",
            &agy_pre.to_string(),
            Some(home_str)
        ),
        "{\"decision\":\"allow\"}"
    );

    // 2. Agy call_mcp_tool JSON-string Arguments with omitted inner arguments -> {}.
    agy_pre["toolCall"] = json!({
        "name": "call_mcp_tool",
        "args": {
            "ServerName": "t3-code",
            "ToolName": "tool_call",
            "Arguments": "{\"name\":\"t3_environment_read\"}"
        }
    });
    let _ = run_hooks(
        Agent::Agy,
        "PreToolUse",
        &agy_pre.to_string(),
        Some(home_str),
    );

    // 3. Agy eager mcp_t3-code_tool_call on PostToolUse -> unwrapped, wrapper toolSummary dropped.
    agy_post["toolCall"] = json!({
        "id": "call_proxy_post",
        "name": "mcp_t3-code_tool_call",
        "args": {
            "name": "pull_request_merge",
            "arguments": { "prNumber": 42 },
            "toolSummary": "Merge PR"
        }
    });
    assert_eq!(
        run_hooks(
            Agent::Agy,
            "PostToolUse",
            &agy_post.to_string(),
            Some(home_str)
        ),
        "{}"
    );

    // 4. Agy eager mcp_t3_code_tool_call resolved via tool file -> unwrapped.
    agy_pre["toolCall"] = json!({
        "name": "mcp_t3_code_tool_call",
        "args": {
            "name": "pull_request_create",
            "arguments": { "title": "Eager underscore" },
            "toolSummary": "strip"
        }
    });
    let _ = run_hooks(
        Agent::Agy,
        "PreToolUse",
        &agy_pre.to_string(),
        Some(home_str),
    );

    // 5. Claude PermissionRequest & Codex PreToolUse -> unwrapped uniformly.
    claude_pre["tool_name"] = Value::String("mcp__t3-code__tool_call".to_string());
    claude_pre["tool_input"] = json!({
        "name": "pull_request_create",
        "arguments": { "title": "Claude PR" }
    });
    let _ = run_hooks(
        Agent::Claude,
        "PermissionRequest",
        &claude_pre.to_string(),
        Some(home_str),
    );

    codex_pre["tool_name"] = Value::String("mcp__t3_code__tool_call".to_string());
    codex_pre["tool_input"] = json!({
        "name": "pull_request_create",
        "arguments": { "title": "Codex PR" }
    });
    let _ = run_hooks(
        Agent::Codex,
        "PreToolUse",
        &codex_pre.to_string(),
        Some(home_str),
    );

    // 6. Invalid proxy payloads and non-t3-code servers stay un-unwrapped as tool_call.
    let non_unwrapped = [
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {"name": "tool_call", "arguments": {"name": "pull_request_create"}}}),
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {"name": " tool_search ", "arguments": {"query": "pr"}}}),
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {"name": "  "}}),
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {}}),
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {"name": 5}}),
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {"name": "pull_request_create", "arguments": null}}),
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {"name": "pull_request_create", "arguments": [1]}}),
        json!({"ServerName": "t3-code", "ToolName": "tool_call", "Arguments": {"name": "pull_request_create", "arguments": "{}"}}),
        json!({"ServerName": "docs", "ToolName": "tool_call", "Arguments": {"name": "search", "arguments": {"q": "x"}}}),
    ];
    for args in non_unwrapped {
        agy_pre["toolCall"] = json!({"name": "call_mcp_tool", "args": args});
        let _ = run_hooks(
            Agent::Agy,
            "PreToolUse",
            &agy_pre.to_string(),
            Some(home_str),
        );
    }

    let events: Vec<Value> = fs::read_to_string(&cap)
        .unwrap()
        .lines()
        .map(|l| parse_json_unbounded(l).unwrap())
        .collect();
    assert_eq!(events.len(), 15);

    assert_eq!(events[0]["server"], "t3-code");
    assert_eq!(events[0]["tool"], "pull_request_create");
    assert_eq!(
        events[0]["tool_input"],
        json!({"title": "Fix", "environmentId": "vps-1"})
    );

    assert_eq!(events[1]["server"], "t3-code");
    assert_eq!(events[1]["tool"], "t3_environment_read");
    assert_eq!(events[1]["tool_input"], json!({}));

    assert_eq!(events[2]["event"], "PostTool");
    assert_eq!(events[2]["server"], "t3-code");
    assert_eq!(events[2]["tool"], "pull_request_merge");
    assert_eq!(events[2]["tool_input"], json!({"prNumber": 42}));

    assert_eq!(events[3]["server"], "t3_code");
    assert_eq!(events[3]["tool"], "pull_request_create");
    assert_eq!(
        events[3]["tool_input"],
        json!({"title": "Eager underscore"})
    );

    assert_eq!(events[4]["event"], "PermissionRequest");
    assert_eq!(events[4]["server"], "t3-code");
    assert_eq!(events[4]["tool"], "pull_request_create");
    assert_eq!(events[4]["tool_input"], json!({"title": "Claude PR"}));

    assert_eq!(events[5]["server"], "t3_code");
    assert_eq!(events[5]["tool"], "pull_request_create");
    assert_eq!(events[5]["tool_input"], json!({"title": "Codex PR"}));

    for ev in &events[6..14] {
        assert_eq!(ev["tool_class"], "mcp");
        assert_eq!(ev["server"], "t3-code");
        assert_eq!(ev["tool"], "tool_call");
    }
    assert_eq!(events[14]["server"], "docs");
    assert_eq!(events[14]["tool"], "tool_call");
    assert_eq!(
        events[14]["tool_input"],
        json!({"name": "search", "arguments": {"q": "x"}})
    );

    let _ = fs::remove_dir_all(&root);
}
