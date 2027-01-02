mod common;

use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hooks_runner::launch::{InboxRoute, Launch, LaunchContext};
use agentkit_hooks_runner::shapes::{
    encode_t3_inbox_target, error_log_lines, runner_paths, Agent, AgentLaunch, JsonObject,
};
use common::{entries, output_with_stdin, recorded_payloads, run_hooks, temp_dir, write_rule};
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn oversized_t3_thread_id_logs_and_still_blocks() {
    let root = temp_dir("agentkit-t3-id-oversized");
    let home = root.join("home");
    let cwd = root.join("work");
    let t3_base = root.join("t3");
    let cap_file = root.join("cap.json");
    fs::create_dir_all(&cwd).unwrap();
    fs::create_dir_all(&t3_base).unwrap();

    write_rule(
        &home.join(".agentkit").join("hooks"),
        "block-pretool",
        &json!({
            "events": ["PreTool"],
            "command": [
                "/bin/sh",
                "-c",
                format!(
                    "cat > '{}'; printf '%s' '{{\"decision\":\"block\",\"reason\":\"still-blocked\"}}'",
                    cap_file.display()
                )
            ]
        }),
    );

    let fake_t3 = root.join("t3-bin/t3");
    let fake_claude = root.join("t3-bin/claude");
    fs::create_dir_all(fake_t3.parent().unwrap()).unwrap();
    symlink("/bin/sh", &fake_t3).unwrap();
    symlink("/bin/sh", &fake_claude).unwrap();

    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    let oversized_thread = "t".repeat(600);
    let mut payload = recorded_payloads()["claude"]["preToolUseShell"].clone();
    payload["cwd"] = Value::String(cwd.to_str().unwrap().to_string());

    let out = output_with_stdin(
        Command::new(&fake_t3)
            .args([
                "-c",
                r#""$@""#,
                "_",
                fake_claude.to_str().unwrap(),
                "-c",
                r#"shift 2; "$@""#,
                "_",
                "--input-format",
                "stream-json",
                bin,
                "--home",
                home.to_str().unwrap(),
                "run",
                "claude",
                "PreToolUse",
            ])
            .env("T3CODE_BASE_DIR", &t3_base)
            .env("T3CODE_SESSION", json!({
                "v": 1, "threadId": oversized_thread, "sessionId": payload["session_id"], "scheduledFresh": false
            }).to_string())
            .env_remove("AGENTKIT_AUTOMATED"),
        payload.to_string().as_bytes(),
    );

    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("expected JSON block output, got {stdout:?} ({e})"));
    assert_eq!(parsed["hookSpecificOutput"]["permissionDecision"], "deny");
    assert_eq!(
        parsed["hookSpecificOutput"]["permissionDecisionReason"],
        "still-blocked"
    );

    let captured: Value = parse_json_unbounded(&fs::read_to_string(&cap_file).unwrap()).unwrap();
    assert_eq!(captured["launch"], "t3-thread");
    assert_eq!(captured["t3_thread_id"], oversized_thread);
    assert!(
        captured.get("inbox_target").is_none(),
        "invalid T3 token must be omitted from HookEvent, got: {captured}"
    );

    let errs = error_log_lines(&runner_paths(Some(home.to_str().unwrap())));
    assert!(
        errs.iter().any(|l| l.contains("T3 thread id")),
        "expected logged encode error, got: {errs:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn unreadable_agy_mcp_dir_logs_and_still_blocks() {
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    let root = temp_dir("agentkit-agy-mcp-unreadable");
    let home = root.join("home");
    let cwd = root.join("work");
    fs::create_dir_all(&cwd).unwrap();

    write_rule(
        &home.join(".agentkit").join("hooks"),
        "block-mcp",
        &json!({
            "events": ["PreTool"],
            "toolClasses": ["mcp"],
            "command": ["/bin/sh", "-c", "printf '%s' '{\"decision\":\"block\",\"reason\":\"mcp-blocked\"}'"]
        }),
    );

    let mcp_dir = home.join(".gemini/antigravity-cli/mcp");
    fs::create_dir_all(mcp_dir.join("my_srv")).unwrap();
    fs::write(mcp_dir.join("my_srv/do_thing.json"), "{}").unwrap();
    fs::set_permissions(&mcp_dir, fs::Permissions::from_mode(0o000)).unwrap();

    let agy_mcp = json!({
        "cwd": cwd.to_str().unwrap(),
        "toolCall": {"name": "mcp_my_srv_do_thing", "args": {}}
    });
    let out = run_hooks(
        Agent::Agy,
        "PreToolUse",
        &agy_mcp.to_string(),
        Some(home.to_str().unwrap()),
    );
    fs::set_permissions(&mcp_dir, fs::Permissions::from_mode(0o700)).unwrap();

    let parsed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed["decision"], "deny", "got: {out}");
    assert_eq!(parsed["reason"], "mcp-blocked");

    let errs = error_log_lines(&runner_paths(Some(home.to_str().unwrap())));
    assert!(
        errs.iter().any(|l| l.contains("MCP")),
        "expected logged agy MCP dir error, got: {errs:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn unreadable_agy_transcript_logs_and_still_blocks_preinvocation_and_stop() {
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    let root = temp_dir("agentkit-agy-transcript-unreadable");
    let home = root.join("home");
    let cwd = root.join("work");
    fs::create_dir_all(&cwd).unwrap();

    write_rule(
        &home.join(".agentkit").join("hooks"),
        "block-prompt",
        &json!({
            "events": ["PromptSubmit"],
            "command": ["/bin/sh", "-c", "printf '%s' '{\"decision\":\"block\",\"reason\":\"prompt-blocked\"}'"]
        }),
    );
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "block-stop",
        &json!({
            "events": ["Stop"],
            "command": ["/bin/sh", "-c", "printf '%s' '{\"decision\":\"block\",\"reason\":\"stop-blocked\"}'"]
        }),
    );

    let transcript = root.join("transcript.jsonl");
    fs::write(&transcript, "").unwrap();
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o000)).unwrap();

    let mut pre_inv = recorded_payloads()["agy"]["preInvocation"].clone();
    pre_inv["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    pre_inv["transcriptPath"] = Value::String(transcript.to_str().unwrap().to_string());
    pre_inv["invocationNum"] = json!(0);
    pre_inv["lastUserInput"] = Value::String("hello".to_string());
    let pre_out = run_hooks(
        Agent::Agy,
        "PreInvocation",
        &pre_inv.to_string(),
        Some(home.to_str().unwrap()),
    );

    let mut stop_ev = recorded_payloads()["agy"]["stop"].clone();
    stop_ev["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    stop_ev["transcriptPath"] = Value::String(transcript.to_str().unwrap().to_string());
    stop_ev["terminationReason"] = Value::String("NO_TOOL_CALL".to_string());
    stop_ev["executionNum"] = json!(0);
    let stop_out = run_hooks(
        Agent::Agy,
        "Stop",
        &stop_ev.to_string(),
        Some(home.to_str().unwrap()),
    );

    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o600)).unwrap();

    let pre_val: Value = serde_json::from_str(&pre_out).unwrap();
    assert_eq!(
        pre_val["terminationBehavior"], "terminate",
        "got: {pre_out}"
    );
    assert_eq!(
        pre_val["injectSteps"][0]["errorMessage"]["userMessage"],
        "prompt-blocked"
    );

    let stop_val: Value = serde_json::from_str(&stop_out).unwrap();
    assert_eq!(stop_val["decision"], "continue", "got: {stop_out}");
    assert_eq!(stop_val["reason"], "stop-blocked");

    let errs = error_log_lines(&runner_paths(Some(home.to_str().unwrap())));
    assert!(
        errs.len() >= 2 && errs.iter().all(|l| l.contains("transcript")),
        "expected logged agy transcript errors, got: {errs:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

/// The root, the home, a `PostInvocation` payload and its empty pending folder.
fn agy_pending(prefix: &str) -> (PathBuf, PathBuf, Value, PathBuf) {
    let root = temp_dir(prefix);
    let home = root.join("home");
    let cwd = root.join("work");
    fs::create_dir_all(&cwd).unwrap();
    let mut post_inv = recorded_payloads()["agy"]["postInvocation"].clone();
    post_inv["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    let pending = home
        .join(".agentkit/state/agy")
        .join(post_inv["conversationId"].as_str().unwrap())
        .join("pending");
    fs::create_dir_all(&pending).unwrap();
    (root, home, post_inv, pending)
}

fn run_post_invocation(home: &Path, payload: &Value) -> String {
    run_hooks(
        Agent::Agy,
        "PostInvocation",
        &payload.to_string(),
        Some(home.to_str().unwrap()),
    )
}

#[test]
fn agy_pending_read_error_leaves_txt_without_claimed_orphan_and_preserves_other_contexts() {
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    let (root, home, post_inv, pending) = agy_pending("agentkit-agy-pending-read");
    let f1 = pending.join("00000001-a.txt");
    let f2 = pending.join("00000002-b.txt");
    let f3 = pending.join("00000003-c.txt");
    fs::write(&f1, "first").unwrap();
    fs::write(&f2, "second").unwrap();
    fs::write(&f3, "third").unwrap();
    fs::set_permissions(&f2, fs::Permissions::from_mode(0o000)).unwrap();

    let out1 = run_post_invocation(&home, &post_inv);
    let remaining = entries(&pending);
    for name in &remaining {
        let _ = fs::set_permissions(pending.join(name), fs::Permissions::from_mode(0o600));
    }

    let v1: Value = serde_json::from_str(&out1).unwrap();
    assert_eq!(
        v1,
        json!({
            "injectSteps": [
                {"systemMessage": {"systemMessage": "first"}},
                {"systemMessage": {"systemMessage": "third"}}
            ]
        })
    );
    assert_eq!(
        remaining,
        vec!["00000002-b.txt"],
        "unreadable pending file must stay as .txt with no .claimed orphan"
    );

    let out2 = run_post_invocation(&home, &post_inv);
    let v2: Value = serde_json::from_str(&out2).unwrap();
    assert_eq!(
        v2,
        json!({
            "injectSteps": [
                {"systemMessage": {"systemMessage": "second"}}
            ]
        })
    );
    assert!(!f2.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn agy_pending_unlink_error_does_not_deliver_and_keeps_txt_for_retry() {
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    let (root, home, post_inv, pending) = agy_pending("agentkit-agy-pending-unlink");
    let f1 = pending.join("00000001-a.txt");
    fs::write(&f1, "retry-me").unwrap();

    fs::set_permissions(&pending, fs::Permissions::from_mode(0o500)).unwrap();
    let out1 = run_post_invocation(&home, &post_inv);
    fs::set_permissions(&pending, fs::Permissions::from_mode(0o700)).unwrap();

    assert_eq!(out1, "{}", "context must not count when unlink fails");
    let remaining = entries(&pending);
    assert_eq!(remaining, vec!["00000001-a.txt"]);

    let errs = error_log_lines(&runner_paths(Some(home.to_str().unwrap())));
    assert!(!errs.is_empty(), "expected logged unlink error");

    let out2 = run_post_invocation(&home, &post_inv);
    let v2: Value = serde_json::from_str(&out2).unwrap();
    assert_eq!(
        v2,
        json!({
            "injectSteps": [
                {"systemMessage": {"systemMessage": "retry-me"}}
            ]
        })
    );
    assert!(!f1.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn launch_context_routes_and_memoizes_t3_token_errors() {
    let root = temp_dir("agentkit-launch-ctx");
    let home = root.join("home");
    let t3_base = root.join("t3");
    fs::create_dir_all(&t3_base).unwrap();
    let paths = runner_paths(Some(home.to_str().unwrap()));
    let raw = JsonObject::new();

    // 1. Subagent routes to InboxRoute::None and skips SessionStart sweep.
    let mut sub = LaunchContext::with_launch(
        Agent::Claude,
        &raw,
        &paths,
        Launch {
            launch: AgentLaunch::Subagent,
            t3_thread_id: None,
            t3_base_dir: None,
            scheduled_fresh: Some(false),
            scheduled_turn: false,
            t3_run_id: None,
        },
    );
    assert_eq!(sub.inbox_route("s1"), &InboxRoute::None);
    assert!(!sub.allows_session_start_sweep("s1"));

    // 2. Non-T3 routes to InboxRoute::Session and allows SessionStart sweep.
    let mut cli = LaunchContext::with_launch(
        Agent::Claude,
        &raw,
        &paths,
        Launch {
            launch: AgentLaunch::InteractiveCli,
            t3_thread_id: None,
            t3_base_dir: None,
            scheduled_fresh: Some(false),
            scheduled_turn: false,
            t3_run_id: None,
        },
    );
    assert_eq!(cli.inbox_route("s1"), &InboxRoute::Session);
    assert!(cli.allows_session_start_sweep("s1"));

    // 3. Valid T3 thread produces a cached token.
    let base_str = t3_base.to_str().unwrap().to_string();
    let expected_tok = encode_t3_inbox_target(&base_str, "thread-ok").unwrap();
    let mut t3_ok = LaunchContext::with_launch(
        Agent::Claude,
        &raw,
        &paths,
        Launch {
            launch: AgentLaunch::T3Thread,
            t3_thread_id: Some("thread-ok".to_string()),
            t3_base_dir: Some(base_str.clone()),
            scheduled_fresh: Some(false),
            scheduled_turn: false,
            t3_run_id: None,
        },
    );
    assert!(t3_ok.allows_session_start_sweep("s1"));
    assert_eq!(
        t3_ok.inbox_route("s1"),
        &InboxRoute::T3 {
            base_dir: base_str.clone(),
            thread_id: "thread-ok".to_string(),
            token: Some(expected_tok),
        }
    );

    // 4. Invalid T3 thread id produces token: None and logs only once across repeat lookups.
    let bad_thread = "t".repeat(600);
    let mut t3_bad = LaunchContext::with_launch(
        Agent::Claude,
        &raw,
        &paths,
        Launch {
            launch: AgentLaunch::T3Thread,
            t3_thread_id: Some(bad_thread.clone()),
            t3_base_dir: Some(base_str.clone()),
            scheduled_fresh: Some(false),
            scheduled_turn: false,
            t3_run_id: None,
        },
    );
    let expected_bad = InboxRoute::T3 {
        base_dir: base_str,
        thread_id: bad_thread,
        token: None,
    };
    assert_eq!(t3_bad.inbox_route("s1"), &expected_bad);
    assert_eq!(t3_bad.inbox_route("s1"), &expected_bad);
    assert_eq!(error_log_lines(&paths).len(), 1);

    let missing_base = root.join("missing-t3");
    let mut fresh = LaunchContext::with_launch(
        Agent::Claude,
        &raw,
        &paths,
        Launch {
            launch: AgentLaunch::T3Thread,
            t3_thread_id: Some("thread-fresh".to_string()),
            t3_base_dir: Some(missing_base.to_str().unwrap().to_string()),
            scheduled_fresh: None,
            scheduled_turn: false,
            t3_run_id: None,
        },
    );
    assert!(!fresh.allows_session_start_sweep("s1"));
    assert_eq!(fresh.inbox_route("s1"), &InboxRoute::Session);

    let _ = fs::remove_dir_all(&root);
}
