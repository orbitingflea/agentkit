mod common;

use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hooks_runner::adapters::{is_agy_compact_command, try_codex_patch_files};
use agentkit_hooks_runner::cli::run_cli_with_io;
use agentkit_hooks_runner::inbox::session_folder_name;
use agentkit_hooks_runner::runner::run_hooks;
use agentkit_hooks_runner::shapes::Agent;
use common::{recorded_payloads, temp_dir, write_rule};
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};

#[test]
fn try_codex_patch_files_rules() {
    let patch = [
        "*** Begin Patch",
        "  *** Add File: g.txt",
        "+new",
        "\t*** Update File: f.txt \t\r",
        "*** Move to: dst/moved.txt",
        "@@",
        " *** Add File: context.txt",
        "  *** Move to: context.txt",
        " *** End Patch",
        "-a",
        "+b",
        "*** Delete File: gone.txt",
        "\u{0085}*** Add File: nel.txt",
        "\u{FEFF}*** Add File: bom_ignored.txt",
        "*** Delete File:   ",
        "*** End Patch",
    ]
    .join("\n");

    let files: Vec<String> = try_codex_patch_files(&patch, "/work/project")
        .unwrap()
        .into_iter()
        .map(|f| f.file_path)
        .collect();
    assert_eq!(
        files,
        vec![
            "/work/project/g.txt",
            "/work/project/f.txt",
            "/work/project/dst/moved.txt",
            "/work/project/gone.txt",
            "/work/project/nel.txt",
        ]
    );
}

#[test]
fn agy_compact_command_detection() {
    assert!(is_agy_compact_command("/compact"));
    assert!(is_agy_compact_command("  /compact now "));
    assert!(is_agy_compact_command("\u{FEFF}/compact\n"));
    assert!(!is_agy_compact_command("/compaction"));
    assert!(!is_agy_compact_command("please /compact"));
}

#[test]
fn agy_preinvocation_postcompact_before_promptsubmit_and_pending_context() {
    let root = temp_dir("agentkit-agy");
    let home = root.join("home");
    let cwd = root.join("work");
    fs::create_dir_all(&cwd).unwrap();
    let transcript = root.join("transcript.jsonl");
    let order_log = root.join("order.txt");

    // PostCompact hook sleeps 80ms then appends "compact"; PromptSubmit appends "prompt".
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "a-compact",
        &json!({
            "events": ["PostCompact"],
            "command": ["/bin/sh", "-c", format!("sleep 0.08; echo compact >> '{}'; printf '%s' '{{\"context\":\"from-compact\"}}'", order_log.display())]
        }),
    );
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "b-prompt",
        &json!({
            "events": ["PromptSubmit"],
            "command": ["/bin/sh", "-c", format!("echo prompt >> '{}'; printf '%s' '{{\"context\":\"from-prompt\"}}'", order_log.display())]
        }),
    );
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "c-posttool",
        &json!({
            "events": ["PostTool"],
            "command": ["/bin/sh", "-c", "printf '%s' '{\"context\":\"from-posttool\"}'"]
        }),
    );

    // Initial turn establishes cursor at step 5.
    fs::write(
        &transcript,
        format!(
            "{}\n",
            json!({"step_index": 5, "type": "USER_INPUT", "source": "USER", "content": "first"})
        ),
    )
    .unwrap();
    let mut pi0 = recorded_payloads()["agy"]["preInvocation"].clone();
    pi0["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    pi0["transcriptPath"] = Value::String(transcript.to_str().unwrap().to_string());
    let _ = run_hooks(
        Agent::Agy,
        "PreInvocation",
        &pi0.to_string(),
        Some(home.to_str().unwrap()),
    );
    fs::write(&order_log, "").unwrap();

    // PostToolUse saves pending context.
    let mut pt = recorded_payloads()["agy"]["postToolUseEdit"].clone();
    pt["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    pt["transcriptPath"] = Value::String(transcript.to_str().unwrap().to_string());
    assert_eq!(
        run_hooks(
            Agent::Agy,
            "PostToolUse",
            &pt.to_string(),
            Some(home.to_str().unwrap())
        ),
        "{}"
    );

    // Append CHECKPOINT + USER_INPUT after cursor 5.
    let mut content = fs::read_to_string(&transcript).unwrap();
    content.push_str(&format!(
        "{}\n{}\n",
        json!({"step_index": 10, "type": "CHECKPOINT", "source": "SYSTEM", "content": ""}),
        json!({"step_index": 11, "type": "USER_INPUT", "source": "USER", "content": "hi"})
    ));
    fs::write(&transcript, content).unwrap();

    let mut pi = recorded_payloads()["agy"]["preInvocationAfterCompaction"].clone();
    pi["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    pi["transcriptPath"] = Value::String(transcript.to_str().unwrap().to_string());
    let out = run_hooks(
        Agent::Agy,
        "PreInvocation",
        &pi.to_string(),
        Some(home.to_str().unwrap()),
    );
    let parsed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        parsed,
        json!({
            "injectSteps": [
                {"systemMessage": {"systemMessage": "from-posttool"}},
                {"systemMessage": {"systemMessage": "from-compact"}},
                {"systemMessage": {"systemMessage": "from-prompt"}}
            ]
        })
    );
    assert_eq!(fs::read_to_string(&order_log).unwrap(), "compact\nprompt\n");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn agy_mcp_resolution_claude_monitor_fifo_transcript_and_pending_symlinks() {
    let root = temp_dir("agentkit-edge");
    let home = root.join("home");
    let cwd = root.join("work");
    let cap = root.join("cap.jsonl");
    fs::create_dir_all(&cwd).unwrap();

    // Capture all PreTool / Stop events.
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "cap",
        &json!({
            "events": ["PreTool", "Stop", "SessionStart"],
            "command": ["/bin/sh", "-c", format!("cat >> '{}'; printf '\\n' >> '{}'", cap.display(), cap.display())]
        }),
    );

    // 1. Agy eager MCP splitting with tool files and toolSummary handling.
    let mcp_dir = home.join(".gemini").join("antigravity-cli").join("mcp");
    fs::create_dir_all(mcp_dir.join("t3_code")).unwrap();
    fs::write(
        mcp_dir.join("t3_code").join("thread_read.json"),
        json!({"parameters": {"properties": {"threadId": {}}}}).to_string(),
    )
    .unwrap();
    fs::write(
        mcp_dir.join("t3_code").join("summarize.json"),
        json!({"parameters": {"properties": {"toolSummary": {}}}}).to_string(),
    )
    .unwrap();

    let mut ev = recorded_payloads()["agy"]["preToolUseShell"].clone();
    ev["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    ev["toolCall"] = json!({
        "name": "mcp_t3_code_thread_read",
        "args": {"threadId": "1", "toolSummary": "strip me"}
    });
    assert_eq!(
        run_hooks(
            Agent::Agy,
            "PreToolUse",
            &ev.to_string(),
            Some(home.to_str().unwrap())
        ),
        "{\"decision\":\"allow\"}"
    );
    ev["toolCall"] = json!({
        "name": "mcp_t3_code_summarize",
        "args": {"toolSummary": "keep me"}
    });
    assert_eq!(
        run_hooks(
            Agent::Agy,
            "PreToolUse",
            &ev.to_string(),
            Some(home.to_str().unwrap())
        ),
        "{\"decision\":\"allow\"}"
    );

    // 2. Claude Monitor with command -> shell, without command -> unknown.
    let mut mon = recorded_payloads()["claude"]["preToolUseShell"].clone();
    mon["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    mon["tool_name"] = Value::String("Monitor".to_string());
    mon["tool_input"] = json!({"command": "tail -f log"});
    let _ = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &mon.to_string(),
        Some(home.to_str().unwrap()),
    );
    mon["tool_input"] = json!({"url": "wss://example.test"});
    let _ = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &mon.to_string(),
        Some(home.to_str().unwrap()),
    );

    // 3. Agy FIFO transcript path does not block and acts as no transcript.
    let fifo = root.join("transcript.fifo");
    let c_fifo = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
    let mut stop_ev = recorded_payloads()["agy"]["stop"].clone();
    stop_ev["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    stop_ev["transcriptPath"] = Value::String(fifo.to_str().unwrap().to_string());
    assert_eq!(
        run_hooks(
            Agent::Agy,
            "Stop",
            &stop_ev.to_string(),
            Some(home.to_str().unwrap())
        ),
        "{}"
    );

    let events: Vec<Value> = fs::read_to_string(&cap)
        .unwrap()
        .lines()
        .map(|l| parse_json_unbounded(l).unwrap())
        .collect();
    assert_eq!(events[0]["tool_class"], "mcp");
    assert_eq!(events[0]["server"], "t3_code");
    assert_eq!(events[0]["tool"], "thread_read");
    assert_eq!(events[0]["tool_input"], json!({"threadId": "1"}));

    assert_eq!(events[1]["tool_class"], "mcp");
    assert_eq!(events[1]["server"], "t3_code");
    assert_eq!(events[1]["tool"], "summarize");
    assert_eq!(events[1]["tool_input"], json!({"toolSummary": "keep me"}));

    assert_eq!(events[2]["tool_class"], "shell");
    assert_eq!(events[2]["command"], "tail -f log");
    assert_eq!(events[3]["tool_class"], "unknown");
    assert_eq!(events[3]["tool_name"], "Monitor");
    assert_eq!(events[4]["event"], "Stop");
    assert_eq!(events[4]["stop_hook_active"], false);

    // 4. Agy pending symlink skipped while files before and after are delivered.
    let payloads = recorded_payloads();
    let conv_id = payloads["agy"]["postInvocation"]["conversationId"]
        .as_str()
        .unwrap();
    let pending = home
        .join(".agentkit")
        .join("state")
        .join("agy")
        .join(conv_id)
        .join("pending");
    fs::create_dir_all(&pending).unwrap();
    let outside = root.join("outside.txt");
    fs::write(&outside, "secret").unwrap();
    fs::write(pending.join("00000001-a.txt"), "first").unwrap();
    symlink(&outside, pending.join("00000002-b.txt")).unwrap();
    fs::write(pending.join("00000003-c.txt"), "third").unwrap();

    let mut post_inv = recorded_payloads()["agy"]["postInvocation"].clone();
    post_inv["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    let out = run_hooks(
        Agent::Agy,
        "PostInvocation",
        &post_inv.to_string(),
        Some(home.to_str().unwrap()),
    );
    let parsed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        parsed,
        json!({
            "injectSteps": [
                {"systemMessage": {"systemMessage": "first"}},
                {"systemMessage": {"systemMessage": "third"}}
            ]
        })
    );

    // 5. errors.jsonl rotation above 1 MiB keeps 0600 on both files.
    let err_log = home.join(".agentkit").join("state").join("errors.jsonl");
    fs::write(
        &err_log,
        format!("{{\"problem\":\"{}\"}}\n", "x".repeat(1024 * 1024)),
    )
    .unwrap();
    fs::set_permissions(&err_log, fs::Permissions::from_mode(0o644)).unwrap();
    let _ = run_hooks(
        Agent::Claude,
        "PreToolUse",
        "{bad",
        Some(home.to_str().unwrap()),
    );
    let rotated = home.join(".agentkit").join("state").join("errors.jsonl.1");
    assert!(rotated.is_file());
    assert_eq!(fs::metadata(&err_log).unwrap().mode() & 0o777, 0o600);
    assert_eq!(fs::metadata(&rotated).unwrap().mode() & 0o777, 0o600);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn agy_resumed_session_start_fires_and_sweeps_expired_inbox_and_usage_places_json_before_target() {
    let root = temp_dir("agentkit-agy-resume-and-usage");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();

    // 1. Resumed Antigravity conversation (transcript already has PLANNER_RESPONSE) fires
    // SessionStart hooks and sweeps expired unread inbox files.
    write_rule(
        &home.join(".agentkit/hooks"),
        "10-welcome",
        &json!({
            "events": ["SessionStart"],
            "command": ["sh", "-c", r#"printf '{"context":"welcome back"}'"#]
        }),
    );
    let transcript = root.join("transcript.jsonl");
    fs::write(
        &transcript,
        concat!(
            r#"{"step_index":0,"type":"USER_INPUT","source":"USER","content":"first"}"#,
            "\n",
            r#"{"step_index":1,"type":"PLANNER_RESPONSE","source":"MODEL","content":"done"}"#,
            "\n",
        ),
    )
    .unwrap();
    let stale_folder = home
        .join(".agentkit/state/inbox")
        .join(session_folder_name("expired-session").unwrap());
    fs::create_dir_all(&stale_folder).unwrap();
    let stale_msg = stale_folder.join("000000000000001-000000-abcdef123456-000000000060001.msg");
    fs::write(&stale_msg, "old message").unwrap();

    let out = run_hooks(
        Agent::Agy,
        "SessionStart",
        &json!({
            "conversationId": "conv-resumed",
            "cwd": root.to_str().unwrap(),
            "transcriptPath": transcript.to_str().unwrap(),
        })
        .to_string(),
        Some(home_str),
    );
    let val: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        val["injectSteps"][0]["systemMessage"]["systemMessage"],
        "welcome back"
    );
    assert!(
        !stale_msg.exists(),
        "resumed Agy SessionStart must run sweep_old_inbox and remove expired messages"
    );

    // 2. CLI help usage places [--json] before the positional target in `inbox post` (#129).
    let mut help_bytes = Vec::new();
    let rc = run_cli_with_io(
        &["--help".to_string()],
        Some(home_str.to_string()),
        |_| String::new(),
        |b| {
            help_bytes.extend_from_slice(b);
            true
        },
    );
    assert_eq!(rc, 0);
    let help = String::from_utf8_lossy(&help_bytes);
    let post_line = help
        .lines()
        .find(|line| line.contains("inbox post "))
        .expect("help text must list inbox post usage");
    let json_pos = post_line
        .find("[--json]")
        .expect("usage must show [--json]");
    let target_pos = post_line
        .find("(--t3-thread")
        .expect("usage must show target group");
    assert!(
        json_pos < target_pos,
        "inbox post usage must place [--json] before target group, got: {post_line}"
    );

    let _ = fs::remove_dir_all(&root);
}
