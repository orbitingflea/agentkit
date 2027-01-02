mod common;

use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hooks_runner::adapters::{is_agy_compact_command, try_codex_patch_files};
use agentkit_hooks_runner::inbox::session_folder_name;
use agentkit_hooks_runner::shapes::Agent;
use common::{recorded_payloads, run_hooks, temp_dir, write_rule};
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
fn codex_audio_eviction_fires_no_postcompact() {
    let root = temp_dir("agentkit-codex-audio");
    let home = root.join("home");
    let transcript = root.join("rollout.jsonl");
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "restore",
        &json!({
            "events": ["PostCompact"],
            "command": ["/bin/sh", "-c", r#"printf '%s' '{"context":"restored"}'"#]
        }),
    );
    let record = |kind: &str, payload: Value| json!({"timestamp": "2026-12-29T22:44:26.745Z", "type": kind, "payload": payload});
    let compacted = |response_id: Value, history: &[&Value]| {
        record(
            "compacted",
            json!({"message": "", "replacement_history": history, "compaction_response_id": response_id}),
        )
    };
    // The run is empty when no PostCompact hook fired.
    let restores = |lines: &[Value]| {
        let text: String = lines.iter().map(|line| format!("{line}\n")).collect();
        // Codex can still be writing a later record.
        let text = text + r#"{"type":"response_i"#;
        fs::write(&transcript, text).unwrap();
        let mut start = recorded_payloads()["codex"]["sessionStartAfterCompaction"].clone();
        start["transcript_path"] = json!(transcript);
        start["cwd"] = json!(root);
        let out = run_hooks(
            Agent::Codex,
            "SessionStart",
            &start.to_string(),
            home.to_str(),
        );
        assert!(out.is_empty() || out.contains("restored"), "{out}");
        !out.is_empty()
    };

    // Longer than one read of the backward scan, as real base64 clips are.
    let clip = json!({"type": "message", "role": "user", "content": [
        {"type": "input_audio", "audio_url": "A".repeat(200_000)}
    ]});
    let summary = json!({"type": "compaction", "encrypted_content": "summary"});
    let call =
        json!({"type": "function_call", "name": "shell", "call_id": "c1", "arguments": "{}"});
    let output = json!({"type": "function_call_output", "call_id": "c1", "output": "ok"});
    let answer = json!({"type": "message", "role": "assistant", "content": []});
    let after = record("world_state", json!({"full": true}));

    let real = compacted(json!("resp_1"), &[&clip, &clip, &summary]);
    let eviction = compacted(Value::Null, &[&clip, &summary, &call, &output, &clip]);
    let answered = compacted(Value::Null, &[&clip, &answer, &clip]);
    // No model output follows the summary, so the restore of that compaction can still be due.
    let eviction_before_reply = compacted(Value::Null, &[&clip, &summary, &clip]);
    // A new context window drops the old conversation without a model request.
    let new_window = compacted(Value::Null, &[&clip]);

    assert!(restores(&[real.clone(), after.clone()]));
    assert!(!restores(&[
        real.clone(),
        after.clone(),
        eviction.clone(),
        after.clone()
    ]));
    assert!(!restores(&[answered, after.clone()]));
    assert!(restores(&[
        eviction.clone(),
        after.clone(),
        real.clone(),
        after.clone()
    ]));
    assert!(restores(&[
        real,
        after.clone(),
        eviction_before_reply,
        after.clone()
    ]));
    assert!(restores(&[eviction.clone(), new_window, after.clone()]));
    assert!(restores(&[after.clone()]));

    let restores_raw = |raw: &str, expect_error: bool| {
        let error_log = home.join(".agentkit").join("state").join("errors.jsonl");
        let _ = fs::remove_file(&error_log);
        fs::write(&transcript, raw).unwrap();
        let mut start = recorded_payloads()["codex"]["sessionStartAfterCompaction"].clone();
        start["transcript_path"] = json!(transcript);
        start["cwd"] = json!(root);
        let out = run_hooks(
            Agent::Codex,
            "SessionStart",
            &start.to_string(),
            home.to_str(),
        );
        assert!(out.is_empty() || out.contains("restored"), "{out}");
        let logged = fs::read_to_string(&error_log).unwrap_or_default();
        if expect_error {
            assert!(!logged.is_empty(), "expected rollout parse error");
        } else {
            assert!(logged.is_empty(), "unexpected hook errors: {logged}");
        }
        !out.is_empty()
    };

    assert!(restores_raw(
        &format!(
            "{eviction}\n{after}\n{{\"timestamp\":\"2026-12-29T22:45:00Z\",\"type\":\"compacted\",\"payload\":{{\"message\":\"\""
        ),
        false,
    ));
    assert!(restores_raw(
        &format!("{eviction}\n{after}\n{{\"timestamp\":\"2026-12-29T22:45:00Z\",\"type\":\"comp"),
        false,
    ));
    assert!(restores_raw(
        &format!("{eviction}\n{after}\n{{\"timestamp\":\"2026-12-29T22:45:00Z\""),
        false,
    ));
    assert!(!restores_raw(
        &format!(
            "{eviction}\n{after}\n{{\"payload\":{{\"type\":\"compacted\"}},\"type\":\"response_item\",\"extra\":"
        ),
        false,
    ));
    assert!(!restores_raw(
        &format!("{eviction}\r\n\r\n{after}\n\n"),
        false,
    ));
    assert!(!restores_raw(&format!("{eviction}\n{clip}\n{after}\n"), false));
    assert!(restores_raw(
        &format!("{eviction}\n{{\"payload\":{{\"compaction_response_id\":\"resp_1\"}}}}\n"),
        true,
    ));
    assert!(restores_raw(
        &format!("{eviction}\n{{\"type\":\"response_i\n"),
        true,
    ));
    assert!(restores_raw(
        &format!("{eviction}\n{{\"type\":\"response_item\",\"type\":\"compacted\"}}\n"),
        true,
    ));
    assert!(restores_raw(
        r#"{"timestamp":"2026-12-29T22:44:26.745Z","type":"compacted","payload":{"replacement_history":[{"type":"message","role":"assistant"},{"role":"user"}],"compaction_response_id":null}}
"#,
        true,
    ));

    let _ = fs::remove_dir_all(&root);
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
fn agy_resumed_session_start_fires_and_sweeps_expired_inbox() {
    let root = temp_dir("agentkit-agy-resume");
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
    let stale_msg =
        stale_folder.join("000000000000001-000000-abcdef123456-000000000060001-none.msg");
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

    let _ = fs::remove_dir_all(&root);
}
