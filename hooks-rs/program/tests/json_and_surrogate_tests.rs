mod common;

use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::t3::js_trim;
use agentkit_hooks_runner::resume::{decode_t3_send_result, ResumeResult, T3SessionRef};
use agentkit_hooks_runner::runner::run_hooks;
use agentkit_hooks_runner::shapes::{
    encode_t3_inbox_target, error_log_lines, iso_time, normalize_lone_surrogates_in_json,
    parse_json_lenient_surrogates, parse_json_unbounded_allow_overflow_null, runner_paths,
    slice_utf16_safe, utf16_len, Agent,
};
use agentkit_hooks_runner::transcript::{read_delivery, DeliveryProbe, InboxSlot};
use common::{temp_dir, write_rule};
use serde_json::{json, Value};
use std::fs;
use std::process::Command;

#[test]
fn js_trim_and_utf16_and_iso_time_and_t3_token() {
    // ECMAScript trim strips BOM U+FEFF and excludes NEL U+0085.
    assert_eq!(js_trim("\u{FEFF}  hello \t\n\u{FEFF}"), "hello");
    assert_eq!(js_trim("\u{0085}hello\u{0085}"), "\u{0085}hello\u{0085}");

    // UTF-16 length and surrogate-safe slicing.
    let emojis = "😀".repeat(5);
    assert_eq!(utf16_len(&emojis), 10);
    assert_eq!(slice_utf16_safe(&emojis, 5), "😀😀");
    let odd = format!("a{emojis}");
    assert_eq!(slice_utf16_safe(&odd, 5), "a😀😀");
    assert_eq!(slice_utf16_safe(&odd, 4), "a😀");

    // iso_time epoch and modern UTC.
    assert_eq!(iso_time(0), "1970-01-01T00:00:00.000Z");
    assert_eq!(iso_time(1_769_850_300_250), "2026-01-31T09:05:00.250Z");

    // Opaque token format matches JS encodeT3InboxTarget.
    let tok = encode_t3_inbox_target("/tmp", "thread-1").unwrap();
    assert!(tok.starts_with("agentkit:t3:v1:"));
    assert!(!tok.contains('='));
}

#[test]
fn unbounded_json_depth_and_lone_surrogate_hook_input() {
    // Valid deeply nested JSON >128 levels parses like V8.
    let depth = 250;
    let mut deep = String::new();
    for _ in 0..depth {
        deep.push_str("{\"a\":");
    }
    deep.push('1');
    for _ in 0..depth {
        deep.push('}');
    }
    assert!(parse_json_unbounded(&deep).is_ok());

    // Unpaired UTF-16 surrogate escape in run stdin parses cleanly (normalized to U+FFFD)
    // so matching blocking hooks still fire instead of failing open.
    let root = temp_dir("agentkit-surrogate");
    let home = root.join("home");
    write_rule(
        &home.join(".agentkit/hooks"),
        "10-block-shell",
        &json!({
            "events": ["PreTool"],
            "toolClasses": ["shell"],
            "command": ["sh", "-c", r#"printf '{"decision":"block","reason":"blocked-surrogate"}'"#]
        }),
    );
    let agy_out = run_hooks(
        Agent::Agy,
        "PreToolUse",
        &format!(
            r#"{{"conversationId":"c1","cwd":"{}","toolCall":{{"name":"run_command","args":{{"CommandLine":"rm -rf / \uD800"}}}}}}"#,
            root.to_str().unwrap()
        ),
        Some(home.to_str().unwrap()),
    );
    let agy_val: Value = serde_json::from_str(&agy_out).unwrap();
    assert_eq!(agy_val["decision"], "deny");
    assert_eq!(agy_val["reason"], "blocked-surrogate");

    let claude_out = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &format!(
            r#"{{"session_id":"s1","cwd":"{}","tool_name":"Bash","tool_input":{{"command":"echo \uDC00"}}}}"#,
            root.to_str().unwrap()
        ),
        Some(home.to_str().unwrap()),
    );
    let claude_val: Value = serde_json::from_str(&claude_out).unwrap();
    assert_eq!(
        claude_val["hookSpecificOutput"]["permissionDecision"],
        "deny"
    );
    assert_eq!(
        claude_val["hookSpecificOutput"]["permissionDecisionReason"],
        "blocked-surrogate"
    );

    let lines = error_log_lines(&runner_paths(Some(home.to_str().unwrap())));
    assert!(lines.is_empty(), "no runner error expected, got: {lines:?}");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pr2a_followups_float_roundtrip_overflow_surrogates_and_relative_cwd() {
    let root = temp_dir("pr2a-followups");
    let home = root.join("home");
    let hooks_dir = home.join(".agentkit").join("hooks");
    fs::create_dir_all(&hooks_dir).unwrap();

    // 1. float_roundtrip exactness + MAX_SAFE_INTEGER cap.
    let v =
        parse_json_unbounded(r#"{"min":5e-324,"max":1.7976931348623157e308,"p1":0.1}"#).unwrap();
    assert_eq!(v["min"].as_f64(), Some(5e-324));
    assert_eq!(v["max"].as_f64(), Some(1.7976931348623157e308));
    assert_eq!(v["p1"].as_f64(), Some(0.1));

    // 2. replace_overflow_numbers_with_null only rewrites valid RFC 8259 number tokens,
    //    and hook stdout `1e400` is NEVER turned into a valid `null` reply.
    assert!(parse_json_unbounded_allow_overflow_null(r#"{"a":01e400}"#).is_err());
    assert!(parse_json_unbounded_allow_overflow_null(r#"{"a":1.e400}"#).is_err());
    assert!(parse_json_unbounded_allow_overflow_null(r#"{"a":+1e400}"#).is_err());
    assert!(parse_json_unbounded_allow_overflow_null(r#"{"a":foo1e400}"#).is_err());
    assert!(parse_json_unbounded_allow_overflow_null(r#"{"a":1e400bar}"#).is_err());
    let ok_ov =
        parse_json_unbounded_allow_overflow_null(r#"{"a":1e400,"b":-1e400,"s":"1e400"}"#).unwrap();
    assert_eq!(ok_ov, json!({"a": null, "b": null, "s": "1e400"}));

    write_rule(
        &hooks_dir,
        "10-overflow-stdout",
        &json!({
            "events": ["PromptSubmit"],
            "command": ["sh", "-c", "printf '1e400'"]
        }),
    );
    let _ = run_hooks(
        Agent::Claude,
        "UserPromptSubmit",
        &json!({"session_id": "s-ov", "cwd": root.to_str().unwrap(), "prompt": "hi"}).to_string(),
        Some(home.to_str().unwrap()),
    );
    let paths = runner_paths(Some(home.to_str().unwrap()));
    let logs = error_log_lines(&paths);
    assert!(
        logs.iter()
            .any(|l| l.contains("10-overflow-stdout") && l.contains("1e400")),
        "hook stdout 1e400 must fail and be logged, got: {logs:?}"
    );

    // 3. Lone UTF-16 surrogate normalization (string- and backslash-parity-aware).
    assert_eq!(
        normalize_lone_surrogates_in_json(
            r#"{"a":"\\uD800","b":"\\\uD800","c":"\uD83D\uDE00","d":"\uD800\uD83D\uDE00","e":"\uDC00"}"#
        ),
        r#"{"a":"\\uD800","b":"\\\uFFFD","c":"\uD83D\uDE00","d":"\uFFFD\uD83D\uDE00","e":"\uFFFD"}"#
    );
    // Outside quotes is untouched (remains invalid JSON).
    assert!(parse_json_lenient_surrogates(r#"\uD800"#).is_err());
    let parsed_surr = parse_json_lenient_surrogates(
        r#"{"lit":"\\uD800","esc":"\\\uD800","pair":"\uD83D\uDE00","lone":"\uD800"}"#,
    )
    .unwrap();
    assert_eq!(parsed_surr["lit"], r"\uD800");
    assert_eq!(parsed_surr["esc"], "\\\u{FFFD}");
    assert_eq!(parsed_surr["pair"], "😀");
    assert_eq!(parsed_surr["lone"], "\u{FFFD}");

    // 3a. Hook stdout reply with lone surrogate parses cleanly with \uFFFD.
    let home_surr = root.join("home-surr");
    write_rule(
        &home_surr.join(".agentkit/hooks"),
        "10-surr",
        &json!({
            "events": ["PromptSubmit"],
            "command": ["sh", "-c", r#"printf '{"context":"hi \uD800 world"}'"#]
        }),
    );
    let out_surr = run_hooks(
        Agent::Claude,
        "UserPromptSubmit",
        &json!({"session_id": "s1", "cwd": root.to_str().unwrap(), "prompt": "go"}).to_string(),
        Some(home_surr.to_str().unwrap()),
    );
    let out_val: Value = serde_json::from_str(&out_surr).unwrap();
    assert_eq!(
        out_val["hookSpecificOutput"]["additionalContext"],
        "hi \u{FFFD} world"
    );

    // 3b. Transcript JSONL line with lone surrogate confirms delivery.
    let tr_path = root.join("surr-transcript.jsonl");
    fs::write(
        &tr_path,
        "{\"type\":\"attachment\",\"attachment\":{\"type\":\"hook_additional_context\",\"hookEvent\":\"PostToolUse\",\"content\":[\"\\uD800 [inbox:abc123]\\nhello\"]}}\n",
    )
    .unwrap();
    let ev = read_delivery(
        Agent::Claude,
        tr_path.to_str().unwrap(),
        &DeliveryProbe {
            slot: InboxSlot::PostTool,
            expected_text: "[inbox:abc123]\nhello".to_string(),
            claimed_at_ms: 0,
            turn_key: None,
            transcript_offset: 0,
        },
    )
    .unwrap()
    .unwrap();
    assert!(ev.confirmed);

    // 3c. t3 stdout with lone surrogate in optional link decodes cleanly.
    let t3_res = decode_t3_send_result(
        "th-1",
        T3SessionRef {
            thread_id: "th-1".to_string(),
            base_dir: "/srv/t3".to_string(),
        },
        r#"{"threadId":"th-1","link":"https://t3/\uD800","messageId":"m1","runId":"r1","status":"running","delivery":"started"}"#,
    );
    assert!(matches!(t3_res, ResumeResult::Resumed { .. }));

    // 3d. run stdin with lone surrogate + Agy MCP stringified JSON args parse cleanly (no fail-open).
    write_rule(
        &home_surr.join(".agentkit/hooks"),
        "20-block-mcp",
        &json!({
            "events": ["PreTool"],
            "toolClasses": ["mcp"],
            "command": ["sh", "-c", r#"printf '{"decision":"block","reason":"mcp-blocked"}'"#]
        }),
    );
    let mcp_stdin_out = run_hooks(
        Agent::Agy,
        "PreToolUse",
        &format!(
            r#"{{"conversationId":"c1","cwd":"{}","toolCall":{{"name":"call_mcp_tool","args":{{"ServerName":"srv","ToolName":"op","Arguments":"{{\"x\":\"\\uD800\"}}"}}}}}}"#,
            root.to_str().unwrap()
        ),
        Some(home_surr.to_str().unwrap()),
    );
    let mcp_val: Value = serde_json::from_str(&mcp_stdin_out).unwrap();
    assert_eq!(mcp_val["decision"], "deny");
    assert_eq!(mcp_val["reason"], "mcp-blocked");

    // 4. Deleted runner cwd with relative raw.cwd + relative file_path / transcript_path / apply_patch fails open.
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    let home_rel = root.join("home-rel");
    write_rule(
        &home_rel.join(".agentkit/hooks"),
        "block-all",
        &json!({
            "events": ["PreTool"],
            "command": ["sh", "-c", r#"printf '{"decision":"block","reason":"should-not-run"}'"#]
        }),
    );
    for (agent_arg, payload) in [
        (
            "claude",
            r#"{"cwd":"rel-dir","transcript_path":"rel.jsonl","tool_name":"Read","tool_input":{"file_path":"a.txt"}}"#,
        ),
        (
            "codex",
            r#"{"cwd":"rel-dir","tool_name":"apply_patch","tool_input":{"command":"*** Add File: a.txt\n+hi"}}"#,
        ),
    ] {
        let dead_cwd = root.join(format!("dead-rel-{agent_arg}"));
        fs::create_dir_all(&dead_cwd).unwrap();
        let child = Command::new("python3")
            .args([
                "-c",
                "import os,subprocess,sys; os.chdir(sys.argv[1]); os.rmdir(sys.argv[1]); p=subprocess.run(sys.argv[3:], input=sys.argv[2].encode(), capture_output=True); sys.stdout.buffer.write(p.stdout); sys.exit(p.returncode)",
                dead_cwd.to_str().unwrap(),
                payload,
                bin,
                "--home",
                home_rel.to_str().unwrap(),
                "run",
                agent_arg,
                "PreToolUse",
            ])
            .output()
            .unwrap();
        assert_eq!(child.status.code(), Some(0));
        assert_eq!(
            child.stdout, b"",
            "relative path resolution in deleted cwd must fail open for {agent_arg}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn large_integral_mcp_arguments_serialize_as_json_integers() {
    let root = temp_dir("agentkit-mcp-large-ints");
    let home = root.join("home");
    let hooks_dir = home.join(".agentkit").join("hooks");
    let cap_file = root.join("mcp-ints.json");
    fs::create_dir_all(&hooks_dir).unwrap();

    write_rule(
        &hooks_dir,
        "mcp_ints",
        &json!({
            "events": ["PreTool"],
            "toolClasses": ["mcp"],
            "command": ["sh", "-c", format!("cat > '{}'", cap_file.display())]
        }),
    );

    let payload = format!(
        r#"{{"cwd":"{}","tool_name":"mcp__srv__tool","tool_input":{{"pow53":9007199254740992,"neg_pow53":-9007199254740992,"i64_min":-9223372036854775808,"max_f64_u64":18446744073709549568,"pow64":18446744073709551616,"below_i64_min":-9223372036854777856,"frac":1.5,"neg_zero":-0.0}}}}"#,
        root.to_str().unwrap()
    );
    let _ = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &payload,
        Some(home.to_str().unwrap()),
    );

    let cap_raw = fs::read_to_string(&cap_file).unwrap();
    for expected in [
        r#""pow53":9007199254740992,"#,
        r#""neg_pow53":-9007199254740992,"#,
        r#""i64_min":-9223372036854775808,"#,
        r#""max_f64_u64":18446744073709549568,"#,
        r#""frac":1.5,"#,
        r#""neg_zero":0}"#,
    ] {
        assert!(
            cap_raw.contains(expected),
            "expected {expected} in captured MCP event JSON, got: {cap_raw}"
        );
    }
    assert!(
        !cap_raw.contains("9007199254740992.0"),
        "2^53 must serialize as JSON integer, not float: {cap_raw}"
    );
    assert!(
        !cap_raw.contains("18446744073709551615"),
        "2^64 must not saturate to u64::MAX: {cap_raw}"
    );

    let cap_val: Value = parse_json_unbounded(&cap_raw).unwrap();
    assert_eq!(
        cap_val["tool_input"]["pow53"].as_u64(),
        Some(9_007_199_254_740_992)
    );
    assert_eq!(
        cap_val["tool_input"]["neg_pow53"].as_i64(),
        Some(-9_007_199_254_740_992)
    );
    assert_eq!(cap_val["tool_input"]["i64_min"].as_i64(), Some(i64::MIN));
    assert_eq!(
        cap_val["tool_input"]["max_f64_u64"].as_u64(),
        Some(18_446_744_073_709_549_568)
    );
    assert_eq!(
        cap_val["tool_input"]["pow64"].as_f64(),
        Some(18_446_744_073_709_551_616.0)
    );
    assert_eq!(
        cap_val["tool_input"]["below_i64_min"].as_f64(),
        Some(-9_223_372_036_854_777_856.0)
    );

    let _ = fs::remove_dir_all(&root);
}
