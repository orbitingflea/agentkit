mod common;

use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hooks_runner::runner::{resolve_program, run_child_with_timeout, run_hooks};
use agentkit_hooks_runner::shapes::{error_log_lines, runner_paths, safe_name, utf16_len, Agent};
use common::{output_with_stdin, recorded_payloads, temp_dir, write_rule};
use serde_json::{json, Value};
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

#[test]
fn code_point_ordering_multi_source_disabled_and_project_hooks() {
    let root = temp_dir("agentkit-rules");
    let home = root.join("home");
    let src_dir = root.join("source-a");
    let proj_dir = root.join("project");
    let deep_dir = proj_dir.join("sub").join("deep");
    fs::create_dir_all(&deep_dir).unwrap();
    fs::create_dir_all(src_dir.join("hooks")).unwrap();

    // Write host config with source-a and disabledHooks.
    fs::create_dir_all(home.join(".agentkit")).unwrap();
    fs::write(
        home.join(".agentkit").join("config.json"),
        json!({
            "sources": [src_dir.to_str().unwrap()],
            "disabledHooks": ["skip-me"]
        })
        .to_string(),
    )
    .unwrap();

    let says = |txt: &str| {
        json!({
            "events": ["SessionStart"],
            "command": ["/bin/sh", "-c", format!("printf '%s' '{{\"context\":\"{txt}\"}}'")]
        })
    };

    // Code-point sorting across sources + home hooks.
    write_rule(&src_dir.join("hooks"), "10", &says("10"));
    write_rule(&src_dir.join("hooks"), "skip-me", &says("SKIPPED"));
    write_rule(&src_dir.join("hooks"), "dup", &says("DUP-SRC"));
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "dup",
        &says("DUP-HOME"),
    );
    for name in ["b", "\u{1F600}", "a", "9", "\u{FF5E}", "B"] {
        write_rule(&home.join(".agentkit").join("hooks"), name, &says(name));
    }
    // Project hook with same name as disabled user hook still runs after user hooks.
    write_rule(
        &proj_dir.join(".agentkit").join("hooks"),
        "skip-me",
        &says("PROJ"),
    );

    let mut payload = recorded_payloads()["claude"]["sessionStart"].clone();
    payload["cwd"] = Value::String(deep_dir.to_str().unwrap().to_string());
    let out = run_hooks(
        Agent::Claude,
        "SessionStart",
        &payload.to_string(),
        Some(home.to_str().unwrap()),
    );
    let parsed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        parsed["hookSpecificOutput"]["additionalContext"],
        Value::String(["10", "9", "B", "a", "b", "\u{FF5E}", "\u{1F600}", "PROJ"].join("\n\n"))
    );

    // Duplicate user hook logged at SessionStart.
    let errs: Vec<Value> = error_log_lines(&runner_paths(Some(home.to_str().unwrap())))
        .into_iter()
        .map(|l| parse_json_unbounded(&l).unwrap())
        .collect();
    assert!(errs.iter().any(|v| v["problem"]
        .as_str()
        .is_some_and(|p| p.contains("duplicate hook name \"dup\""))));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_disabled_module_stops_its_hooks_before_the_next_sync() {
    let root = temp_dir("agentkit-module-switch");
    let home = root.join("home");
    let assets = root.join("assets");
    let state = home.join(".agentkit").join("state");
    fs::create_dir_all(&state).unwrap();
    for module in ["memory", "task"] {
        write_rule(
            &assets.join(module).join("hooks"),
            module,
            &json!({
                "events": ["SessionStart"],
                "command": ["/bin/sh", "-c", format!("printf '{{\"context\":\"{module}\"}}'")]
            }),
        );
    }
    let synced = json!([assets.join("memory"), assets.join("task")]);
    fs::write(state.join("module-sources.json"), synced.to_string()).unwrap();
    let mut payload = recorded_payloads()["claude"]["sessionStart"].clone();
    payload["cwd"] = json!(root);
    let context = || {
        let home = Some(home.to_str().unwrap());
        let out = run_hooks(Agent::Claude, "SessionStart", &payload.to_string(), home);
        let reply: Value = serde_json::from_str(&out).unwrap();
        reply["hookSpecificOutput"]["additionalContext"].clone()
    };

    assert_eq!(context(), "memory\n\ntask");
    fs::write(
        home.join(".agentkit").join("config.json"),
        r#"{"modules":{"memory":false}}"#,
    )
    .unwrap();
    assert_eq!(context(), "task");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn handoff_file_utf16_surrogate_boundary_and_permissions() {
    let root = temp_dir("agentkit-handoff");
    let home = root.join("home");
    let cwd = root.join("work");
    fs::create_dir_all(&cwd).unwrap();

    for payload_text in ["😀".repeat(6000), format!("a{}", "😀".repeat(6000))] {
        let content_file = root.join("payload.json");
        fs::write(
            &content_file,
            json!({ "context": payload_text }).to_string(),
        )
        .unwrap();
        write_rule(
            &home.join(".agentkit").join("hooks"),
            "big",
            &json!({
                "events": ["SessionStart"],
                "command": ["/bin/cat", content_file.to_str().unwrap()]
            }),
        );
        let mut ev = recorded_payloads()["claude"]["sessionStart"].clone();
        ev["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
        let out = run_hooks(
            Agent::Claude,
            "SessionStart",
            &ev.to_string(),
            Some(home.to_str().unwrap()),
        );
        let parsed: Value = serde_json::from_str(&out).unwrap();
        let ctx = parsed["hookSpecificOutput"]["additionalContext"]
            .as_str()
            .unwrap();
        assert!(utf16_len(ctx) <= 10_000);
        let prefix = "full context written to ";
        let start = ctx.find(prefix).unwrap() + prefix.len();
        let end = ctx[start..].find(". Read that file").unwrap() + start;
        let handoff_path = &ctx[start..end];
        assert_eq!(fs::read_to_string(handoff_path).unwrap(), payload_text);
        let meta = fs::metadata(handoff_path).unwrap();
        assert_eq!(meta.mode() & 0o777, 0o600);
        let dir_meta = fs::metadata(Path::new(handoff_path).parent().unwrap()).unwrap();
        assert_eq!(dir_meta.mode() & 0o777, 0o700);
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn poll_loop_timeout_grandchild_pipes_and_over_1mib_stdout() {
    let root = temp_dir("agentkit-poll");
    let home = root.join("home");
    let cwd = root.join("work");
    fs::create_dir_all(&cwd).unwrap();

    // 1. Timeout kills process group even when grandchild holds pipes open.
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "slow",
        &json!({
            "events": ["PreTool"],
            "timeoutSeconds": 0.25,
            "command": ["/bin/sh", "-c", "sleep 30 & wait"]
        }),
    );
    let mut ev = recorded_payloads()["claude"]["preToolUseShell"].clone();
    ev["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    let started = Instant::now();
    let out = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &ev.to_string(),
        Some(home.to_str().unwrap()),
    );
    assert_eq!(out, "");
    assert!(started.elapsed() < Duration::from_secs(3));
    let errs = error_log_lines(&runner_paths(Some(home.to_str().unwrap())));
    assert!(errs.iter().any(|l| l.contains("timed out after 0.25 s")));

    // 2. Exit 2 with >1 MiB stdout still blocks with stderr reason (no early SIGPIPE).
    fs::remove_dir_all(home.join(".agentkit").join("hooks")).unwrap();
    write_rule(
        &home.join(".agentkit").join("hooks"),
        "big-block",
        &json!({
            "events": ["PreTool"],
            "command": ["/bin/sh", "-c", "dd if=/dev/zero bs=4096 count=300 2>/dev/null | tr '\\0' 'x'; echo 'blocked-despite-big-stdout' >&2; exit 2"]
        }),
    );
    let out = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &ev.to_string(),
        Some(home.to_str().unwrap()),
    );
    let parsed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        parsed["hookSpecificOutput"]["permissionDecision"],
        Value::String("deny".to_string())
    );
    assert_eq!(
        parsed["hookSpecificOutput"]["permissionDecisionReason"],
        Value::String("blocked-despite-big-stdout".to_string())
    );

    // 3. Concurrent execution: two 200ms hooks finish in < 350ms total.
    fs::remove_dir_all(home.join(".agentkit").join("hooks")).unwrap();
    for name in ["h1", "h2"] {
        write_rule(
            &home.join(".agentkit").join("hooks"),
            name,
            &json!({
                "events": ["SessionStart"],
                "command": ["/bin/sh", "-c", format!("sleep 0.2; printf '%s' '{{\"context\":\"{name}\"}}'")]
            }),
        );
    }
    let mut ss = recorded_payloads()["claude"]["sessionStart"].clone();
    ss["cwd"] = Value::String(cwd.to_str().unwrap().to_string());
    let t0 = Instant::now();
    let out = run_hooks(
        Agent::Claude,
        "SessionStart",
        &ss.to_string(),
        Some(home.to_str().unwrap()),
    );
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(380),
        "expected concurrent execution, took {elapsed:?}"
    );
    let parsed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        parsed["hookSpecificOutput"]["additionalContext"],
        Value::String("h1\n\nh2".to_string())
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_program_and_missing_cwd_and_fifo_error_log() {
    let root = temp_dir("agentkit-misc");
    let home = root.join("home");
    let hooks_dir = home.join(".agentkit").join("hooks");
    fs::create_dir_all(&hooks_dir).unwrap();
    let local_script = hooks_dir.join("check.sh");
    fs::write(&local_script, "#!/bin/sh\necho blocked >&2\nexit 2\n").unwrap();
    fs::set_permissions(&local_script, fs::Permissions::from_mode(0o755)).unwrap();

    assert_eq!(
        resolve_program("check.sh", hooks_dir.to_str().unwrap()),
        local_script.to_str().unwrap()
    );
    assert_eq!(
        resolve_program("tools/sub.sh", hooks_dir.to_str().unwrap()),
        hooks_dir.join("tools").join("sub.sh").to_str().unwrap()
    );
    assert_eq!(resolve_program("sh", hooks_dir.to_str().unwrap()), "sh");

    // Missing cwd gets an empty read-only folder.
    write_rule(
        &hooks_dir,
        "check",
        &json!({ "events": ["PreTool"], "command": ["check.sh"] }),
    );
    let mut ev = recorded_payloads()["claude"]["preToolUseShell"].clone();
    ev["cwd"] = Value::String(root.join("does-not-exist").to_str().unwrap().to_string());
    let out = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &ev.to_string(),
        Some(home.to_str().unwrap()),
    );
    assert!(out.contains("blocked"));

    // FIFO where errors.jsonl goes never hangs.
    let state_dir = home.join(".agentkit").join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let fifo = state_dir.join("errors.jsonl");
    let c_fifo = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
    let out = run_hooks(
        Agent::Claude,
        "PreToolUse",
        "{not-json",
        Some(home.to_str().unwrap()),
    );
    assert_eq!(out, "");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn streaming_hook_cannot_starve_timeout() {
    let start = Instant::now();
    let outcome = run_child_with_timeout(
        "/bin/sh",
        &["-c", "yes 0123456789abcdef0123456789abcdef"],
        None,
        "",
        0.25,
    );
    let elapsed = start.elapsed();
    assert!(outcome.timed_out, "streaming hook must time out");
    assert!(
        elapsed < Duration::from_secs(2),
        "streaming hook starved timeout: elapsed={elapsed:?}"
    );
}

#[test]
fn early_pipe_close_reaps_without_sleep_cliff() {
    #[cfg(target_os = "linux")]
    let mut min_elapsed = Duration::MAX;
    for _ in 0..5 {
        #[cfg(target_os = "linux")]
        let start = Instant::now();
        let outcome = run_child_with_timeout(
            "/bin/sh",
            &["-c", "exec 1>&- 2>&-; sleep 0.001; exit 7"],
            None,
            "",
            5.0,
        );
        #[cfg(target_os = "linux")]
        {
            min_elapsed = min_elapsed.min(start.elapsed());
        }
        assert_eq!(outcome.spawn_error, None);
        assert!(!outcome.timed_out);
        assert_eq!(outcome.code, Some(7));
        assert_eq!(outcome.signal, None);
    }
    #[cfg(target_os = "linux")]
    assert!(
        min_elapsed < Duration::from_millis(18),
        "expected pidfd reap without 20 ms sleep cliff, min_elapsed={min_elapsed:?}"
    );
}

#[test]
fn grandchild_holding_pipes_honors_post_exit_grace_window() {
    let root = temp_dir("agentkit-grace");
    let pid_file = root.join("grandchild.pid");
    let script = format!(
        "sleep 6 & echo $! > '{}'; printf 'from-child'",
        pid_file.display()
    );
    let start = Instant::now();
    let outcome = run_child_with_timeout("/bin/sh", &["-c", &script], None, "", 10.0);
    let elapsed = start.elapsed();
    if elapsed < Duration::from_secs(4) {
        if let Ok(raw) = fs::read_to_string(&pid_file) {
            if let Ok(pid) = raw.trim().parse::<libc::pid_t>() {
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
    }
    let _ = fs::remove_dir_all(&root);
    assert_eq!(outcome.spawn_error, None);
    assert!(!outcome.timed_out);
    assert_eq!(outcome.code, Some(0));
    assert_eq!(outcome.stdout, "from-child");
    assert!(
        elapsed >= Duration::from_millis(900) && elapsed < Duration::from_secs(3),
        "expected ~1 s post-exit pipe grace window, elapsed={elapsed:?}"
    );
}

#[test]
fn nonutf8_deep_json_js_numbers_astral_and_deleted_cwd() {
    let root = temp_dir("agentkit-runner-edge");
    let home = root.join("home");
    let hooks_dir = home.join(".agentkit").join("hooks");
    fs::create_dir_all(&hooks_dir).unwrap();

    // 1. Astral emoji safe_name & agy pending filename match JS UTF-16 code units (__).
    assert_eq!(safe_name("session-😀"), "session-__");
    write_rule(
        &hooks_dir,
        "ctx",
        &json!({
            "events": ["PostTool"],
            "command": ["sh", "-c", "printf '{\"context\":\"astral-ok\"}'"]
        }),
    );
    let post = json!({
        "conversationId": "session-😀",
        "stepIdx": 3,
        "cwd": root.to_str().unwrap(),
        "toolCall": {"id": "t-😀", "name": "run_command", "args": {"CommandLine": "ls"}}
    });
    let _ = run_hooks(
        Agent::Agy,
        "PostToolUse",
        &post.to_string(),
        Some(home.to_str().unwrap()),
    );
    assert!(home
        .join(".agentkit/state/agy/session-__/pending/00000003-t-__.txt")
        .is_file());

    // 2. Deeply nested JSON (> MAX_JSON_DEPTH) fails open cleanly instead of overflowing stack.
    let deep = format!("{}{}", "[".repeat(30_000), "]".repeat(30_000));
    let deep_out = run_hooks(
        Agent::Agy,
        "PreToolUse",
        &deep,
        Some(home.to_str().unwrap()),
    );
    assert_eq!(deep_out, r#"{"decision":"allow"}"#);

    // 3. Overflowing number literal (1e400) and JS MCP key/number normalization.
    let cap_file = root.join("mcp-cap.json");
    write_rule(
        &hooks_dir,
        "mcp_cap",
        &json!({
            "events": ["PreTool"],
            "toolClasses": ["mcp"],
            "command": ["sh", "-c", format!("cat > '{}'; printf '{{\"decision\":\"block\",\"reason\":\"ok\"}}'", cap_file.display())]
        }),
    );
    let mcp_payload = format!(
        r#"{{"cwd":"{}","tool_name":"mcp__srv__tool","tool_input":{{"b":1,"10":2,"x":1.0,"safe":9007199254740991,"big":9007199254740993,"u64over":18446744073709551616,"inf":1e400}}}}"#,
        root.to_str().unwrap()
    );
    let mcp_out = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &mcp_payload,
        Some(home.to_str().unwrap()),
    );
    assert!(mcp_out.contains("deny"), "expected deny, got {mcp_out}");
    let cap_raw = fs::read_to_string(&cap_file).unwrap();
    assert!(
        cap_raw.contains(
            r#""tool_input":{"10":2,"b":1,"x":1,"safe":9007199254740991,"big":9007199254740992,"#
        ),
        "unexpected normalized tool_input: {cap_raw}"
    );
    assert!(
        cap_raw.contains(r#""inf":null}"#),
        "expected inf -> null in tool_input: {cap_raw}"
    );
    assert!(
        !cap_raw.contains("18446744073709551615"),
        "2^64 must never corrupt to u64::MAX (2^64 - 1): {cap_raw}"
    );
    let cap_val: Value = parse_json_unbounded(&cap_raw).unwrap();
    assert_eq!(
        cap_val["tool_input"]["u64over"].as_f64(),
        Some(18446744073709551616.0)
    );

    // 4. expand_home preserves trailing slashes on ~/sub/ and ~//.
    let arg_file = root.join("args.txt");
    write_rule(
        &hooks_dir,
        "args",
        &json!({
            "events": ["PreTool"],
            "toolClasses": ["shell"],
            "command": ["sh", "-c", format!("printf '%s|%s' \"$1\" \"$2\" > '{}'", arg_file.display()), "_", "~/sub/", "~//"]
        }),
    );
    let sh_payload = json!({
        "cwd": root.to_str().unwrap(),
        "tool_name": "Bash",
        "tool_input": {"command": "ls"}
    });
    let _ = run_hooks(
        Agent::Claude,
        "PreToolUse",
        &sh_payload.to_string(),
        Some(home.to_str().unwrap()),
    );
    assert_eq!(
        fs::read_to_string(&arg_file).unwrap(),
        format!(
            "{}/sub/|{}/",
            home.to_str().unwrap(),
            home.to_str().unwrap()
        )
    );

    // 5. Non-UTF-8 env var and non-UTF-8 argv never panic.
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    let out = output_with_stdin(
        Command::new(bin)
            .arg("--home")
            .arg(&home)
            .arg("run")
            .arg("agy")
            .arg(OsStr::from_bytes(b"Pre\xffTool"))
            .env(
                OsStr::from_bytes(b"NON_UTF8_VAR"),
                OsStr::from_bytes(b"bad\xffval"),
            ),
        b"{}",
    );
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(out.stdout, b"{}");

    // 6. Deleted runner cwd with omitted raw.cwd fails open instead of fabricating "/".
    let dead_cwd = root.join("dead-cwd");
    fs::create_dir_all(&dead_cwd).unwrap();
    let child = Command::new("python3")
        .args([
            "-c",
            "import os,subprocess,sys; os.chdir(sys.argv[1]); os.rmdir(sys.argv[1]); p=subprocess.run(sys.argv[2:], input=b'{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"ls\"}}', capture_output=True); sys.stdout.buffer.write(p.stdout); sys.exit(p.returncode)",
            dead_cwd.to_str().unwrap(),
            bin,
            "--home",
            home.to_str().unwrap(),
            "run",
            "claude",
            "PreToolUse",
        ])
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(0));
    assert_eq!(child.stdout, b"");

    let _ = fs::remove_dir_all(&root);
}
