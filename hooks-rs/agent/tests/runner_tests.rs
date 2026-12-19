mod common;

use agentkit_hooks_runner::cli::{parse_arguments, runner_home_from_argv0};
use agentkit_hooks_runner::runner::{resolve_program, run_child_with_timeout, run_hooks};
use agentkit_hooks_runner::shapes::{
    error_log_lines, parse_json_unbounded, runner_paths, safe_name, utf16_len, Agent,
};
use common::{recorded_payloads, temp_dir, write_rule};
use serde_json::{json, Value};
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn cli_arguments_and_lexical_argv0_home_derivation() {
    let args: Vec<String> = ["run", "claude", "PreToolUse", "--home", "/tmp/h"]
        .into_iter()
        .map(String::from)
        .collect();
    let inv = parse_arguments(&args, Some("/default".to_string())).unwrap();
    assert_eq!(inv.home.as_deref(), Some("/tmp/h"));
    assert_eq!(inv.words, vec!["run", "claude", "PreToolUse"]);

    // After `inbox` or `resume`, `--home` belongs to the subcommand.
    let inbox_args: Vec<String> = ["inbox", "post", "s1", "--home"]
        .into_iter()
        .map(String::from)
        .collect();
    let inv = parse_arguments(&inbox_args, Some("/default".to_string())).unwrap();
    assert_eq!(inv.home.as_deref(), Some("/default"));
    assert_eq!(inv.words, inbox_args);

    // Lexical argv0 home derivation: bare PATH name never joins cwd.
    assert_eq!(runner_home_from_argv0(Some("agentkit-hooks-runner")), None);
    assert_eq!(
        runner_home_from_argv0(Some(
            "/home/alice/.agentkit/hooks-runner/agentkit-hooks-runner"
        )),
        Some("/home/alice".to_string())
    );
    assert_eq!(
        runner_home_from_argv0(Some("/home/alice/other/agentkit-hooks-runner")),
        None
    );

    // Symlinked home stays lexical (no canonicalize).
    let root = temp_dir("agentkit-argv0");
    let real_home = root.join("real");
    let link_home = root.join("link");
    fs::create_dir_all(real_home.join(".agentkit").join("hooks-runner")).unwrap();
    symlink(&real_home, &link_home).unwrap();
    let argv0 = format!(
        "{}/.agentkit/hooks-runner/agentkit-hooks-runner",
        link_home.display()
    );
    assert_eq!(
        runner_home_from_argv0(Some(&argv0)),
        Some(link_home.to_string_lossy().into_owned())
    );
    let _ = fs::remove_dir_all(&root);
}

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
fn review_regressions_nonutf8_deep_json_js_numbers_astral_and_deleted_cwd() {
    let root = temp_dir("pr2a-regressions");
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

    // 5. Unreadable agy mcpDir logs and falls back cleanly so matching block rules still run (D11).
    if unsafe { libc::geteuid() } != 0 {
        let mcp_dir = home.join(".gemini/antigravity-cli/mcp");
        fs::create_dir_all(mcp_dir.join("my_srv")).unwrap();
        fs::write(mcp_dir.join("my_srv/do_thing.json"), "{}").unwrap();
        fs::set_permissions(&mcp_dir, fs::Permissions::from_mode(0o000)).unwrap();
        let agy_mcp = json!({
            "cwd": root.to_str().unwrap(),
            "toolCall": {"name": "mcp_my_srv_do_thing", "args": {}}
        });
        let agy_out = run_hooks(
            Agent::Agy,
            "PreToolUse",
            &agy_mcp.to_string(),
            Some(home.to_str().unwrap()),
        );
        fs::set_permissions(&mcp_dir, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(agy_out, r#"{"decision":"deny","reason":"ok"}"#);
    }

    // 6. Non-UTF-8 env var and non-UTF-8 argv never panic.
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    let mut child = Command::new(bin)
        .arg("--home")
        .arg(&home)
        .arg("run")
        .arg("agy")
        .arg(OsStr::from_bytes(b"Pre\xffTool"))
        .env(
            OsStr::from_bytes(b"NON_UTF8_VAR"),
            OsStr::from_bytes(b"bad\xffval"),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"{}").unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(out.stdout, b"{}");

    // 7. Deleted runner cwd with omitted raw.cwd fails open instead of fabricating "/".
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
