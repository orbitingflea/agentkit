mod common;

use common::{temp_dir, write_rule};
use serde_json::json;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

const RUNNER: &str = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

fn call(home: &Path, program: &str, args: &[&str], stdin: &[u8]) -> Output {
    let mut child = Command::new(program)
        .args(args)
        .env("HOME", home)
        .env("PATH", "/nonexistent")
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("AGENTKIT_AUTOMATED")
        .env_remove("AGENTKIT_ASSETS_DIR")
        .current_dir(home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _ = child.stdin.take().unwrap().write_all(stdin);
    child.wait_with_output().unwrap()
}

fn answer_to_a_pool_write(home: &Path, nesting: usize) -> String {
    let event = format!(
        r#"{{"session_id":"s1","cwd":{cwd},"tool_name":"Write","tool_input":{{"file_path":{file},"content":"x","extra":{open}{close}}}}}"#,
        cwd = json!(home),
        file = json!(home.join("pool/v3/items/new.md")),
        open = "[".repeat(nesting),
        close = "]".repeat(nesting),
    );
    let home_text = home.to_str().unwrap();
    let args = ["--home", home_text, "run", "claude", "PreToolUse"];
    let out = call(home, RUNNER, &args, event.as_bytes());
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn the_runner_alone_guards_memory_pools() {
    let home = temp_dir("agentkit-built-in-guard");
    let config = home.join(".config/agentkit-memory");
    fs::create_dir_all(&config).unwrap();
    fs::create_dir_all(home.join("pool/v3/items")).unwrap();
    let host_toml = format!("[paths]\nsynced = {}\n", json!(home.join("pool")));
    fs::write(config.join("host.toml"), host_toml).unwrap();
    write_rule(
        &home.join(".agentkit/hooks"),
        "guard",
        &json!({"events": ["PreTool"], "command": ["agentkit-memory-write-guard"]}),
    );

    for nesting in [1, 1_000] {
        let answer = answer_to_a_pool_write(&home, nesting);
        assert!(
            answer.contains(r#""permissionDecision":"deny""#),
            "nesting {nesting}: {answer}"
        );
    }
    assert!(!home.join(".agentkit/state/errors.jsonl").exists());

    fs::remove_dir_all(home).unwrap();
}

#[test]
fn built_in_programs_report_an_event_that_is_not_text() {
    let home = temp_dir("agentkit-built-in-unreadable");
    for program in ["agentkit-helper-hook", "agentkit-memory-write-guard"] {
        let out = call(&home, RUNNER, &[program], b"\xff");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(1), "{program}");
        assert!(
            stderr.starts_with("could not read the event: "),
            "{program}: {stderr}"
        );
    }
    fs::remove_dir_all(home).unwrap();
}
