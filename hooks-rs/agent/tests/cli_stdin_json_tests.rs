use agentkit_hooks_runner::shapes::{encode_t3_inbox_target, random_hex};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

fn run_bin(args: &[&str], stdin: &[u8], path: Option<&Path>) -> (Option<i32>, Vec<u8>, Vec<u8>) {
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = path {
        let env_path = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{}:{env_path}", dir.display()));
    }
    let mut child = cmd.spawn().expect("spawn runner");
    let _ = child.stdin.take().unwrap().write_all(stdin);
    let out = child.wait_with_output().expect("wait runner");
    (out.status.code(), out.stdout, out.stderr)
}

#[test]
fn inbox_post_and_drain_stdin_json_happy_and_edge_cases() {
    let root = PathBuf::from(format!("/tmp/agentkit-stdin-json-{}", random_hex(6)));
    fs::create_dir_all(&root).unwrap();
    let root = fs::canonicalize(&root).unwrap_or(root);
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    let home_s = home.to_str().unwrap();
    let t3_base = root.join("t3-base");
    fs::create_dir_all(&t3_base).unwrap();
    let t3_base_s = t3_base.to_str().unwrap();

    // 1. Raw session target with leading dash, NUL in text, no deadline, and idempotencyKey.
    let payload = json!({
        "target": "--dash-sess",
        "text": "hello\0world",
        "options": {
            "deadlineAtMs": null,
            "idempotencyKey": "k-json-1",
            "lockWaitMs": 5000
        }
    })
    .to_string();
    let (code, stdout, stderr) = run_bin(
        &["--home", home_s, "inbox", "post", "--stdin-json"],
        payload.as_bytes(),
        None,
    );
    assert_eq!(code, Some(0), "stdout={}", String::from_utf8_lossy(&stdout));
    assert!(stderr.is_empty());
    let path1 = String::from_utf8(stdout).unwrap();
    let path1 = path1.trim_end_matches('\n');
    assert!(path1.ends_with("-none-none.msg"), "got: {path1}");

    // Repeat with same idempotencyKey returns identical path.
    let (code, stdout, _) = run_bin(
        &["--home", home_s, "inbox", "post", "--stdin-json"],
        payload.as_bytes(),
        None,
    );
    assert_eq!(code, Some(0));
    assert_eq!(
        String::from_utf8(stdout).unwrap().trim_end_matches('\n'),
        path1
    );

    // Drain via --raw-framed --stdin-json returns exact NUL-preserving text.
    let drain_payload = json!({ "target": "--dash-sess" }).to_string();
    let (code, stdout, stderr) = run_bin(
        &[
            "--home",
            home_s,
            "inbox",
            "drain",
            "--raw-framed",
            "--stdin-json",
        ],
        drain_payload.as_bytes(),
        None,
    );
    assert_eq!(code, Some(0));
    assert!(stderr.is_empty());
    let len = u32::from_le_bytes([stdout[0], stdout[1], stdout[2], stdout[3]]) as usize;
    assert_eq!(&stdout[4..4 + len], b"hello\0world");

    // 2. Padded opaque token (>200 KB) works via --stdin-json without E2BIG.
    let padded_inner = format!(
        "{}{}{}",
        " ".repeat(150_000),
        json!({ "b": t3_base_s, "t": "th-pad" }),
        " ".repeat(50_000)
    );
    let padded_tok = format!(
        "agentkit:t3:v1:{}",
        agentkit_hooks_runner::shapes::base64url_encode(padded_inner.as_bytes())
    );
    let (code, stdout, _) = run_bin(
        &["--home", home_s, "inbox", "post", "--json", "--stdin-json"],
        json!({
            "target": { "inboxTarget": padded_tok },
            "text": "from padded",
            "options": { "wakeAfterSeconds": 30 }
        })
        .to_string()
        .as_bytes(),
        None,
    );
    assert_eq!(code, Some(0));
    let post_json: Value = serde_json::from_slice(&stdout).unwrap();
    assert!(post_json["wakeAt"].is_string());

    let (code, stdout, _) = run_bin(
        &["--home", home_s, "inbox", "drain", "--stdin-json"],
        json!({ "target": { "t3ThreadId": "th-pad", "t3BaseDir": t3_base_s } })
            .to_string()
            .as_bytes(),
        None,
    );
    assert_eq!(code, Some(0));
    assert_eq!(
        serde_json::from_slice::<Value>(&stdout).unwrap(),
        json!(["from padded"])
    );

    // 3. Lone surrogates rejected per-field with exact label; valid U+FFFD allowed; lone surrogate in text normalized.
    for (raw_json, expected_err) in [
        (
            r#"{"target":"\ud800bad","text":"hi"}"#,
            "error: the session id is not well-formed Unicode\n",
        ),
        (
            r#"{"target":{"t3ThreadId":"th\ud800","t3BaseDir":"/tmp"},"text":"hi"}"#,
            "error: the T3 thread id is not well-formed Unicode\n",
        ),
        (
            r#"{"target":{"t3ThreadId":"th-1","t3BaseDir":"/tmp/\udc00"},"text":"hi"}"#,
            "error: the T3 base directory is not well-formed Unicode\n",
        ),
        (
            r#"{"target":"sess-ok","text":"hi","options":{"idempotencyKey":"k\ud800"}}"#,
            "error: the idempotency key is not well-formed Unicode\n",
        ),
        (
            r#"{"target":"sess-ok","text":"hi","options":{"deadlineAtMs":"NaN"}}"#,
            "error: the deadline is not a time\n",
        ),
        (
            r#"{"target":"sess-ok","text":"hi","options":{"deadlineAfterMs":"Infinity"}}"#,
            "error: the deadline is not a time\n",
        ),
    ] {
        let (code, stdout, _) = run_bin(
            &["--home", home_s, "inbox", "post", "--stdin-json"],
            raw_json.as_bytes(),
            None,
        );
        assert_eq!(code, Some(1), "case={raw_json}");
        assert_eq!(
            String::from_utf8_lossy(&stdout),
            expected_err,
            "case={raw_json}"
        );
    }

    // Valid U+FFFD in session id + lone surrogate in message text succeeds and normalizes text to U+FFFD.
    let (code, _, _) = run_bin(
        &["--home", home_s, "inbox", "post", "--stdin-json"],
        r#"{"target":"sess-\ufffd","text":"body-\ud800-end"}"#.as_bytes(),
        None,
    );
    assert_eq!(code, Some(0));
    let (code, stdout, _) = run_bin(
        &["--home", home_s, "inbox", "drain", "--stdin-json"],
        json!({ "target": "sess-\u{FFFD}" }).to_string().as_bytes(),
        None,
    );
    assert_eq!(code, Some(0));
    assert_eq!(
        serde_json::from_slice::<Value>(&stdout).unwrap(),
        json!(["body-\u{FFFD}-end"])
    );

    // 4. Combining --stdin-json with other CLI target/option flags is a usage error;
    // positional `--stdin-json` text after target still works normally.
    for bad_args in [
        &[
            "--home",
            home_s,
            "inbox",
            "post",
            "--stdin-json",
            "--key",
            "k",
        ][..],
        &[
            "--home",
            home_s,
            "inbox",
            "post",
            "--stdin-json",
            "sess",
            "hi",
        ][..],
        &["--home", home_s, "inbox", "post", "--stdin-json", "--"][..],
        &["--home", home_s, "inbox", "drain", "--stdin-json", "sess"][..],
        &[
            "--home",
            home_s,
            "inbox",
            "drain",
            "--json",
            "--raw-framed",
            "--stdin-json",
        ][..],
        &["--home", home_s, "resume", "--stdin-json", "--idle-only"][..],
        &["--home", home_s, "resume", "--stdin-json", "tok", "hi"][..],
    ] {
        let (code, stdout, _) = run_bin(bad_args, b"{}", None);
        assert_eq!(code, Some(1), "args={bad_args:?}");
        assert!(
            String::from_utf8_lossy(&stdout).contains("Usage:"),
            "args={bad_args:?}, got={}",
            String::from_utf8_lossy(&stdout)
        );
    }

    let (code, _, _) = run_bin(
        &[
            "--home",
            home_s,
            "inbox",
            "post",
            "literal-s",
            "--stdin-json",
        ],
        b"",
        None,
    );
    assert_eq!(code, Some(0));
    let (code, stdout, _) = run_bin(
        &["--home", home_s, "inbox", "drain", "literal-s"],
        b"",
        None,
    );
    assert_eq!(code, Some(0));
    assert_eq!(
        serde_json::from_slice::<Value>(&stdout).unwrap(),
        json!(["--stdin-json"])
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resume_stdin_json_refusals_and_success() {
    let root = PathBuf::from(format!("/tmp/agentkit-resume-json-{}", random_hex(6)));
    fs::create_dir_all(&root).unwrap();
    let root = fs::canonicalize(&root).unwrap_or(root);
    let t3_base = root.join("t3-base");
    fs::create_dir_all(&t3_base).unwrap();
    let t3_base_s = t3_base.to_str().unwrap();

    // Stub `t3` binary.
    let bin_dir = root.join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let t3_bin = bin_dir.join("t3");
    fs::write(
        &t3_bin,
        "#!/usr/bin/env python3\nimport json, sys\ntid = sys.argv[sys.argv.index('--') + 1]\nprint(json.dumps({'threadId': tid, 'messageId': 'm1', 'runId': 'r1', 'status': 'running', 'delivery': 'started'}), end='')\n",
    )
    .unwrap();
    fs::set_permissions(&t3_bin, fs::Permissions::from_mode(0o755)).unwrap();

    let tok = encode_t3_inbox_target(t3_base_s, "th-ok").unwrap();
    let (code, stdout, _) = run_bin(
        &["resume", "--json", "--stdin-json"],
        json!({
            "target": { "inboxTarget": tok },
            "text": "wake up",
            "options": { "idleOnly": true, "silent": true, "timeoutSeconds": 10 }
        })
        .to_string()
        .as_bytes(),
        Some(&bin_dir),
    );
    assert_eq!(code, Some(0));
    assert_eq!(
        serde_json::from_slice::<Value>(&stdout).unwrap(),
        json!({
            "status": "resumed",
            "route": "t3",
            "t3": { "thread_id": "th-ok", "base_dir": t3_base_s },
            "delivery": "started",
            "run_id": "r1"
        })
    );

    // Structured JSON refusals for lone surrogate, null text, NaN timeout, and plain session target.
    for (raw, expected_reason) in [
        (
            r#"{"target":{"t3ThreadId":"th-\ud800","t3BaseDir":"/tmp"},"text":"hi"}"#,
            "the T3 thread id is not well-formed Unicode",
        ),
        (
            r#"{"target":{"t3ThreadId":"th-1","t3BaseDir":"/tmp"},"text":null}"#,
            "the message is empty",
        ),
        (
            r#"{"target":{"t3ThreadId":"th-1","t3BaseDir":"/tmp"},"text":"hi","options":{"timeoutSeconds":"NaN"}}"#,
            "timeoutSeconds must be > 0 and <= 3600",
        ),
        (
            r#"{"target":"plain-session","text":"hi"}"#,
            "only T3-managed threads can be resumed",
        ),
    ] {
        let (code, stdout, _) = run_bin(
            &["resume", "--json", "--stdin-json"],
            raw.as_bytes(),
            Some(&bin_dir),
        );
        assert_eq!(code, Some(1), "case={raw}");
        assert_eq!(
            serde_json::from_slice::<Value>(&stdout).unwrap(),
            json!({ "status": "refused", "reason": expected_reason }),
            "case={raw}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}
