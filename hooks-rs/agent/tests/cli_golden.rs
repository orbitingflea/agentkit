mod common;

use agentkit_hooks_runner::shapes::{encode_t3_inbox_target, random_hex};
use common::{
    expected_usage, DRAIN_USAGE, IF_SCOPE_FILE_USAGE, POST_USAGE, RESUME_USAGE, WAKE_USAGE,
};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

const T3_OK_PY: &str = "tid = sys.argv[sys.argv.index('--') + 1]\nprint(json.dumps({'threadId': tid, 'messageId': 'm-1', 'runId': 'r-42', 'status': 'running', 'delivery': 'started'}), end='')";

struct Sandbox {
    root: PathBuf,
    home: PathBuf,
    home_s: String,
}

impl Sandbox {
    fn new(prefix: &str) -> Self {
        let raw = PathBuf::from(format!("/tmp/{prefix}-{}", random_hex(6)));
        fs::create_dir_all(&raw).unwrap();
        let root = fs::canonicalize(&raw).unwrap_or(raw);
        let home = root.join("home");
        fs::create_dir_all(&home).unwrap();
        let home_s = home.to_str().unwrap().to_string();
        Self { root, home, home_s }
    }

    fn t3_base(&self) -> String {
        let dir = self.root.join("t3-base");
        fs::create_dir_all(&dir).unwrap();
        dir.to_str().unwrap().to_string()
    }

    fn run(&self, args: &[&str]) -> CliOut {
        self.exec(args, None, None)
    }

    fn ok(&self, args: &[&str]) -> CliOut {
        let out = self.run(args);
        assert_eq!(out.code, Some(0), "args={args:?}, stdout={:?}", out.text());
        assert!(out.stderr.is_empty(), "args={args:?}");
        out
    }

    fn run_in(&self, args: &[&str], stdin: &[u8]) -> CliOut {
        self.exec(args, Some(stdin), None)
    }

    fn exec(&self, args: &[&str], stdin: Option<&[u8]>, path: Option<&Path>) -> CliOut {
        let mut full = Vec::with_capacity(args.len() + 2);
        full.extend_from_slice(&["--home", &self.home_s]);
        full.extend_from_slice(args);
        exec_bin(Path::new(BIN), &full, stdin, path)
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct CliOut {
    code: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

impl CliOut {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.stdout).expect("stdout UTF-8")
    }

    fn json(&self) -> Value {
        let s = self.text();
        assert!(s.ends_with('\n'), "expected trailing newline: {s:?}");
        serde_json::from_str(s.trim_end_matches('\n')).expect("valid JSON")
    }

    fn expect_text(&self, code: i32, expected: &str) {
        assert_eq!(self.code, Some(code));
        assert_eq!(self.text(), expected);
        assert!(self.stderr.is_empty());
    }

    fn expect_json(&self, code: i32, expected: Value) {
        assert_eq!(self.code, Some(code));
        assert_eq!(self.json(), expected);
        assert!(self.stderr.is_empty());
    }

    fn expect_usage_err(&self, prefix: &str) {
        self.expect_text(1, &format!("error: {prefix}\n{}", expected_usage()));
    }
}

fn exec_bin(exe: &Path, args: &[&str], stdin: Option<&[u8]>, path: Option<&Path>) -> CliOut {
    let stdio_in = if stdin.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    };
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(stdio_in)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = path {
        let env_path = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{}:{env_path}", dir.display()));
    }
    let mut child = cmd.spawn().expect("spawn runner");
    if let Some(bytes) = stdin {
        let _ = child.stdin.take().unwrap().write_all(bytes);
    }
    let out = child.wait_with_output().expect("wait runner");
    CliOut {
        code: out.status.code(),
        stdout: out.stdout,
        stderr: out.stderr,
    }
}

fn cli(args: &[&str]) -> CliOut {
    exec_bin(Path::new(BIN), args, None, None)
}

fn stub_t3(root: &Path, name: &str, body: &str) -> (PathBuf, PathBuf) {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    let log = dir.join("calls.jsonl");
    let script = format!(
        "#!/usr/bin/env python3\nimport json, sys\ns = sys.stdin.read()\nwith open({:?}, 'a') as f:\n    f.write(json.dumps({{'argv': sys.argv[1:], 'stdin': s}}) + '\\n')\n{body}\n",
        log.to_str().unwrap()
    );
    let bin = dir.join("t3");
    fs::write(&bin, script).unwrap();
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
    (dir, log)
}

fn is_utc_iso(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 24 && [b[4], b[7], b[10], b[13], b[16], b[19], b[23]] == *b"--T::.Z"
}

#[test]
fn help_unknown_command_and_home_argument_rules() {
    let usage = expected_usage();
    for args in [&[][..], &["help"][..], &["--help"][..]] {
        cli(args).expect_text(0, &usage);
    }

    cli(&["bogus"]).expect_usage_err("unknown command bogus");
    for bad in [&["--home"][..], &["--home", "", "help"][..]] {
        cli(bad).expect_usage_err("--home needs a folder");
    }

    let sb = Sandbox::new("agentkit-cli-home");
    let trailing = exec_bin(
        Path::new(BIN),
        &[
            "run",
            "--skip-parent",
            "agy",
            "PreToolUse",
            "--home",
            &sb.home_s,
        ],
        Some(b"{}"),
        None,
    );
    trailing.expect_text(0, r#"{"decision":"allow"}"#);
    cli(&["inbox", "wake-scan", "--home", &sb.home_s])
        .expect_usage_err(&format!("inbox wake-scan takes {WAKE_USAGE}"));
    cli(&["resume", "--home", &sb.home_s, "tok", "hi"])
        .expect_usage_err(&format!("resume takes {RESUME_USAGE}"));
    cli(&["if-scope-file", "--home", &sb.home_s, "sub", "--", "true"])
        .expect_usage_err(&format!("if-scope-file takes {IF_SCOPE_FILE_USAGE}"));

    // argv[0] under <home>/.agentkit/hooks-runner/<bin> derives <home> lexically.
    let runner_dir = sb.home.join(".agentkit/hooks-runner");
    fs::create_dir_all(&runner_dir).unwrap();
    let link = runner_dir.join("agentkit-hooks-runner");
    symlink(BIN, &link).unwrap();
    let posted = exec_bin(
        &link,
        &["inbox", "post", "argv0-s", "via-argv0"],
        None,
        None,
    );
    assert_eq!(posted.code, Some(0));
    let p = posted.text().trim_end_matches('\n');
    assert!(p.starts_with(sb.home.join(".agentkit/state/inbox/").to_str().unwrap()));
    assert_eq!(fs::read_to_string(p).unwrap(), "via-argv0");
}

#[test]
fn run_command_neutral_and_blocking_outputs() {
    let sb = Sandbox::new("agentkit-cli-run");
    let work = sb.root.join("work");
    fs::create_dir_all(&work).unwrap();

    for args in [&["run"][..], &["run", "unknown", "PreToolUse"][..]] {
        sb.run_in(args, b"{}").expect_text(0, "");
    }
    for (agent, ev, stdin, expected) in [
        ("claude", "PreToolUse", &b"{}"[..], ""),
        ("claude", "PreToolUse", b"bad-json", ""),
        ("codex", "PreToolUse", b"{}", ""),
        ("agy", "PreToolUse", b"{}", r#"{"decision":"allow"}"#),
        ("agy", "PostToolUse", b"{}", "{}"),
    ] {
        sb.run_in(&["run", "--skip-parent", agent, ev], stdin)
            .expect_text(0, expected);
    }

    let hooks_dir = sb.home.join(".agentkit/hooks");
    fs::create_dir_all(&hooks_dir).unwrap();
    let rule = json!({
        "events": ["PreTool"],
        "toolClasses": ["shell"],
        "command": ["/bin/sh", "-c", "echo 'golden-deny' >&2; exit 2"]
    });
    fs::write(hooks_dir.join("deny-shell.json"), rule.to_string()).unwrap();

    let payload = json!({
        "session_id": "s-1",
        "cwd": work.to_str().unwrap(),
        "tool_name": "Bash",
        "tool_input": {"command": "echo hi"}
    })
    .to_string();
    let claude = sb.run_in(
        &["run", "--skip-parent", "claude", "PreToolUse"],
        payload.as_bytes(),
    );
    assert_eq!(claude.code, Some(0));
    assert!(claude.stderr.is_empty());
    assert_eq!(
        serde_json::from_str::<Value>(claude.text()).unwrap(),
        json!({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": "golden-deny"
            }
        })
    );
}

#[test]
fn inbox_post_human_json_deadlines_idempotency_and_targets() {
    let sb = Sandbox::new("agentkit-cli-post");
    let post = |extra: &[&str]| {
        let mut a = vec!["inbox", "post"];
        a.extend_from_slice(extra);
        sb.ok(&a)
    };

    let plain = post(&["sess-1", "hello world"]);
    assert!(plain.text().ends_with('\n'));
    let p1 = plain.text().trim_end_matches('\n');
    assert!(p1.starts_with(sb.home.join(".agentkit/state/inbox/").to_str().unwrap()));
    assert_eq!(fs::read_to_string(p1).unwrap(), "hello world");

    let def = post(&["--json", "sess-1", "def-dl"]).json();
    assert_eq!(def.as_object().unwrap().len(), 3);
    assert_eq!(
        fs::read_to_string(def["path"].as_str().unwrap()).unwrap(),
        "def-dl"
    );
    assert!(is_utc_iso(def["deadlineAt"].as_str().unwrap()));
    assert_eq!(def["wakeAt"], Value::Null);

    let dl = |flags: &[&str]| {
        let mut a = vec!["--json"];
        a.extend_from_slice(flags);
        a.extend_from_slice(&["s", "x"]);
        post(&a).json()["deadlineAt"].clone()
    };
    assert_eq!(dl(&["--no-deadline"]), Value::Null);
    assert_eq!(
        dl(&["--deadline-at", "2099-01-02T03:04:05.000Z"]),
        "2099-01-02T03:04:05.000Z"
    );
    assert_eq!(
        dl(&["--deadline-at-ms=4070908800000"]),
        "2099-01-01T00:00:00.000Z"
    );
    assert!(is_utc_iso(
        dl(&["--deadline-seconds", "120"]).as_str().unwrap()
    ));
    assert!(is_utc_iso(
        dl(&["--deadline-after-ms=60000"]).as_str().unwrap()
    ));

    // Leading-dash target/text via `--`, explicit `-` stdin, and implicit stdin.
    assert_eq!(
        sb.run_in(&["inbox", "post", "--", "-dash", "-"], b"in-1\n")
            .code,
        Some(0)
    );
    assert_eq!(
        sb.run_in(&["inbox", "post", "--", "-dash"], b"in-2").code,
        Some(0)
    );
    post(&["--", "-dash", "-txt"]);
    sb.run(&["inbox", "drain", "--", "-dash"])
        .expect_json(0, json!(["in-1\n", "in-2", "-txt"]));

    // --key idempotency returns identical path and stores once.
    assert_eq!(
        post(&["--key", "k1", "idem", "once"]).text(),
        post(&["--key=k1", "idem", "once"]).text()
    );
    sb.run(&["inbox", "drain", "idem"])
        .expect_json(0, json!(["once"]));

    // T3 target via --t3-thread/--t3-base-dir + --wake-after-seconds and --target=<token>.
    let base = sb.t3_base();
    let tok_arg = format!(
        "--target={}",
        encode_t3_inbox_target(&base, "th-1").unwrap()
    );
    let base_arg = format!("--t3-base-dir={base}");
    let tv = post(&[
        "--wake-after-seconds=30",
        "--json",
        "--t3-thread=th-1",
        &base_arg,
        "t3-a",
    ])
    .json();
    assert!(is_utc_iso(tv["deadlineAt"].as_str().unwrap()));
    assert!(is_utc_iso(tv["wakeAt"].as_str().unwrap()));

    post(&[&tok_arg, "t3-b"]);
    sb.run(&["inbox", "drain", "--t3-thread=th-1", &base_arg])
        .expect_json(0, json!(["t3-a", "t3-b"]));
}

#[test]
fn inbox_drain_json_default_and_raw_framed() {
    let sb = Sandbox::new("agentkit-cli-drain");

    for (args, expected) in [
        (&["inbox", "drain", "empty"][..], &b"[]\n"[..]),
        (&["inbox", "drain", "--json", "empty"][..], &b"[]\n"[..]),
        (&["inbox", "drain", "--raw-framed", "empty"][..], &b""[..]),
    ] {
        assert_eq!(sb.ok(args).stdout, expected);
    }

    sb.ok(&["inbox", "post", "sj", "line1\n\"quoted\""]);
    sb.ok(&["inbox", "post", "sj", "café 🚀"]);
    sb.run(&["inbox", "drain", "sj"])
        .expect_text(0, "[\"line1\\n\\\"quoted\\\"\",\"café 🚀\"]\n");
    sb.run(&["inbox", "drain", "sj"]).expect_text(0, "[]\n");

    let (r1, r2) = ("alpha", "βeta\n✨");
    sb.ok(&["inbox", "post", "sr", r1]);
    sb.ok(&["inbox", "post", "sr", r2]);
    let mut expected = Vec::new();
    for msg in [r1, r2] {
        expected.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        expected.extend_from_slice(msg.as_bytes());
    }
    assert_eq!(
        sb.ok(&["inbox", "drain", "--raw-framed", "sr"]).stdout,
        expected
    );
    assert_eq!(sb.ok(&["inbox", "drain", "--raw-framed", "sr"]).stdout, b"");
}

#[test]
fn inbox_usage_and_runtime_errors() {
    let sb = Sandbox::new("agentkit-cli-err");
    let check = |prefix: &str, cases: &[&[&str]]| {
        for args in cases {
            sb.run(args).expect_usage_err(prefix);
        }
    };
    check(
        &format!("inbox takes {POST_USAGE} | {WAKE_USAGE}"),
        &[
            &["inbox"],
            &["inbox", "bogus"],
            &["inbox", "post", "--bogus", "s", "hi"],
            &[
                "inbox",
                "post",
                "--no-deadline",
                "--deadline-at-ms=1",
                "s",
                "hi",
            ],
        ],
    );
    check(
        &format!("inbox takes {POST_USAGE}"),
        &[&["inbox", "post"], &["inbox", "post", "s", "hi", "extra"]],
    );
    check(
        &format!("inbox takes {DRAIN_USAGE}"),
        &[
            &["inbox", "drain"],
            &["inbox", "drain", "s", "extra"],
            &["inbox", "drain", "--json", "--raw-framed", "s"],
        ],
    );
    check(
        &format!("inbox wake-scan takes {WAKE_USAGE}"),
        &[&["inbox", "wake-scan", "--bogus"]],
    );

    for args in [
        &["inbox", "post", "s", ""][..],
        &["inbox", "drain", "--target", "bad"][..],
    ] {
        let out = sb.run(args);
        let s = out.text();
        assert_eq!(out.code, Some(1));
        assert!(s.starts_with("error: ") && s.ends_with('\n') && !s.contains("Usage:"));
    }
}

#[test]
fn inbox_wake_scan_human_and_json_golden() {
    let report = |s: usize, d: usize, r: usize, m: bool| {
        json!({
            "scanned": s, "wakesDispatched": d, "resumed": r, "skipped": 0,
            "failed": 0, "cleaned": 0, "skippedOverlap": false, "maintenanceRan": m
        })
    };

    let empty = Sandbox::new("agentkit-cli-wake-empty");
    empty.run(&["inbox", "wake-scan"]).expect_text(
        0,
        "scanned=0 dispatched=0 resumed=0 skipped=0 failed=0 cleaned=0\n",
    );
    empty
        .run(&["inbox", "wake-scan", "--json"])
        .expect_json(0, report(0, 0, 0, false));

    let base = empty.t3_base();
    let base_arg = format!("--t3-base-dir={base}");
    let (stub, _) = stub_t3(&empty.root, "t3-wake", T3_OK_PY);
    let scan_one = |prefix: &str, tid: &str, scan_args: &[&str]| {
        let h = Sandbox::new(prefix);
        let t_arg = format!("--t3-thread={tid}");
        h.ok(&[
            "inbox",
            "post",
            "--wake-after-seconds=0",
            &t_arg,
            &base_arg,
            "w",
        ]);
        h.exec(scan_args, None, Some(&stub))
    };
    scan_one("agentkit-cli-wake-h", "th-h", &["inbox", "wake-scan"]).expect_text(
        0,
        "scanned=1 dispatched=1 resumed=1 skipped=0 failed=0 cleaned=0\n",
    );
    scan_one(
        "agentkit-cli-wake-j",
        "th-j",
        &["inbox", "wake-scan", "--json"],
    )
    .expect_json(0, report(1, 1, 1, true));
}

#[test]
fn resume_all_variants_human_and_json_and_errors() {
    let sb = Sandbox::new("agentkit-cli-resume");
    let base = sb.t3_base();
    let base_arg = format!("--t3-base-dir={base}");
    let run_r = |args: &[&str], stdin: Option<&[u8]>, bin: Option<&Path>| {
        exec_bin(Path::new(BIN), args, stdin, bin)
    };
    let t3_ref = |tid: &str| json!({"thread_id": tid, "base_dir": base});

    // 1. Resumed (human + JSON + flags/opaque --target/stdin forwarding to `t3`).
    let (ok_bin, ok_log) = stub_t3(&sb.root, "t3-ok", T3_OK_PY);
    let tok = encode_t3_inbox_target(&base, "th-ok").unwrap();
    run_r(
        &["resume", "--t3-thread=th-ok", &base_arg, "hi"],
        None,
        Some(&ok_bin),
    )
    .expect_text(0, "resumed (t3)\n");
    run_r(
        &["resume", "--idle-only", "--silent", "--timeout-seconds=5", "--json", "--target", &tok],
        Some(b"from-stdin"),
        Some(&ok_bin),
    )
    .expect_json(
        0,
        json!({"status": "resumed", "route": "t3", "t3": t3_ref("th-ok"), "delivery": "started", "run_id": "r-42"}),
    );
    let log_text = fs::read_to_string(&ok_log).unwrap();
    let call: Value = serde_json::from_str(log_text.lines().nth(1).unwrap()).unwrap();
    assert_eq!(
        call,
        json!({"argv": ["thread", "send", "--base-dir", base, "--idle-only", "--silent", "--json", "--", "th-ok", "-"], "stdin": "from-stdin"})
    );

    // 2. Skipped, Failed (non-terminal), and Failed (terminal) in human and JSON modes.
    let check_t3 = |name: &str, py: &str, tid: &str, code: i32, human: &str, j: Value| {
        let (bin, _) = stub_t3(&sb.root, name, py);
        let t_arg = format!("--t3-thread={tid}");
        run_r(&["resume", &t_arg, &base_arg, "ping"], None, Some(&bin)).expect_text(code, human);
        run_r(
            &["resume", "--json", &t_arg, &base_arg, "-"],
            Some(b"ping"),
            Some(&bin),
        )
        .expect_json(code, j);
    };
    check_t3(
        "t3-skip",
        "print(json.dumps({'threadId': 'th-skip', 'delivery': 'skipped', 'reason': 'live_run'}), end='')",
        "th-skip",
        0,
        "skipped: live_run\n",
        json!({"status": "skipped", "route": "t3", "t3": t3_ref("th-skip"), "reason": "live_run"}),
    );
    check_t3(
        "t3-fail",
        "sys.stderr.write('boom\\n')\nsys.exit(2)",
        "th-fail",
        1,
        "error: t3 exited 2: boom\n",
        json!({"status": "failed", "route": "t3", "t3": t3_ref("th-fail"), "reason": "t3 exited 2: boom"}),
    );
    check_t3(
        "t3-term",
        "sys.stderr.write('thread_not_found\\n')\nsys.exit(1)",
        "th-gone",
        1,
        "error: t3 exited 1: thread_not_found\n",
        json!({"status": "failed", "route": "t3", "t3": t3_ref("th-gone"), "reason": "t3 exited 1: thread_not_found", "terminal": true}),
    );

    // 3. Refused (human + JSON, exit 1).
    let bad_tok = "invalid opaque inbox target (expected prefix agentkit:t3:v1:)";
    cli(&["resume", "plain-session", "hi"]).expect_text(1, &format!("refused: {bad_tok}\n"));
    cli(&["resume", "--json", "plain-session", "hi"])
        .expect_json(1, json!({"status": "refused", "reason": bad_tok}));
    cli(&["resume", "--json", "--target", &tok, ""]).expect_json(
        1,
        json!({"status": "refused", "reason": "the message is empty"}),
    );

    // 4. Usage errors.
    let resume_err = format!("resume takes {RESUME_USAGE}");
    for args in [
        &["resume"][..],
        &["resume", "--t3-base-dir", &base, "hi"][..],
        &["resume", "--t3-thread", "t", "--target", &tok, "hi"][..],
    ] {
        cli(args).expect_usage_err(&resume_err);
    }
}
