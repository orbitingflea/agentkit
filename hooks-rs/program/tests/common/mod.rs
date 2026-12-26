#![allow(dead_code)]

use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::t3::t3_folder_name;
use agentkit_hooks_runner::inbox::{
    inbox_folder_for, list_folder, post_inbox, resolve_inbox_target, session_folder_name,
    unread_names, InboxClaim, InboxFacts, InboxItem, InboxTargetInput, PostInboxOptions,
};
use agentkit_hooks_runner::runner::run_hooks_transaction;
use agentkit_hooks_runner::shapes::{random_hex, runner_paths, Agent};
use agentkit_hooks_runner::transcript::InboxSlot;
use agentkit_hooks_runner::wake::WakeState;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

pub const BIN: &str = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

pub const POST_USAGE: &str = "post [--deadline-seconds <n> | --deadline-at <iso> | --no-deadline] [--wake-after-seconds <n>] [--key <idempotency-key>] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>) [text|-]";
pub const WAKE_USAGE: &str = "wake-scan [--json]";
pub const RESUME_USAGE: &str = "resume [--idle-only] [--silent] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <inbox-target>) [text|-]";
pub const INSPECT_USAGE: &str = "inspect --json [--user] [--project-of <dir>]...";
pub const IF_SCOPE_FILE_USAGE: &str = "if-scope-file <rel-dir> -- <cmd>...";

pub fn expected_usage() -> String {
    format!(
        concat!(
            "Usage: agentkit-hooks-runner [--home <dir>] <command>\n",
            "  run <claude|codex|agy> <native event>   answer one hook call (the agents start this)\n",
            "  {resume}\n",
            "{p}resume a T3-managed thread (stdin without text)\n",
            "  inbox {post}\n",
            "{p}post a message to a session or T3 inbox (stdin without text)\n",
            "  inbox {wake}\n",
            "{p}scan T3 inboxes for due wakes and expired messages\n",
            "  {inspect}\n",
            "{p}inspect host config, hook rules, and recent failures as JSON\n",
            "  {if_scope_file}\n",
            "{p}run <cmd>... with stdin if <state-dir>/<rel-dir>/<scope-id> is a file\n",
        ),
        p = " ".repeat(42),
        resume = RESUME_USAGE,
        post = POST_USAGE,
        wake = WAKE_USAGE,
        inspect = INSPECT_USAGE,
        if_scope_file = IF_SCOPE_FILE_USAGE,
    )
}

pub const SESSION: &str = "3fc6e177-c836-45d4-9359-98a3275c3207";

pub fn temp_dir(prefix: &str) -> PathBuf {
    let dir = PathBuf::from(format!("/tmp/{prefix}-{}", random_hex(6)));
    fs::create_dir_all(&dir).expect("create temp dir");
    fs::canonicalize(&dir).unwrap_or(dir)
}

pub fn run_hooks(
    agent: Agent,
    native_event: &str,
    stdin_text: &str,
    home_folder: Option<&str>,
) -> String {
    let mut run = run_hooks_transaction(agent, native_event, stdin_text, home_folder);
    run.settle(true);
    run.stdout
}

pub fn recorded_payloads() -> Value {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../src/agentkit/_sync/hooks")
        .join("fixtures")
        .join("recorded");
    let load = |agent: &str| {
        let text = fs::read_to_string(dir.join(format!("{agent}.json")))
            .unwrap_or_else(|err| panic!("read recorded/{agent}.json: {err}"));
        parse_json_unbounded(&text)
            .unwrap_or_else(|err| panic!("parse recorded/{agent}.json: {err}"))
    };
    json!({
        "claude": load("claude"),
        "codex": load("codex"),
        "agy": load("agy"),
    })
}

pub fn write_rule(hooks_dir: &Path, name: &str, rule: &Value) {
    fs::create_dir_all(hooks_dir).unwrap();
    fs::write(
        hooks_dir.join(format!("{name}.json")),
        serde_json::to_string(rule).unwrap(),
    )
    .unwrap();
}

pub fn inbox_root(home: &Path) -> PathBuf {
    home.join(".agentkit").join("state").join("inbox")
}

pub fn session_dir(home: &Path, sid: &str) -> PathBuf {
    inbox_root(home).join(session_folder_name(sid).unwrap())
}

pub fn t3_dir(home: &Path, base_dir: &str, thread_id: &str) -> PathBuf {
    inbox_root(home).join(t3_folder_name(base_dir, thread_id))
}

pub fn read_wake(dir: &Path) -> Option<WakeState> {
    let file = dir.join("wake.json");
    let raw = fs::read_to_string(file).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Writes an executable that logs its arguments and stdin, then runs `body`.
pub fn make_stub(dir: &Path, name: &str, body: &str) -> (PathBuf, PathBuf) {
    let bin = dir.join(name);
    let log = dir.join(format!("{name}.log"));
    let script = format!(
        "#!/usr/bin/env python3\nimport json, sys\nstdin = sys.stdin.read()\nwith open({log:?}, 'a') as f:\n    f.write(json.dumps({{'argv': sys.argv[1:], 'stdin': stdin}}) + '\\n')\n{body}\n",
        log = log.to_str().unwrap(),
    );
    fs::write(&bin, script).unwrap();
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
    (bin, log)
}

pub fn make_stub_t3(root: &Path, script_body: &str) -> (PathBuf, PathBuf) {
    let bin_dir = root.join(format!("bin-{}", random_hex(4)));
    fs::create_dir_all(&bin_dir).unwrap();
    let (_, log) = make_stub(&bin_dir, "t3", script_body);
    (bin_dir, log)
}

pub fn output_with_stdin(cmd: &mut Command, stdin: &[u8]) -> Output {
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(stdin).unwrap();
    child.wait_with_output().unwrap()
}

pub fn post_t3(home: &str, base_dir: &str, thread_id: &str, text: &str, wake_after: f64) -> String {
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: thread_id.to_string(),
            base_dir: Some(base_dir.to_string()),
        },
        text,
        Some(home),
        &PostInboxOptions {
            wake_after_seconds: Some(wake_after),
            ..Default::default()
        },
    )
    .unwrap()
}

pub struct Sandbox {
    pub root: PathBuf,
    pub home: PathBuf,
    pub home_s: String,
}

impl Sandbox {
    pub fn new(prefix: &str) -> Self {
        let root = temp_dir(prefix);
        let home = root.join("home");
        fs::create_dir_all(&home).unwrap();
        let home_s = home.to_str().unwrap().to_string();
        Self { root, home, home_s }
    }

    pub fn t3_base(&self) -> String {
        let dir = self.root.join("t3-base");
        fs::create_dir_all(&dir).unwrap();
        dir.to_str().unwrap().to_string()
    }

    pub fn write(&self, rel: &Path, content: &str) -> PathBuf {
        let path = self.home.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, content).unwrap();
        path
    }

    pub fn run(&self, args: &[&str]) -> CliOut {
        self.exec(args, None, None)
    }

    pub fn ok(&self, args: &[&str]) -> CliOut {
        let out = self.run(args);
        assert_eq!(out.code, Some(0), "args={args:?}, stdout={:?}", out.text());
        assert!(out.stderr.is_empty(), "args={args:?}");
        out
    }

    pub fn run_in(&self, args: &[&str], stdin: &[u8]) -> CliOut {
        self.exec(args, Some(stdin), None)
    }

    pub fn exec(&self, args: &[&str], stdin: Option<&[u8]>, path: Option<&Path>) -> CliOut {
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

pub struct CliOut {
    pub code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl CliOut {
    pub fn text(&self) -> &str {
        std::str::from_utf8(&self.stdout).expect("stdout UTF-8")
    }

    pub fn json(&self) -> Value {
        let s = self.text();
        assert!(s.ends_with('\n'), "expected trailing newline: {s:?}");
        serde_json::from_str(s.trim_end_matches('\n')).expect("valid JSON")
    }

    pub fn expect_text(&self, code: i32, expected: &str) {
        assert_eq!(self.code, Some(code));
        assert_eq!(self.text(), expected);
        assert!(self.stderr.is_empty());
    }

    pub fn expect_json(&self, code: i32, expected: Value) {
        assert_eq!(self.code, Some(code));
        assert_eq!(self.json(), expected);
        assert!(self.stderr.is_empty());
    }

    pub fn expect_usage_err(&self, prefix: &str) {
        self.expect_text(1, &format!("error: {prefix}\n{}", expected_usage()));
    }
}

pub fn exec_bin(exe: &Path, args: &[&str], stdin: Option<&[u8]>, path: Option<&Path>) -> CliOut {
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

pub fn mode_bits(path: &Path) -> u32 {
    fs::metadata(path).unwrap().mode() & 0o777
}

pub fn entries(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    out.sort();
    out
}

pub fn strip_batch(text: &str) -> &str {
    assert!(text.starts_with("[inbox:"), "missing batch tag: {text}");
    let nl = text.find('\n').unwrap();
    &text[nl + 1..]
}

pub fn posted_ms(path: &str) -> i64 {
    let base = Path::new(path).file_name().unwrap().to_str().unwrap();
    base[..15].parse::<i64>().unwrap()
}

pub fn default_facts() -> InboxFacts {
    InboxFacts {
        agent: Agent::Claude,
        session_start: false,
        starts_turn: false,
        turn_key: None,
        transcript_path: None,
    }
}

pub fn claim_for(slot: InboxSlot, budget: isize) -> InboxClaim<'static> {
    InboxClaim {
        slot,
        inline_budget_chars: budget,
        render: Box::new(|items: &[InboxItem], batch_id: &str| {
            let parts: Vec<String> = items
                .iter()
                .map(|i| match i {
                    InboxItem::Inline { text } => text.clone(),
                    InboxItem::File { path, bytes } => format!("file {path} {bytes}"),
                })
                .collect();
            Some(format!("[inbox:{batch_id}]\n{}", parts.join("|")))
        }),
    }
}

pub fn append_jsonl(path: &Path, val: &Value) {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    writeln!(f, "{val}").unwrap();
}

pub fn age_flight(dir: &Path, delta_ms: i64) {
    let file = dir.join("flight.json");
    let mut val: Value = serde_json::from_str(&fs::read_to_string(&file).unwrap()).unwrap();
    let cur = val["claimedAtMs"].as_i64().unwrap();
    val["claimedAtMs"] = json!(cur - delta_ms);
    fs::write(&file, val.to_string()).unwrap();
}

pub fn take_unread(target: &InboxTargetInput, home: &str) -> Vec<String> {
    let resolved = resolve_inbox_target(target).unwrap();
    let dir = PathBuf::from(inbox_folder_for(
        &runner_paths(Some(home)),
        resolved.folder_name(),
    ));
    let files = list_folder(dir.to_str().unwrap()).unwrap();
    let texts = unread_names(&files.unwrap_or_default())
        .iter()
        .map(|name| {
            let file = dir.join(name);
            let text = fs::read_to_string(&file).unwrap();
            fs::remove_file(&file).unwrap();
            text
        })
        .collect();
    let _ = fs::remove_dir(&dir);
    texts
}
