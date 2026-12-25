#![allow(dead_code)]

use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::t3::t3_folder_name;
use agentkit_hooks_runner::inbox::{
    inbox_folder_for, list_folder, resolve_inbox_target, session_folder_name, unread_names,
    InboxClaim, InboxFacts, InboxItem, InboxTargetInput,
};
use agentkit_hooks_runner::shapes::{random_hex, runner_paths, Agent};
use agentkit_hooks_runner::transcript::InboxSlot;
use agentkit_hooks_runner::wake::WakeState;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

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

pub fn make_stub_t3(root: &Path, script_body: &str) -> (PathBuf, PathBuf) {
    let bin_dir = root.join(format!("bin-{}", random_hex(4)));
    fs::create_dir_all(&bin_dir).unwrap();
    let log_file = bin_dir.join("invocations.jsonl");
    let t3_path = bin_dir.join("t3");
    let script = format!(
        "#!/usr/bin/env python3\nimport json, sys\nstdin = sys.stdin.read()\nwith open({log:?}, 'a') as f:\n    f.write(json.dumps({{'argv': sys.argv[1:], 'stdin': stdin}}) + '\\n')\n{script_body}\n",
        log = log_file.to_str().unwrap(),
    );
    fs::write(&t3_path, script).unwrap();
    fs::set_permissions(&t3_path, fs::Permissions::from_mode(0o755)).unwrap();
    (bin_dir, log_file)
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
