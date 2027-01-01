mod common;

use agentkit_hooks_runner::shapes::{encode_t3_inbox_target, Agent};
use common::{output_with_stdin, run_hooks, write_rule, Sandbox as BaseSandbox};
use serde_json::{json, Value};
use std::fs;
use std::ops::Deref;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Sandbox {
    base: BaseSandbox,
    work: PathBuf,
}

impl Deref for Sandbox {
    type Target = BaseSandbox;

    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

impl Sandbox {
    fn new() -> Self {
        let base = BaseSandbox::new("t3-command-check");
        let work = base.root.join("project/subdir");
        fs::create_dir_all(&work).unwrap();
        Self { base, work }
    }

    fn request(&self) -> Value {
        json!({
            "v": 1, "tool": "t3_background_job_start", "environmentId": "env-1",
            "sessionId": "session-1", "runId": null, "providerInstanceId": "instance",
            "provider": "antigravity", "runtimeMode": "full-access",
            "interactionMode": "default", "subagent": false, "threadId": "thread-1",
            "command": "echo '中文'\ntouch forbidden", "cwd": self.work,
        })
    }

    fn user_rule(&self, name: &str, rule: Value) {
        write_rule(&self.home.join(".agentkit/hooks"), name, &rule);
    }

    fn invoke(&self, req: &Value) -> Output {
        output_with_stdin(
            Command::new(env!("CARGO_BIN_EXE_agentkit-t3-command-check"))
                .current_dir(&self.work)
                .env("HOME", &self.home)
                .env("T3CODE_THREAD_ID", "unrelated")
                .env_remove("XDG_CONFIG_HOME")
                .env("T3CODE_BASE_DIR", &self.root)
                .env_remove("AGENTKIT_AUTOMATED"),
            format!("{req}\n").as_bytes(),
        )
    }

    fn decision(&self, req: &Value) -> Value {
        let out = self.invoke(req);
        assert!(out.status.success());
        assert!(out.stdout.len() <= 64 * 1024);
        serde_json::from_slice(&out.stdout).unwrap()
    }
}

fn shell(script: &str) -> Value {
    json!({"events":["PreTool"],"toolClasses":["shell"],"command":["/bin/sh","-c",script]})
}

#[test]
fn t3_supplies_the_shell_event_and_does_not_execute_the_command() {
    let sb = Sandbox::new();
    sb.user_rule("capture", shell("cat > event.json"));
    for (provider, agent) in [
        (json!("claudeAgent"), "claude"),
        (json!("antigravity"), "agy"),
        (json!("codex"), "codex"),
        (json!("pi"), "codex"),
        (json!("other"), "codex"),
        (Value::Null, "codex"),
    ] {
        let mut req = sb.request();
        req["provider"] = provider;
        for (tool, delegated, launch) in [
            ("bash", false, "t3-thread"),
            ("t3_background_job_start", true, "t3-delegate"),
        ] {
            req["tool"] = json!(tool);
            req["subagent"] = json!(delegated);
            assert_eq!(sb.decision(&req), json!({"decision":"allow"}));
            let event: Value =
                serde_json::from_slice(&fs::read(sb.work.join("event.json")).unwrap()).unwrap();
            assert_eq!(
                event,
                json!({
                    "event":"PreTool","tool_class":"shell","command":req["command"],
                    "persists_cwd":false,
                    "cwd":sb.work,"agent":agent,"session_id":"session-1","t3_thread_id":"thread-1",
                    "launch":launch,"automated":false
                })
            );
            assert!(!sb.work.join("forbidden").exists());
        }
    }
}

#[test]
fn rules_for_people_skip_the_fast_voice_agent() {
    let sb = Sandbox::new();
    let mut guard = shell("cat >/dev/null; echo blocked >&2; exit 2");
    guard["automated"] = json!(false);
    sb.user_rule("guard", guard);
    sb.user_rule("allow", shell("cat >/dev/null"));
    let mut req = sb.request();
    assert_eq!(sb.decision(&req)["decision"], "deny");
    req["threadId"] = json!("voice-fast:thread-1");
    assert_eq!(sb.decision(&req)["decision"], "allow");
}

#[test]
fn the_memory_guard_inside_the_program_applies_to_t3() {
    let sb = Sandbox::new();
    let config = sb.home.join(".config/agentkit-memory");
    let pool = sb.root.join("pool");
    fs::create_dir_all(&config).unwrap();
    fs::create_dir_all(&pool).unwrap();
    fs::write(
        config.join("host.toml"),
        format!("[paths]\nsynced = {}\n", json!(pool)),
    )
    .unwrap();
    let guard = json!({"events": ["PreTool"], "command": ["agentkit-memory-write-guard"]});
    sb.user_rule("guard", guard);

    let mut req = sb.request();
    assert_eq!(sb.decision(&req), json!({"decision":"allow"}));
    req["command"] = json!(format!("rm {}/item.md", pool.display()));
    assert_eq!(sb.decision(&req)["decision"], "deny");
}

#[test]
fn native_rule_selection_and_block_reasons_apply_to_t3() {
    let sb = Sandbox::new();
    let mut guard = shell("cat >/dev/null; echo user >&2; exit 2");
    guard["agents"] = json!(["codex"]);
    sb.user_rule("guard", guard);
    write_rule(
        &sb.root.join("project/.agentkit/hooks"),
        "project",
        &shell(r#"cat >/dev/null; echo '{"decision":"block","reason":"project"}'"#),
    );
    let mut req = sb.request();
    assert_eq!(
        sb.decision(&req),
        json!({"decision":"deny","reason":"project"})
    );
    req["provider"] = Value::Null;
    assert_eq!(
        sb.decision(&req),
        json!({"decision":"deny","reason":"user\n\nproject"})
    );
    let long = "中".repeat(25000);
    sb.user_rule(
        "guard",
        shell(&format!("cat >/dev/null; printf '%s' '{long}' >&2; exit 2")),
    );
    assert_eq!(
        sb.decision(&req),
        json!({"decision":"deny","reason":"中".repeat(500)})
    );
}

#[test]
fn a_missing_policy_or_failed_check_never_becomes_an_allow() {
    let sb = Sandbox::new();
    let req = sb.request();
    let refuses = |input: &Value| {
        let out = sb.invoke(input);
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
    };
    refuses(&req);
    sb.user_rule("allow", shell("cat >/dev/null"));
    assert_eq!(sb.decision(&req), json!({"decision":"allow"}));
    refuses(&json!([
        1,
        "bash",
        "env",
        "thread",
        "session",
        null,
        "instance",
        null,
        "full-access",
        "default",
        false,
        "pwd",
        sb.work
    ]));
    for (key, value) in [
        ("v", json!(2)),
        ("provider", json!(3)),
        ("cwd", json!("/")),
        ("tool", json!("edit")),
        ("command", Value::Null),
    ] {
        let mut bad = req.clone();
        bad[key] = value;
        refuses(&bad);
    }
    for fault in [
        json!({}),
        json!({"events":["PreTool"], "command":["/missing/program"]}),
        shell("exit 1"),
        shell("echo invalid"),
        shell("exit 2"),
        json!({"events":["PreTool"],"command":["/bin/sleep","5"],"timeoutSeconds":0.05}),
    ] {
        sb.user_rule("fault", fault);
        refuses(&req);
    }
    sb.user_rule("fault", shell("exit 0"));
    let mut large = req.clone();
    large["command"] = json!("x".repeat(1024 * 1024));
    assert_eq!(sb.decision(&large), json!({"decision":"allow"}));
    sb.user_rule("fault", shell("cat >/dev/null"));
    write_rule(
        &sb.root.join("project/.agentkit/hooks"),
        "broken",
        &json!({}),
    );
    refuses(&req);
}

#[test]
fn a_project_shell_rule_suffices_through_a_symlink_but_unrelated_rules_do_not() {
    let sb = Sandbox::new();
    let alias = sb.root.join("alias");
    std::os::unix::fs::symlink(&sb.work, &alias).unwrap();
    let mut req = sb.request();
    req["cwd"] = json!(alias);
    sb.user_rule(
        "other",
        json!({"events":["SessionStart"],"command":["/bin/true"]}),
    );
    assert!(!sb.invoke(&req).status.success());
    fs::remove_file(sb.home.join(".agentkit/hooks/other.json")).unwrap();
    write_rule(
        &sb.root.join("project/.agentkit/hooks"),
        "project",
        &shell("cat > event.json; echo project >&2; exit 2"),
    );
    assert_eq!(
        sb.decision(&req),
        json!({"decision":"deny","reason":"project"})
    );
    let event: Value =
        serde_json::from_slice(&fs::read(sb.work.join("event.json")).unwrap()).unwrap();
    assert_eq!(event["cwd"], json!(sb.work));
}

#[test]
fn inbox_target_uses_the_verified_thread_and_omits_fresh_scheduled_runs() {
    let sb = Sandbox::new();
    sb.user_rule("capture", shell("cat > event.json"));
    let capture = |delegated, scheduled_fresh: Option<bool>| {
        let mut req = sb.request();
        req["subagent"] = json!(delegated);
        if let Some(fresh) = scheduled_fresh {
            req["scheduledFresh"] = json!(fresh);
        }
        assert_eq!(sb.decision(&req), json!({"decision":"allow"}));
        serde_json::from_slice::<Value>(&fs::read(sb.work.join("event.json")).unwrap()).unwrap()
    };
    let target = encode_t3_inbox_target(sb.root.to_str().unwrap(), "thread-1").unwrap();
    for delegated in [false, true] {
        let normal = capture(delegated, Some(false));
        assert_eq!(normal["inbox_target"], target);
        assert!(normal.get("scheduled_fresh").is_none());
        let unknown = capture(delegated, None);
        assert!(unknown.get("inbox_target").is_none());
        assert!(unknown.get("scheduled_fresh").is_none());
        let fresh = capture(delegated, Some(true));
        assert!(fresh.get("inbox_target").is_none());
        assert_eq!(fresh["scheduled_fresh"], json!(true));
    }
}

#[test]
fn shell_hook_skips_non_persistent_t3_bash_but_blocks_native_claude_bash() {
    let sb = Sandbox::new();
    let mut rule = shell(
        r#"body=$(cat)
printf '%s' "$body" > event.json
case "$body" in
    *'"persists_cwd":false'*) exit 0 ;;
esac
echo "blocked cd in persistent shell" >&2
exit 2"#,
    );
    rule["agents"] = json!(["claude"]);
    sb.user_rule("no_cd", rule);

    for tool in ["bash", "t3_background_job_start"] {
        let mut req = sb.request();
        req["provider"] = json!("claudeAgent");
        req["tool"] = json!(tool);
        req["command"] = json!("cd /tmp && pwd");
        assert_eq!(sb.decision(&req), json!({"decision":"allow"}));
        let event: Value =
            serde_json::from_slice(&fs::read(sb.work.join("event.json")).unwrap()).unwrap();
        assert_eq!(event["persists_cwd"], json!(false));
    }

    let native_input = json!({
        "session_id": "session-1",
        "cwd": sb.work,
        "tool_name": "Bash",
        "tool_input": { "command": "cd /tmp && pwd" }
    })
    .to_string();
    let stdout = run_hooks(Agent::Claude, "PreToolUse", &native_input, sb.home.to_str());
    let reply: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        reply["hookSpecificOutput"]["permissionDecision"],
        json!("deny")
    );
    let native_event: Value =
        serde_json::from_slice(&fs::read(sb.work.join("event.json")).unwrap()).unwrap();
    assert!(native_event.get("persists_cwd").is_none());
}
