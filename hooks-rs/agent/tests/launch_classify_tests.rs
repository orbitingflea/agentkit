use agentkit_hooks_runner::launch::{classify_launch, Launch, LaunchFacts};
use agentkit_hooks_runner::shapes::{Agent, AgentLaunch, JsonObject};
use serde_json::Value;
use std::collections::HashMap;

fn vec_s(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[test]
fn classify_launch_matrix() {
    let empty_raw = JsonObject::new();
    let empty_env = HashMap::new();

    // Claude interactive vs headless vs ACP vs T3 vs subagent vs automated.
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Claude,
            raw: &empty_raw,
            session_id: "",
            env: &empty_env,
            agent_argv: Some(vec_s(&["claude", "-p", "hi"])),
            parent_argv: None,
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);

    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Claude,
            raw: &empty_raw,
            session_id: "",
            env: &empty_env,
            agent_argv: Some(vec_s(&["claude", "-n", "-p"])),
            parent_argv: None,
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::InteractiveCli);

    let mut env = HashMap::new();
    env.insert("T3CODE_BASE_DIR".to_string(), "/srv/t3".to_string());
    env.insert("T3CODE_THREAD_ID".to_string(), " thread-1 ".to_string());
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Claude,
            raw: &empty_raw,
            session_id: "",
            env: &env,
            agent_argv: Some(vec_s(&["claude", "--input-format", "stream-json"])),
            parent_argv: None,
            t3_server_verified: true,
            canonical_base_dir: Some("/srv/t3".to_string()),
        },
        |_, _| None,
    );
    assert_eq!(
        c,
        Launch {
            launch: AgentLaunch::T3Thread,
            t3_thread_id: Some("thread-1".to_string()),
            t3_base_dir: Some("/srv/t3".to_string()),
        }
    );

    // Delegate prefix.
    env.insert(
        "T3CODE_THREAD_ID".to_string(),
        "thread:delegated-task:9".to_string(),
    );
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Claude,
            raw: &empty_raw,
            session_id: "",
            env: &env,
            agent_argv: Some(vec_s(&["claude", "--input-format", "stream-json"])),
            parent_argv: None,
            t3_server_verified: true,
            canonical_base_dir: Some("/srv/t3".to_string()),
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::T3Delegate);

    // AGENTKIT_AUTOMATED=1 never claims T3 thread; standalone Claude stream-json reports headless-cli.
    env.insert("AGENTKIT_AUTOMATED".to_string(), "1".to_string());
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Claude,
            raw: &empty_raw,
            session_id: "",
            env: &env,
            agent_argv: Some(vec_s(&["claude", "--input-format", "stream-json"])),
            parent_argv: None,
            t3_server_verified: true,
            canonical_base_dir: Some("/srv/t3".to_string()),
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);
    assert_eq!(c.t3_thread_id, None);

    // Standalone codex app-server and Claude stream-json without an ACP adapter report headless-cli (#134).
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Codex,
            raw: &empty_raw,
            session_id: "s-standalone",
            env: &empty_env,
            agent_argv: Some(vec_s(&["codex", "app-server"])),
            parent_argv: None,
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);

    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Claude,
            raw: &empty_raw,
            session_id: "s-standalone",
            env: &empty_env,
            agent_argv: Some(vec_s(&["claude", "--input-format", "stream-json"])),
            parent_argv: None,
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);

    // Claude stream-json under an ACP adapter still reports acp.
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Claude,
            raw: &empty_raw,
            session_id: "s-acp",
            env: &empty_env,
            agent_argv: Some(vec_s(&["claude", "--input-format", "stream-json"])),
            parent_argv: Some(vec_s(&["claude-agent-acp"])),
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::Acp);

    // Codex review rollout subagent detection.
    let mut codex_raw = JsonObject::new();
    codex_raw.insert(
        "transcript_path".to_string(),
        Value::String(
            "/srv/u/.codex/sessions/2026/11/12/rollout-2026-11-12T03-03-22-0199aaaa-b_review.jsonl.zst"
                .to_string(),
        ),
    );
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Codex,
            raw: &codex_raw,
            session_id: "01a1c88f-61f4-7362-a1d0-16d5fa557c06",
            env: &empty_env,
            agent_argv: Some(vec_s(&["codex", "review"])),
            parent_argv: None,
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::Subagent);

    // Codex verified T3 ignores T3CODE_THREAD_ID and uses DB lookup.
    let mut codex_env = HashMap::new();
    codex_env.insert("T3CODE_BASE_DIR".to_string(), "/srv/t3".to_string());
    codex_env.insert(
        "T3CODE_THREAD_ID".to_string(),
        "thread-stale-env".to_string(),
    );
    let mut lookups = 0usize;
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Codex,
            raw: &empty_raw,
            session_id: "codex-native-2",
            env: &codex_env,
            agent_argv: Some(vec_s(&["codex", "app-server"])),
            parent_argv: None,
            t3_server_verified: true,
            canonical_base_dir: Some("/srv/t3".to_string()),
        },
        |base, sid| {
            lookups += 1;
            (base == "/srv/t3" && sid == "codex-native-2").then(|| "thread-real-db".to_string())
        },
    );
    assert_eq!(lookups, 1);
    assert_eq!(
        c,
        Launch {
            launch: AgentLaunch::T3Thread,
            t3_thread_id: Some("thread-real-db".to_string()),
            t3_base_dir: Some("/srv/t3".to_string()),
        }
    );

    // Agy -i -p is interactive, -p alone is headless.
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Agy,
            raw: &empty_raw,
            session_id: "",
            env: &empty_env,
            agent_argv: Some(vec_s(&["agy", "-i", "-p", "hi"])),
            parent_argv: None,
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::InteractiveCli);
    let c = classify_launch(
        &LaunchFacts {
            agent: Agent::Agy,
            raw: &empty_raw,
            session_id: "",
            env: &empty_env,
            agent_argv: Some(vec_s(&["agy", "-p", "acp"])),
            parent_argv: None,
            t3_server_verified: false,
            canonical_base_dir: None,
        },
        |_, _| None,
    );
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);
}
