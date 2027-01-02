use agentkit_hooks_runner::launch::{classify_launch, Launch, LaunchFacts};
use agentkit_hooks_runner::shapes::{Agent, AgentLaunch, JsonObject};
use serde_json::Value;
use std::collections::HashMap;

fn vec_s(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn facts<'a>(
    agent: Agent,
    raw: &'a JsonObject,
    env: &'a HashMap<String, String>,
    argv: &[&str],
) -> LaunchFacts<'a> {
    LaunchFacts {
        agent,
        raw,
        session_id: "",
        env,
        agent_argv: Some(vec_s(argv)),
        parent_argv: None,
        t3_server_verified: false,
        canonical_base_dir: None,
    }
}

#[test]
fn classify_launch_matrix() {
    let empty_raw = JsonObject::new();
    let empty_env = HashMap::new();

    // Claude interactive vs headless vs ACP vs T3 vs subagent vs automated.
    let c = classify_launch(&facts(
        Agent::Claude,
        &empty_raw,
        &empty_env,
        &["claude", "-p", "hi"],
    ));
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);

    let c = classify_launch(&facts(
        Agent::Claude,
        &empty_raw,
        &empty_env,
        &["claude", "-n", "-p"],
    ));
    assert_eq!(c.launch, AgentLaunch::InteractiveCli);

    let mut env = HashMap::new();
    env.insert("T3CODE_BASE_DIR".to_string(), "/srv/t3".to_string());
    env.insert("T3CODE_THREAD_ID".to_string(), " thread-1 ".to_string());
    let c = classify_launch(&LaunchFacts {
        t3_server_verified: true,
        canonical_base_dir: Some("/srv/t3".to_string()),
        ..facts(
            Agent::Claude,
            &empty_raw,
            &env,
            &["claude", "--input-format", "stream-json"],
        )
    });
    assert_eq!(
        c,
        Launch {
            launch: AgentLaunch::T3Thread,
            t3_thread_id: Some("thread-1".to_string()),
            t3_base_dir: Some("/srv/t3".to_string()),
            scheduled_fresh: None,
            scheduled_turn: false,
            t3_run_id: None,
        }
    );

    // Delegate prefix.
    env.insert(
        "T3CODE_THREAD_ID".to_string(),
        "thread:delegated-task:9".to_string(),
    );
    let c = classify_launch(&LaunchFacts {
        t3_server_verified: true,
        canonical_base_dir: Some("/srv/t3".to_string()),
        ..facts(
            Agent::Claude,
            &empty_raw,
            &env,
            &["claude", "--input-format", "stream-json"],
        )
    });
    assert_eq!(c.launch, AgentLaunch::T3Delegate);

    // AGENTKIT_AUTOMATED=1 never claims T3 thread; standalone Claude stream-json reports headless-cli.
    env.insert("AGENTKIT_AUTOMATED".to_string(), "1".to_string());
    let c = classify_launch(&LaunchFacts {
        t3_server_verified: true,
        canonical_base_dir: Some("/srv/t3".to_string()),
        ..facts(
            Agent::Claude,
            &empty_raw,
            &env,
            &["claude", "--input-format", "stream-json"],
        )
    });
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);
    assert_eq!(c.t3_thread_id, None);

    // Standalone codex app-server and Claude stream-json without an ACP adapter report headless-cli (#134).
    let c = classify_launch(&LaunchFacts {
        session_id: "s-standalone",
        ..facts(
            Agent::Codex,
            &empty_raw,
            &empty_env,
            &["codex", "app-server"],
        )
    });
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);

    let c = classify_launch(&LaunchFacts {
        session_id: "s-standalone",
        ..facts(
            Agent::Claude,
            &empty_raw,
            &empty_env,
            &["claude", "--input-format", "stream-json"],
        )
    });
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);

    // Claude stream-json under an ACP adapter still reports acp.
    let c = classify_launch(&LaunchFacts {
        session_id: "s-acp",
        parent_argv: Some(vec_s(&["claude-agent-acp"])),
        ..facts(
            Agent::Claude,
            &empty_raw,
            &empty_env,
            &["claude", "--input-format", "stream-json"],
        )
    });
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
    let c = classify_launch(&LaunchFacts {
        raw: &codex_raw,
        session_id: "01a1c88f-61f4-7362-a1d0-16d5fa557c06",
        ..facts(Agent::Codex, &empty_raw, &empty_env, &["codex", "review"])
    });
    assert_eq!(c.launch, AgentLaunch::Subagent);

    // Agy -i -p is interactive, -p alone is headless.
    let c = classify_launch(&facts(
        Agent::Agy,
        &empty_raw,
        &empty_env,
        &["agy", "-i", "-p", "hi"],
    ));
    assert_eq!(c.launch, AgentLaunch::InteractiveCli);
    let c = classify_launch(&facts(
        Agent::Agy,
        &empty_raw,
        &empty_env,
        &["agy", "-p", "acp"],
    ));
    assert_eq!(c.launch, AgentLaunch::HeadlessCli);
}
