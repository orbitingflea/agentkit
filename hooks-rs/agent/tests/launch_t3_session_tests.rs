use agentkit_hooks_runner::launch::{classify_launch, InboxRoute, LaunchContext, LaunchFacts};
use agentkit_hooks_runner::shapes::{runner_paths, Agent, AgentLaunch, JsonObject};
use serde_json::json;
use std::collections::HashMap;

#[test]
fn session_identity_is_bound_to_the_native_session_and_verified_launcher() {
    let mut raw = JsonObject::new();
    let mut env = HashMap::from([
        ("T3CODE_BASE_DIR".to_owned(), "/srv/t3".to_owned()),
        ("T3CODE_THREAD_ID".to_owned(), "stale".to_owned()),
    ]);
    let classify = |raw: &JsonObject, env: &HashMap<String, String>, verified| {
        classify_launch(&LaunchFacts {
            agent: Agent::Codex,
            raw,
            env,
            session_id: "native",
            agent_argv: Some(vec!["codex".into(), "app-server".into()]),
            parent_argv: None,
            t3_server_verified: verified,
            canonical_base_dir: Some("/srv/t3".into()),
        })
    };
    assert_eq!(classify(&raw, &env, true).t3_thread_id, None);
    let identity = json!({"v":1,"threadId":"thread-1","sessionId":"native","scheduledFresh":false});
    env.insert("T3CODE_SESSION".into(), identity.to_string());
    assert_eq!(classify(&raw, &env, false).t3_thread_id, None);
    let launch = classify(&raw, &env, true);
    assert_eq!(launch.t3_main(), Some(("/srv/t3", "thread-1")));
    assert_eq!(launch.scheduled_fresh, Some(false));
    for (field, value) in [
        ("v", json!(2)),
        ("sessionId", json!("other")),
        ("threadId", json!(" ")),
        ("scheduledFresh", json!("false")),
    ] {
        let mut invalid = identity.clone();
        invalid[field] = value;
        raw.insert("t3Session".into(), invalid);
        assert_eq!(classify(&raw, &env, true).t3_thread_id, None);
    }
    let mut fresh = identity;
    fresh["threadId"] = json!("thread:delegated-task:9");
    fresh["scheduledFresh"] = json!(true);
    raw.insert("t3Session".into(), fresh);
    let launch = classify(&raw, &env, true);
    assert_eq!(launch.launch, AgentLaunch::T3Delegate);
    let paths = runner_paths(Some("/srv/test"));
    let mut context = LaunchContext::with_launch(Agent::Codex, &raw, &paths, launch);
    assert_eq!(context.inbox_route("native"), &InboxRoute::Session);
    assert!(!context.allows_session_start_sweep("native"));
    env.insert("AGENTKIT_AUTOMATED".into(), "1".into());
    assert_eq!(classify(&raw, &env, true).t3_thread_id, None);
}
