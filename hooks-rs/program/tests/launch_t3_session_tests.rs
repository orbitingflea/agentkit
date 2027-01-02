use agentkit_hook_common::t3::sha256_hex;
use agentkit_hooks_runner::adapters::{EventKind, EventWithoutLaunch};
use agentkit_hooks_runner::launch::{classify_launch, InboxRoute, LaunchContext, LaunchFacts};
use agentkit_hooks_runner::shapes::{random_hex, runner_paths, Agent, AgentLaunch, JsonObject};
use serde_json::json;
use std::collections::HashMap;
use std::fs;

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
    for bad_run_id in [json!(" "), json!("bad\0run"), json!(123)] {
        let mut cont = identity.clone();
        cont["runId"] = bad_run_id.clone();
        raw.insert("t3Session".into(), cont);
        let cont_launch = classify(&raw, &env, true);
        assert_eq!(cont_launch.t3_main(), Some(("/srv/t3", "thread-1")));
        assert_eq!(cont_launch.scheduled_fresh, Some(false));
        assert_eq!(cont_launch.t3_run_id, None);

        let mut bad_fresh = identity.clone();
        bad_fresh["scheduledFresh"] = json!(true);
        bad_fresh["runId"] = bad_run_id;
        raw.insert("t3Session".into(), bad_fresh);
        let fresh_launch = classify(&raw, &env, true);
        assert_eq!(fresh_launch.t3_main(), Some(("/srv/t3", "thread-1")));
        assert_eq!(fresh_launch.scheduled_fresh, Some(true));
        assert_eq!(fresh_launch.t3_run_id, None);
    }
    let mut fresh = identity;
    fresh["threadId"] = json!("thread:delegated-task:9");
    fresh["scheduledFresh"] = json!(true);
    fresh["runId"] = json!("run:thread:9:ordinal:4");
    raw.insert("t3Session".into(), fresh);
    let launch = classify(&raw, &env, true);
    assert_eq!(launch.launch, AgentLaunch::T3Delegate);
    assert_eq!(launch.t3_run_id.as_deref(), Some("run:thread:9:ordinal:4"));
    let emitted = EventWithoutLaunch {
        agent: Agent::Codex,
        session_id: "native".into(),
        cwd: "/tmp".into(),
        transcript_path: None,
        kind: EventKind::Stop {
            last_assistant_message: String::new(),
            stop_hook_active: false,
        },
    }
    .to_hook_event_json(&launch, false, None);
    assert_eq!(emitted["scheduled_fresh"], json!(true));
    assert_eq!(emitted["t3_base_dir"], json!("/srv/t3"));
    assert_eq!(emitted["t3_run_id"], json!("run:thread:9:ordinal:4"));
    let paths = runner_paths(Some("/srv/test"));
    let mut context = LaunchContext::with_launch(Agent::Codex, &raw, &paths, launch);
    assert_eq!(context.inbox_route("native"), &InboxRoute::Session);
    assert!(!context.allows_session_start_sweep("native"));
    env.insert("AGENTKIT_AUTOMATED".into(), "1".into());
    assert_eq!(classify(&raw, &env, true).t3_thread_id, None);
}

#[test]
fn scheduled_turn_follows_the_session_record_of_each_event() {
    let env = HashMap::from([("T3CODE_BASE_DIR".to_owned(), "/srv/t3".to_owned())]);
    let emitted = |extra: serde_json::Value| {
        let mut session =
            json!({"v":1,"threadId":"thread-1","sessionId":"native","scheduledFresh":false});
        session
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let raw = JsonObject::from_iter([("t3Session".to_owned(), session)]);
        let launch = classify_launch(&LaunchFacts {
            agent: Agent::Claude,
            raw: &raw,
            env: &env,
            session_id: "native",
            agent_argv: Some(vec![
                "claude".into(),
                "--input-format".into(),
                "stream-json".into(),
            ]),
            parent_argv: None,
            t3_server_verified: true,
            canonical_base_dir: Some("/srv/t3".into()),
        });
        EventWithoutLaunch {
            agent: Agent::Claude,
            session_id: "native".into(),
            cwd: "/tmp".into(),
            transcript_path: None,
            kind: EventKind::Stop {
                last_assistant_message: String::new(),
                stop_hook_active: false,
            },
        }
        .to_hook_event_json(&launch, false, None)
    };
    let scheduled = emitted(json!({"scheduledTurn": true}));
    assert_eq!(scheduled["launch"], json!("t3-thread"));
    assert_eq!(scheduled["scheduled_turn"], json!(true));
    let person = emitted(json!({}));
    assert_eq!(person["launch"], json!("t3-thread"));
    assert!(person.get("scheduled_turn").is_none());
}

#[test]
fn public_session_registry_file_binds_codex_claude_and_agy_without_env() {
    let base = std::env::temp_dir().join(format!("agentkit-t3-pub-sessions-{}", random_hex(12)));
    fs::create_dir(&base).unwrap();
    let sessions_dir = base.join("public").join("sessions");
    fs::create_dir_all(&sessions_dir).unwrap();
    let base_str = fs::canonicalize(&base)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let env = HashMap::from([("T3CODE_BASE_DIR".to_owned(), base_str.clone())]);
    let raw = JsonObject::new();

    for (agent, argv, sid, tid, fresh, run_id) in [
        (
            Agent::Codex,
            vec!["codex".into(), "app-server".into()],
            "codex-sid-1",
            "thread-codex",
            false,
            None,
        ),
        (
            Agent::Claude,
            vec![
                "claude".into(),
                "--input-format".into(),
                "stream-json".into(),
            ],
            "claude-sid-1",
            "thread:delegated-task:42",
            true,
            Some("run:thread:42:ordinal:7"),
        ),
        (
            Agent::Agy,
            vec!["agy".into(), "acp".into()],
            "agy-sid-1",
            "thread-agy",
            false,
            Some("ignored-when-not-fresh"),
        ),
    ] {
        let file = sessions_dir.join(format!(
            "{}-{}.json",
            agent.as_str(),
            sha256_hex(sid.as_bytes())
        ));
        let mut payload =
            json!({"v": 1, "sessionId": sid, "threadId": tid, "scheduledFresh": fresh});
        if let Some(rid) = run_id {
            payload["runId"] = json!(rid);
        }
        fs::write(&file, payload.to_string()).unwrap();
        let launch = classify_launch(&LaunchFacts {
            agent,
            raw: &raw,
            env: &env,
            session_id: sid,
            agent_argv: Some(argv),
            parent_argv: None,
            t3_server_verified: true,
            canonical_base_dir: Some(base_str.clone()),
        });
        assert_eq!(launch.t3_main(), Some((base_str.as_str(), tid)));
        assert_eq!(launch.scheduled_fresh, Some(fresh));
        assert_eq!(
            launch.t3_run_id.as_deref(),
            if fresh { run_id } else { None }
        );
    }

    let bad_file = sessions_dir.join(format!("codex-{}.json", sha256_hex(b"codex-bad")));
    fs::write(
        &bad_file,
        json!({"v": 1, "sessionId": "other", "threadId": "thread-x", "scheduledFresh": false})
            .to_string(),
    )
    .unwrap();
    let bad_launch = classify_launch(&LaunchFacts {
        agent: Agent::Codex,
        raw: &raw,
        env: &env,
        session_id: "codex-bad",
        agent_argv: Some(vec!["codex".into(), "app-server".into()]),
        parent_argv: None,
        t3_server_verified: true,
        canonical_base_dir: Some(base_str.clone()),
    });
    assert_eq!(bad_launch.t3_thread_id, None);

    let mut invalid_env = env.clone();
    invalid_env.insert("T3CODE_SESSION".into(), "{not-json".into());
    let fail_closed = classify_launch(&LaunchFacts {
        agent: Agent::Codex,
        raw: &raw,
        env: &invalid_env,
        session_id: "codex-sid-1",
        agent_argv: Some(vec!["codex".into(), "app-server".into()]),
        parent_argv: None,
        t3_server_verified: true,
        canonical_base_dir: Some(base_str),
    });
    assert_eq!(fail_closed.t3_thread_id, None);
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn an_unusable_public_session_record_never_falls_back_to_the_inherited_thread() {
    let base = std::env::temp_dir().join(format!("agentkit-t3-unusable-{}", random_hex(6)));
    let sessions = base.join("public/sessions");
    fs::create_dir_all(&sessions).unwrap();
    let base_str = base.to_str().unwrap().to_owned();
    let env = HashMap::from([
        ("T3CODE_BASE_DIR".to_owned(), base_str.clone()),
        ("T3CODE_THREAD_ID".to_owned(), "inherited".to_owned()),
    ]);
    let raw = JsonObject::new();
    let thread = || {
        classify_launch(&LaunchFacts {
            agent: Agent::Claude,
            raw: &raw,
            env: &env,
            session_id: "sid",
            agent_argv: Some(vec!["claude".into(), "--input-format=stream-json".into()]),
            parent_argv: None,
            t3_server_verified: true,
            canonical_base_dir: Some(base_str.clone()),
        })
        .t3_thread_id
    };
    let record = sessions.join(format!("claude-{}.json", sha256_hex(b"sid")));

    assert_eq!(thread().as_deref(), Some("inherited"));
    fs::write(&record, "{not json").unwrap();
    assert_eq!(thread(), None);
    fs::remove_file(&record).unwrap();
    let made = std::process::Command::new("mkfifo").arg(&record).status();
    assert!(made.unwrap().success());
    assert_eq!(thread(), None);

    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn only_the_fast_voice_agents_threads_are_recognized() {
    let env = HashMap::from([("T3CODE_BASE_DIR".to_owned(), "/srv/t3".to_owned())]);
    for (agent, argv) in [
        (Agent::Codex, vec!["codex", "app-server"]),
        (
            Agent::Claude,
            vec!["claude", "--input-format", "stream-json"],
        ),
        (Agent::Agy, vec!["agy", "acp"]),
    ] {
        for (thread_id, fast_voice) in [
            ("thread-1", false),
            ("thread:delegated-task:9", false),
            ("voice-fast:thread-1", true),
            ("voice-fast:voice-fast-compaction:1", true),
        ] {
            let mut raw = JsonObject::new();
            raw.insert(
                "t3Session".into(),
                json!({"v":1,"threadId":thread_id,"sessionId":"native","scheduledFresh":false}),
            );
            let launch = classify_launch(&LaunchFacts {
                agent,
                raw: &raw,
                env: &env,
                session_id: "native",
                agent_argv: Some(argv.iter().map(|arg| arg.to_string()).collect()),
                parent_argv: None,
                t3_server_verified: true,
                canonical_base_dir: Some("/srv/t3".into()),
            });
            assert_eq!(launch.t3_thread_id.as_deref(), Some(thread_id));
            assert_eq!(
                launch.is_fast_voice_agent(),
                fast_voice,
                "{agent:?} {thread_id}"
            );
        }
    }
}
