mod common;

use agentkit_hooks_runner::inbox::InboxTargetInput;
use agentkit_hooks_runner::resume::{
    decode_t3_send_result, resume_session, ResumeOptions, ResumeResult, T3SessionRef,
    MAX_RESUME_TEXT_CHARS,
};
use agentkit_hooks_runner::shapes::encode_t3_inbox_target;
use common::{make_stub_t3, temp_dir};
use serde_json::{json, Value};
use std::fs;
use std::process::Command;

#[test]
fn decode_t3_send_result_strict_validation() {
    let t3 = T3SessionRef {
        thread_id: "th-1".to_string(),
        base_dir: "/srv/t3".to_string(),
    };

    for delivery in ["started", "queued", "steered", "restarted"] {
        let res = decode_t3_send_result(
            "th-1",
            t3.clone(),
            &json!({
                "threadId": "th-1",
                "link": "https://t3.example/thread/th-1",
                "messageId": "m-1",
                "runId": "r-1",
                "status": "running",
                "delivery": delivery,
            })
            .to_string(),
        );
        assert_eq!(
            res,
            ResumeResult::Resumed {
                route: "t3",
                t3: t3.clone(),
                delivery: delivery.to_string(),
                run_id: "r-1".to_string(),
            }
        );
    }

    assert_eq!(
        decode_t3_send_result(
            "th-1",
            t3.clone(),
            &json!({"threadId": "th-1", "messageId": "m-2", "delivery": "held"}).to_string(),
        ),
        ResumeResult::Skipped {
            route: "t3",
            t3: t3.clone(),
            reason: "held".to_string(),
        }
    );

    for reason in [
        "deleted",
        "archived",
        "settled",
        "snoozed",
        "queued_run",
        "live_run",
        "pending_request",
        "worktree_missing",
        "worktree_preparing",
        "provider_disabled",
        "usage_limit",
    ] {
        assert_eq!(
            decode_t3_send_result(
                "th-1",
                t3.clone(),
                &json!({"threadId": "th-1", "delivery": "skipped", "reason": reason}).to_string(),
            ),
            ResumeResult::Skipped {
                route: "t3",
                t3: t3.clone(),
                reason: reason.to_string(),
            }
        );
    }

    let bad_outputs = [
        "not json".to_string(),
        "[]".to_string(),
        json!({"threadId": "th-OTHER", "messageId": "m-1", "runId": "r-1", "status": "running", "delivery": "started"}).to_string(),
        json!({"threadId": "th-1", "link": 42, "messageId": "m-1", "runId": "r-1", "status": "running", "delivery": "started"}).to_string(),
        json!({"threadId": "th-1", "link": null, "messageId": "m-1", "runId": "r-1", "status": "running", "delivery": "started"}).to_string(),
        json!({"threadId": "th-1", "messageId": "m-1", "status": "running", "delivery": "started"}).to_string(),
        json!({"threadId": "th-1", "runId": "r-1", "status": "running", "delivery": "started"}).to_string(),
        json!({"threadId": "th-1", "messageId": "m-1", "runId": "r-1", "delivery": "started"}).to_string(),
        json!({"threadId": "th-1", "messageId": "m-1", "runId": "r-1", "status": "mystery", "delivery": "started"}).to_string(),
        json!({"threadId": "th-1", "messageId": "m-1", "runId": "r-1", "status": "running", "delivery": "weird"}).to_string(),
        json!({"threadId": "th-1", "delivery": "skipped", "reason": "unknown_skip"}).to_string(),
        json!({"threadId": "th-1", "delivery": "held"}).to_string(),
    ];
    for raw in bad_outputs {
        let res = decode_t3_send_result("th-1", t3.clone(), &raw);
        assert!(
            matches!(res, ResumeResult::Failed { .. }),
            "expected Failed for {raw}, got {res:?}"
        );
    }
}

#[test]
fn resume_session_validation_and_cli_e2e_with_stub_t3() {
    let root = temp_dir("agentkit-resume-cli");
    let t3_base = temp_dir("agentkit-resume-base");
    let base_str = t3_base.to_str().unwrap();

    // Direct API refusal checks (never spawn t3).
    assert!(matches!(
        resume_session(
            &InboxTargetInput::T3 {
                thread_id: "th-1".to_string(),
                base_dir: Some(base_str.to_string()),
            },
            "   ",
            &ResumeOptions::default(),
        ),
        ResumeResult::Refused { .. }
    ));
    assert!(matches!(
        resume_session(
            &InboxTargetInput::T3 {
                thread_id: "th-1".to_string(),
                base_dir: Some(base_str.to_string()),
            },
            &"x".repeat(MAX_RESUME_TEXT_CHARS + 1),
            &ResumeOptions::default(),
        ),
        ResumeResult::Refused { .. }
    ));
    assert!(matches!(
        resume_session(
            &InboxTargetInput::T3 {
                thread_id: "th-1".to_string(),
                base_dir: Some(base_str.to_string()),
            },
            "hi",
            &ResumeOptions {
                timeout_seconds: Some(0.0),
                ..Default::default()
            },
        ),
        ResumeResult::Refused { .. }
    ));
    assert!(matches!(
        resume_session(
            &InboxTargetInput::T3 {
                thread_id: "th-1".to_string(),
                base_dir: Some(base_str.to_string()),
            },
            "hi",
            &ResumeOptions {
                timeout_seconds: Some(3601.0),
                ..Default::default()
            },
        ),
        ResumeResult::Refused { .. }
    ));
    assert!(matches!(
        resume_session(
            &InboxTargetInput::RawOrOpaque("plain-session-id".to_string()),
            "hi",
            &ResumeOptions::default(),
        ),
        ResumeResult::Refused { .. }
    ));

    // CLI resume with stub t3, --idle-only, --silent, --json, leading-dash thread & text, and --timeout-seconds=0.
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    let token = encode_t3_inbox_target(base_str, "-leading-dash-thread").unwrap();
    let (ok_bin, ok_log) = make_stub_t3(
        &root,
        "tid = sys.argv[sys.argv.index('--') + 1]\nprint(json.dumps({'threadId': tid, 'messageId': 'm-1', 'runId': 'r-9', 'status': 'starting', 'delivery': 'started'}), end='')",
    );
    let path_env = format!(
        "{}:{}",
        ok_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    let ok = Command::new(bin)
        .args([
            "resume",
            "--idle-only",
            "--silent",
            "--json",
            "--target",
            &token,
            "--",
            "-leading-text",
        ])
        .env("PATH", &path_env)
        .output()
        .unwrap();
    assert_eq!(ok.status.code(), Some(0));
    let out_json: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(
        out_json,
        json!({
            "status": "resumed",
            "route": "t3",
            "t3": {"thread_id": "-leading-dash-thread", "base_dir": base_str},
            "delivery": "started",
            "run_id": "r-9",
        })
    );
    let logged: Value = serde_json::from_str(fs::read_to_string(&ok_log).unwrap().trim()).unwrap();
    assert_eq!(
        logged,
        json!({
            "argv": ["thread", "send", "--base-dir", base_str, "--idle-only", "--silent", "--json", "--", "-leading-dash-thread", "-"],
            "stdin": "-leading-text",
        })
    );

    // Bridge --timeout-seconds=0 emits structured refused JSON with exit 1 and never spawns t3.
    let bad_to = Command::new(bin)
        .args([
            "resume",
            "--json",
            "--timeout-seconds=0",
            "--t3-thread",
            "th-1",
            "--t3-base-dir",
            base_str,
            "hello",
        ])
        .env("PATH", &path_env)
        .output()
        .unwrap();
    assert_eq!(bad_to.status.code(), Some(1));
    let bad_to_json: Value = serde_json::from_slice(&bad_to.stdout).unwrap();
    assert_eq!(bad_to_json["status"], "refused");

    // thread_not_found sets terminal: true.
    let (nf_bin, _) = make_stub_t3(
        &root,
        "sys.stderr.write('Error: thread_not_found: The thread was not found.\\n')\nsys.exit(1)",
    );
    let nf_path = format!(
        "{}:{}",
        nf_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let missing = Command::new(bin)
        .args([
            "resume",
            "--json",
            "--t3-thread",
            "th-gone",
            "--t3-base-dir",
            base_str,
            "hello",
        ])
        .env("PATH", &nf_path)
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1));
    let missing_json: Value = serde_json::from_slice(&missing.stdout).unwrap();
    assert_eq!(missing_json["status"], "failed");
    assert_eq!(missing_json["terminal"], true);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}
