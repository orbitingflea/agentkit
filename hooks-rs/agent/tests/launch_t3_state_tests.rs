mod common;

use agentkit_hooks_runner::launch::{
    read_codex_t3_thread, started_by_scheduled_fresh_run, t3_state_file,
};
use common::temp_dir;
use rusqlite::Connection;
use serde_json::json;
use std::fs;
use std::path::Path;

fn create_t3_db(file: &Path) -> Connection {
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    let conn = Connection::open(file).unwrap();
    conn.execute_batch(
        "CREATE TABLE orchestration_v2_projection_provider_threads (
           provider_thread_id TEXT PRIMARY KEY,
           thread_id TEXT,
           driver TEXT,
           status TEXT NOT NULL,
           first_run_ordinal INTEGER,
           updated_at TEXT NOT NULL,
           payload_json TEXT NOT NULL
         );
         CREATE TABLE orchestration_v2_projection_runs (
           run_id TEXT PRIMARY KEY,
           thread_id TEXT NOT NULL,
           ordinal INTEGER NOT NULL,
           provider_thread_id TEXT,
           status TEXT NOT NULL,
           payload_json TEXT NOT NULL
         );
         CREATE TABLE orchestration_v2_projection_turn_items (
           turn_item_id TEXT PRIMARY KEY,
           thread_id TEXT NOT NULL,
           run_id TEXT,
           ordinal INTEGER NOT NULL,
           type TEXT NOT NULL,
           payload_json TEXT NOT NULL
         );",
    )
    .unwrap();
    conn
}

#[test]
fn t3_sqlite_codex_lookup_and_scheduled_fresh_checks() {
    for subdir in ["userdata", "dev"] {
        let base = temp_dir(&format!("agentkit-t3-{subdir}"));
        let db_file = base.join(subdir).join("statev2.sqlite");
        let conn = create_t3_db(&db_file);
        conn.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES (?1, ?2, ?3, 'active', 2, '2026-12-01T00:00:00Z', ?4)",
            (
                "pt-codex",
                "th-codex",
                "codex",
                json!({ "nativeThreadRef": { "nativeId": "native-1" } }).to_string(),
            ),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_runs VALUES ('r-2', 'th-codex', 2, 'pt-codex', 'running', ?1)",
            [json!({ "freshContext": true }).to_string()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-1', 'th-codex', 'r-2', 200, 'user_message', ?1)",
            [json!({ "scheduledTaskId": "sched-1" }).to_string()],
        )
        .unwrap();
        drop(conn);

        assert_eq!(
            t3_state_file(base.to_str().unwrap()),
            Some(db_file.to_str().unwrap().to_string())
        );
        assert_eq!(
            read_codex_t3_thread(base.to_str().unwrap(), "native-1"),
            Some("th-codex".to_string())
        );
        assert_eq!(
            read_codex_t3_thread(base.to_str().unwrap(), "missing"),
            None
        );
        assert!(started_by_scheduled_fresh_run(
            base.to_str().unwrap(),
            "th-codex"
        ));
        let _ = fs::remove_dir_all(&base);
    }

    // Paths containing `#` and `?` open safely read-only.
    let base = temp_dir("agentkit-t3-uri#?x");
    let db_file = base.join("userdata").join("statev2.sqlite");
    let conn = create_t3_db(&db_file);
    conn.execute(
        "INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-1', 'th-uri', 'codex', 'active', 1, '2026-12-01T00:00:00Z', ?1)",
        [json!({ "nativeThreadRef": { "nativeId": "sess-uri" } }).to_string()],
    )
    .unwrap();
    drop(conn);
    assert_eq!(
        read_codex_t3_thread(base.to_str().unwrap(), "sess-uri"),
        Some("th-uri".to_string())
    );
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t3_sqlite_distinguishes_scheduled_fresh_clear_followup_steered_and_dev_fallback() {
    let base = temp_dir("agentkit-t3-matrix");
    let db_user = base.join("userdata").join("statev2.sqlite");
    let conn = create_t3_db(&db_user);

    // 1. Normal thread
    conn.execute("INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-norm','th-norm','claudeAgent','active',1,'2026',?1)", [json!({"nativeThreadRef":{"nativeId":"n1"}}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-norm','th-norm',1,'pt-norm','running','{}')", []).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-norm','th-norm','r-norm',100,'user_message','{}')", []).unwrap();

    // 2. /clear fresh run (freshContext: true, no scheduledTaskId)
    conn.execute("INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-clear','th-clear','claudeAgent','active',2,'2026',?1)", [json!({"nativeThreadRef":{"nativeId":"n2"}}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-clear','th-clear',2,'pt-clear','running',?1)", [json!({"freshContext":true}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-clear','th-clear','r-clear',200,'user_message','{}')", []).unwrap();

    // 3. Follow-up run (ordinal 3) continuing a provider thread started by scheduled fresh run (ordinal 2)
    conn.execute("INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-sc','th-sc','antigravity','active',2,'2026',?1)", [json!({"nativeThreadRef":{"nativeId":"n3"}}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-sc-1','th-sc',2,'pt-sc','completed',?1)", [json!({"freshContext":true}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-sc-2','th-sc',3,'pt-sc','running','{}')", []).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-sc','th-sc','r-sc-1',200,'user_message',?1)", [json!({"scheduledTaskId":"sched-a"}).to_string()]).unwrap();

    // 4. Steered scheduled fresh run (earliest user_message has scheduledTaskId, later does not)
    conn.execute("INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-st','th-st','codex','active',1,'2026',?1)", [json!({"nativeThreadRef":{"nativeId":"n4"}}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-st','th-st',1,'pt-st','running',?1)", [json!({"freshContext":true}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-st-1','th-st','r-st',100,'user_message',?1)", [json!({"scheduledTaskId":"sched-b"}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-st-2','th-st','r-st',105,'user_message','{}')", []).unwrap();

    // 5. Fallback via userMessageId when turn_item.run_id is NULL
    conn.execute("INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-msg','th-msg','claudeAgent','active',1,'2026',?1)", [json!({"nativeThreadRef":{"nativeId":"n5"}}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-msg','th-msg',1,'pt-msg','starting',?1)", [json!({"freshContext":true,"userMessageId":"msg-fb"}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-msg','th-msg',NULL,100,'user_message',?1)", [json!({"messageId":"msg-fb","scheduledTaskId":"sched-c"}).to_string()]).unwrap();

    // 6. Completed scheduled fresh run (no active run)
    conn.execute("INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-done','th-done','claudeAgent','active',1,'2026',?1)", [json!({"nativeThreadRef":{"nativeId":"n6"}}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-done','th-done',1,'pt-done','completed',?1)", [json!({"freshContext":true}).to_string()]).unwrap();
    conn.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-done','th-done','r-done',100,'user_message',?1)", [json!({"scheduledTaskId":"sched-d"}).to_string()]).unwrap();
    drop(conn);

    // Also create dev/statev2.sqlite to verify userdata -> dev fallback.
    let db_dev = base.join("dev").join("statev2.sqlite");
    let conn_dev = create_t3_db(&db_dev);
    conn_dev.execute("INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-d','th-dev','codex','active',1,'2026',?1)", [json!({"nativeThreadRef":{"nativeId":"native-dev"}}).to_string()]).unwrap();
    conn_dev.execute("INSERT INTO orchestration_v2_projection_runs VALUES ('r-d','th-dev',1,'pt-d','running',?1)", [json!({"freshContext":true}).to_string()]).unwrap();
    conn_dev.execute("INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-d','th-dev','r-d',100,'user_message',?1)", [json!({"scheduledTaskId":"sched-dev"}).to_string()]).unwrap();
    drop(conn_dev);

    let b = base.to_str().unwrap();
    assert!(!started_by_scheduled_fresh_run(b, "th-norm"));
    assert!(!started_by_scheduled_fresh_run(b, "th-clear"));
    assert!(started_by_scheduled_fresh_run(b, "th-sc"));
    assert!(started_by_scheduled_fresh_run(b, "th-st"));
    assert!(started_by_scheduled_fresh_run(b, "th-msg"));
    assert!(!started_by_scheduled_fresh_run(b, "th-done"));
    assert_eq!(
        read_codex_t3_thread(b, "native-dev"),
        Some("th-dev".to_string())
    );
    assert!(started_by_scheduled_fresh_run(b, "th-dev"));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn started_by_scheduled_fresh_run_fails_closed_on_missing_or_unreadable_sqlite() {
    use std::os::unix::fs::PermissionsExt;

    // 1. Missing statev2.sqlite under base_dir -> conservative true.
    let missing_base = temp_dir("agentkit-t3-missing-db");
    assert!(
        started_by_scheduled_fresh_run(missing_base.to_str().unwrap(), "th-any"),
        "missing statev2.sqlite must be treated conservatively as scheduled fresh run"
    );
    let _ = fs::remove_dir_all(&missing_base);

    // 2. Corrupt / unreadable SQLite file -> conservative true.
    let corrupt_base = temp_dir("agentkit-t3-corrupt-db");
    let corrupt_db = corrupt_base.join("userdata").join("statev2.sqlite");
    fs::create_dir_all(corrupt_db.parent().unwrap()).unwrap();
    fs::write(&corrupt_db, "not a sqlite database").unwrap();
    assert!(
        started_by_scheduled_fresh_run(corrupt_base.to_str().unwrap(), "th-any"),
        "corrupt statev2.sqlite must be treated conservatively as scheduled fresh run"
    );
    let _ = fs::remove_dir_all(&corrupt_base);

    // 3. Unreadable permissions on statev2.sqlite -> conservative true.
    let noperm_base = temp_dir("agentkit-t3-noperm-db");
    let noperm_db = noperm_base.join("userdata").join("statev2.sqlite");
    let _conn = create_t3_db(&noperm_db);
    drop(_conn);
    fs::set_permissions(&noperm_db, fs::Permissions::from_mode(0o000)).unwrap();
    let res = started_by_scheduled_fresh_run(noperm_base.to_str().unwrap(), "th-any");
    fs::set_permissions(&noperm_db, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(
        res,
        "unreadable statev2.sqlite must be treated conservatively as scheduled fresh run"
    );
    let _ = fs::remove_dir_all(&noperm_base);

    // 4. Schema missing required tables -> conservative true.
    let empty_schema_base = temp_dir("agentkit-t3-empty-schema");
    let empty_db = empty_schema_base.join("userdata").join("statev2.sqlite");
    fs::create_dir_all(empty_db.parent().unwrap()).unwrap();
    let conn = Connection::open(&empty_db).unwrap();
    conn.execute_batch("CREATE TABLE dummy (id INTEGER)")
        .unwrap();
    drop(conn);
    assert!(
        started_by_scheduled_fresh_run(empty_schema_base.to_str().unwrap(), "th-any"),
        "SQLite query error must be treated conservatively as scheduled fresh run"
    );
    let _ = fs::remove_dir_all(&empty_schema_base);
}
